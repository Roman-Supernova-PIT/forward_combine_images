from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Tuple

from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from DavidsNM import save_img
import glob
import os
import sys

@dataclass
class Exposure:
    data: np.ndarray          # 2D image
    ivar: np.ndarray          # 2D inverse variance (0 => ignore)
    wcs: WCS                  # astropy WCS for this image
    name: str = ""


def load_exposures(
    paths: List[str],
    data_ext: int | str = 0,
    ivar_ext: Optional[int | str] = None,
    ivar_from_rms_ext: Optional[int | str] = None,
    nan_to_ivar0: bool = True,
) -> List[Exposure]:
    """
    Load a set of FITS images and their WCS.
    Provide either:
      - ivar_ext: extension containing inverse variance, OR
      - ivar_from_rms_ext: extension containing RMS/sigma map, converted to ivar.
    If neither is provided, uses uniform ivar=1.
    """
    exps: List[Exposure] = []
    for p in paths:
        with fits.open(p, memmap=True) as hdul:
            data = np.array(hdul[data_ext].data, dtype=np.float64)
            wcs = WCS(hdul[data_ext].header)

            if ivar_ext is not None:
                ivar = np.array(hdul[ivar_ext].data, dtype=np.float64)
            elif ivar_from_rms_ext is not None:
                rms = np.array(hdul[ivar_from_rms_ext].data, dtype=np.float64)
                ivar = np.zeros_like(rms)
                m = rms > 0
                ivar[m] = 1.0 / (rms[m] ** 2)
            else:
                ivar = np.ones_like(data)

            if nan_to_ivar0:
                bad = ~np.isfinite(data) | ~np.isfinite(ivar)
                ivar = ivar.copy()
                ivar[bad] = 0.0
                data = data.copy()
                data[bad] = 0.0

            exps.append(Exposure(data=data, ivar=ivar, wcs=wcs, name=p))
    return exps


#def make_output_grid_from_reference(
#    ref_exp: Exposure,
#    out_shape: Tuple[int, int],
#    upsample: int = 2,
#) -> WCS:
#    """
#    Create an output WCS aligned with ref_exp but with pixel scale reduced by `upsample`
#    (i.e., higher resolution). Output image is assumed tangent-plane like ref.
#    """
#    w = ref_exp.wcs.deepcopy()
#
#    # Scale CD / PC matrix to get smaller pixels (higher resolution).
#    # For a typical CD matrix: world = CD @ (pix - CRPIX) + CRVAL.
#    # Smaller pixel => smaller CD entries.
#    if w.wcs.has_cd():
#        w.wcs.cd = w.wcs.cd / upsample
#    else:
#        # If using PC + CDELT
#        w.wcs.cdelt = w.wcs.cdelt / upsample
#
#    # Adjust CRPIX so that the same sky position maps near the center in the new grid.
#    # (Keep CRVAL fixed; CRPIX scales with resolution.)
#    w.wcs.crpix = (w.wcs.crpix - 0.5) * upsample + 0.5
#
#    # Note: out_shape is returned separately; WCS doesn't store array shape robustly.
#    return w


def make_output_wcs_undistorted(ref_exp: Exposure,
                                out_shape: Tuple[int, int],
                                upsample: int = 2) -> WCS:
    """
    Output WCS: undistorted TAN plane with the same linear orientation as ref,
    but with pixels smaller by `upsample`. No SIP/cpdis/det2im carried over.
    """
    ny, nx = ref_exp.data.shape
    H, W = out_shape

    # Sky coord at the *center* of the reference exposure
    sky0 = ref_exp.wcs.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)

    # Take only the celestial linear part
    wlin = ref_exp.wcs.celestial.deepcopy()
    # Strip common distortion containers if present
    if getattr(wlin, "sip", None) is not None:
        wlin.sip = None
    for attr in ("cpdis1", "cpdis2", "det2im1", "det2im2"):
        if hasattr(wlin, attr):
            setattr(wlin, attr, None)

    # Get a 2x2 linear CD matrix
    if wlin.wcs.has_cd():
        cd = wlin.wcs.cd.copy()
    else:
        # PC @ diag(CDELT)
        cd = wlin.wcs.get_pc() @ np.diag(wlin.wcs.cdelt)

    cd /= upsample  # smaller pixels

    out = WCS(naxis=2)
    out.wcs.ctype = wlin.wcs.ctype
    out.wcs.cunit = wlin.wcs.cunit
    out.wcs.cd = cd
    out.wcs.crval = [sky0.ra.deg, sky0.dec.deg]

    # Put sky0 at the center of the output grid (CRPIX is FITS 1-based)
    out.wcs.crpix = [W / 2.0 + 0.5, H / 2.0 + 0.5]
    return out



def _bilinear_weights(u: np.ndarray, v: np.ndarray):
    """
    For floating pixel coordinates (u, v) in output grid, return integer neighbor indices
    (u0,v0) and fractional weights for 4 corners.
    """
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    du = u - u0
    dv = v - v0

    # weights for:
    # (u0,v0), (u0+1,v0), (u0,v0+1), (u0+1,v0+1)
    w00 = (1 - du) * (1 - dv)
    w10 = du * (1 - dv)
    w01 = (1 - du) * dv
    w11 = du * dv
    return u0, v0, w00, w10, w01, w11


def _quadrature_offsets_1d(n_subsamples: int) -> np.ndarray:
    """Centers of an n_subsamples x n_subsamples uniform grid over one detector pixel."""
    if n_subsamples < 1:
        raise ValueError("n_subsamples must be >= 1")
    return (np.arange(n_subsamples, dtype=np.float64) + 0.5) / n_subsamples - 0.5


def _build_sparse_system_one_exposure(
    ie: int,
    exp: Exposure,
    out_wcs: WCS,
    out_shape: Tuple[int, int],
    n_cols: int,
    add_per_exposure_background: bool,
    max_pixels_per_exp: Optional[int],
    n_subsamples: int,
    batch_pixels: Optional[int],
) -> Tuple[int, Optional[sp.csr_matrix], np.ndarray, int, str]:
    """Build the weighted sparse rows for one exposure.

    Rows are local to this exposure. The caller stacks exposure blocks in the
    original exposure order, so this function can run concurrently without
    coordinating global row offsets.
    """
    H, W = out_shape
    n_model = H * W

    img = exp.data
    ivar = exp.ivar
    exp_wcs = exp.wcs.deepcopy()
    out_wcs = out_wcs.deepcopy()
    ny, nx = img.shape
    img_flat = img.ravel()
    ivar_flat = ivar.ravel()

    if max_pixels_per_exp is not None and ny * nx > max_pixels_per_exp:
        flat_idx = np.random.default_rng(0).choice(
            ny * nx,
            size=max_pixels_per_exp,
            replace=False,
        )
        flat_idx = flat_idx[ivar_flat[flat_idx] > 0]
    else:
        flat_idx = np.flatnonzero(ivar_flat > 0)

    if flat_idx.size == 0:
        return ie, None, np.empty(0, dtype=np.float64), 0, exp.name

    if batch_pixels is None or batch_pixels <= 0:
        batch_pixels = flat_idx.size

    offsets_1d = _quadrature_offsets_1d(n_subsamples)
    dx_grid, dy_grid = np.meshgrid(offsets_1d, offsets_1d, indexing='xy')
    dxs = dx_grid.ravel()
    dys = dy_grid.ravel()
    n_q = dxs.size
    q_weight = 1.0 / n_q

    matrices = []
    y_chunks = []

    for start in range(0, flat_idx.size, batch_pixels):
        idx = flat_idx[start: start + batch_pixels]
        yy_i, xx_i = np.divmod(idx, nx)
        xx = xx_i.astype(np.float64)
        yy = yy_i.astype(np.float64)
        d = img_flat[idx]
        w = ivar_flat[idx]
        n_pix = xx.size

        # Map detector-pixel quadrature samples -> world -> output pixel.
        xx_samp = xx[:, None] + dxs[None, :]
        yy_samp = yy[:, None] + dys[None, :]
        world = exp_wcs.pixel_to_world(xx_samp.ravel(), yy_samp.ravel())
        u, v = out_wcs.world_to_pixel(world)
        u = np.asarray(u, dtype=np.float64).reshape(n_pix, n_q)
        v = np.asarray(v, dtype=np.float64).reshape(n_pix, n_q)

        # Require all quadrature samples for a detector pixel to land inside the output image.
        u0, v0, w00, w10, w01, w11 = _bilinear_weights(u, v)
        inside = (u0 >= 0) & (v0 >= 0) & (u0 + 1 < W) & (v0 + 1 < H)
        keep = np.all(inside, axis=1)
        if not np.any(keep):
            continue

        u0 = u0[keep]
        v0 = v0[keep]
        w00 = w00[keep]
        w10 = w10[keep]
        w01 = w01[keep]
        w11 = w11[keep]
        d = d[keep]
        w = w[keep]

        # Weighted rows: multiply each row by sqrt(w)
        sw = np.sqrt(w)
        d_w = d * sw

        n_rows_here = d_w.size
        r = np.arange(n_rows_here, dtype=np.int64)

        # Repeat each row once per quadrature point so we can accumulate the averaged stencil.
        r_rep = np.repeat(r, n_q)
        sw_rep = np.repeat(sw, n_q) * q_weight

        u0f = u0.ravel()
        v0f = v0.ravel()
        w00f = w00.ravel()
        w10f = w10.ravel()
        w01f = w01.ravel()
        w11f = w11.ravel()

        # Column indices in flattened model
        c00 = v0f * W + u0f
        c10 = v0f * W + (u0f + 1)
        c01 = (v0f + 1) * W + u0f
        c11 = (v0f + 1) * W + (u0f + 1)

        rows = np.concatenate([r_rep, r_rep, r_rep, r_rep])
        cols = np.concatenate([c00, c10, c01, c11])
        vals = np.concatenate([
            w00f * sw_rep,
            w10f * sw_rep,
            w01f * sw_rep,
            w11f * sw_rep,
        ])

        if add_per_exposure_background:
            bg_col = n_model + ie
            rows = np.concatenate([rows, r])
            cols = np.concatenate([cols, np.full(n_rows_here, bg_col, dtype=np.int64)])
            vals = np.concatenate([vals, sw])

        A_batch = sp.coo_matrix(
            (vals, (rows, cols)),
            shape=(n_rows_here, n_cols),
        ).tocsr()
        A_batch.sum_duplicates()
        matrices.append(A_batch)
        y_chunks.append(d_w)

    if not matrices:
        return ie, None, np.empty(0, dtype=np.float64), 0, exp.name

    A_exp = matrices[0] if len(matrices) == 1 else sp.vstack(matrices, format='csr')
    y_exp = y_chunks[0] if len(y_chunks) == 1 else np.concatenate(y_chunks)
    A_exp.sum_duplicates()
    return ie, A_exp, y_exp, y_exp.size, exp.name



def build_laplacian_regularization(
    out_shape: Tuple[int, int],
    n_extra_cols: int = 0,
) -> sp.csr_matrix:
    """Build a sparse 5-point Laplacian operator for the high-resolution image.

    The regularization rows act only on the image pixels. Any optional extra
    columns (for example per-exposure backgrounds) are left unregularized.
    """
    H, W = out_shape
    n_model = H * W
    n_cols = n_model + n_extra_cols

    rows = []
    cols = []
    vals = []

    def pix_idx(y: int, x: int) -> int:
        return y * W + x

    row = 0
    for y in range(H):
        for x in range(W):
            center = pix_idx(y, x)
            neighbors = []
            if x > 0:
                neighbors.append(pix_idx(y, x - 1))
            if x + 1 < W:
                neighbors.append(pix_idx(y, x + 1))
            if y > 0:
                neighbors.append(pix_idx(y - 1, x))
            if y + 1 < H:
                neighbors.append(pix_idx(y + 1, x))

            rows.append(row)
            cols.append(center)
            vals.append(-float(len(neighbors)))

            for nb in neighbors:
                rows.append(row)
                cols.append(nb)
                vals.append(1.0)

            row += 1

    L = sp.coo_matrix(
        (np.asarray(vals, dtype=np.float64),
         (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(H * W, n_cols),
    ).tocsr()
    L.sum_duplicates()
    return L


def build_sparse_system(
    exposures: List[Exposure],
    out_wcs: WCS,
    out_shape: Tuple[int, int],
    add_per_exposure_background: bool = False,
    max_pixels_per_exp: Optional[int] = None,
    n_subsamples: int = 3,
    n_jobs: int = 1,
    batch_pixels: Optional[int] = 200_000,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Build weighted least squares system:
        minimize || sqrt(W) * (A x - y) ||_2
    where x is the high-res image (flattened), optionally augmented with per-exposure backgrounds.

    Each detector pixel is modeled as the average of an n_subsamples x n_subsamples
    uniform quadrature over the detector pixel footprint, with each sub-sample mapped
    through the WCS and bilinearly interpolated from the high-resolution output grid.

    Set n_jobs > 1 to build exposure blocks concurrently. This uses threads so
    the already-loaded image arrays are shared rather than copied into worker
    processes. batch_pixels limits the largest temporary WCS/interpolation
    arrays built inside each worker; lower it if parallel assembly uses too much
    RAM, or raise it if you have memory headroom.

    Returns:
      A_w: CSR sparse matrix already multiplied by sqrt(weights) row-wise
      y_w: weighted data vector
      meta: dict-like array of row->(exp_index, y_index) not returned; keep simple.
    """

    H, W = out_shape
    n_model = H * W
    n_bg = len(exposures) if add_per_exposure_background else 0
    n_cols = n_model + n_bg

    n_jobs = max(1, int(n_jobs))

    parts: list[Optional[Tuple[sp.csr_matrix, np.ndarray]]] = [None] * len(exposures)

    def store_part(result: Tuple[int, Optional[sp.csr_matrix], np.ndarray, int, str]) -> None:
        ie, A_exp, y_exp, n_rows_here, name = result
        if A_exp is not None and n_rows_here > 0:
            parts[ie] = (A_exp, y_exp)
        print(
            f"[build] {name}: used {n_rows_here:,} pixels into system "
            f"with {n_subsamples}x{n_subsamples} quadrature"
        )

    if n_jobs == 1 or len(exposures) <= 1:
        for ie, exp in enumerate(exposures):
            store_part(_build_sparse_system_one_exposure(
                ie,
                exp,
                out_wcs,
                out_shape,
                n_cols,
                add_per_exposure_background,
                max_pixels_per_exp,
                n_subsamples,
                batch_pixels,
            ))
    else:
        print(
            f"[build] assembling exposures with {n_jobs} worker threads "
            f"and batch_pixels={batch_pixels}"
        )
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            futures = [
                pool.submit(
                    _build_sparse_system_one_exposure,
                    ie,
                    exp,
                    out_wcs,
                    out_shape,
                    n_cols,
                    add_per_exposure_background,
                    max_pixels_per_exp,
                    n_subsamples,
                    batch_pixels,
                )
                for ie, exp in enumerate(exposures)
            ]
            for fut in as_completed(futures):
                store_part(fut.result())

    matrices = []
    y_list = []
    for part in parts:
        if part is None:
            continue
        A_exp, y_exp = part
        matrices.append(A_exp)
        y_list.append(y_exp)

    if not matrices:
        raise RuntimeError("No usable pixels found across exposures (all ivar<=0 or mapped off-grid).")

    y_w = y_list[0] if len(y_list) == 1 else np.concatenate(y_list)
    A_w = matrices[0] if len(matrices) == 1 else sp.vstack(matrices, format='csr')
    A_w.sum_duplicates()
    return A_w, y_w




def predict_exposure_from_hr(
    hr_img: np.ndarray,
    out_wcs: WCS,
    exp: Exposure,
    fill_value: float = float('nan'),
    n_subsamples: int = 3,
) -> np.ndarray:
    """Forward-model the high-res reconstruction onto a given exposure.

    This uses the same detector-pixel quadrature convention as `build_sparse_system`
    so predictions are consistent with the fit.

    Parameters
    ----------
    hr_img : (H, W) array
        Reconstructed high-resolution image on the `out_wcs` pixel grid.
    out_wcs : astropy.wcs.WCS
        WCS describing the high-res image pixel grid.
    exp : Exposure
        Exposure to predict onto (uses exp.wcs and exp.data.shape).
    fill_value : float
        Value for pixels that map outside the valid high-res footprint.
    n_subsamples : int
        Number of uniform quadrature samples per detector-pixel axis.

    Returns
    -------
    model : array shaped like exp.data
        Predicted image in the exposure pixel grid.
    """
    H, W = hr_img.shape
    ny, nx = exp.data.shape

    yy, xx = np.indices((ny, nx), dtype=np.float64)
    xx = xx.ravel()
    yy = yy.ravel()

    offsets_1d = _quadrature_offsets_1d(n_subsamples)
    dx_grid, dy_grid = np.meshgrid(offsets_1d, offsets_1d, indexing='xy')
    dxs = dx_grid.ravel()
    dys = dy_grid.ravel()
    n_q = dxs.size

    xx_samp = xx[:, None] + dxs[None, :]
    yy_samp = yy[:, None] + dys[None, :]

    # Map detector-pixel quadrature samples -> world -> output pixel
    world = exp.wcs.pixel_to_world(xx_samp.ravel(), yy_samp.ravel())
    u, v = out_wcs.world_to_pixel(world)
    u = np.asarray(u, dtype=np.float64).reshape(xx.size, n_q)
    v = np.asarray(v, dtype=np.float64).reshape(xx.size, n_q)

    u0, v0, w00, w10, w01, w11 = _bilinear_weights(u, v)
    inside = (u0 >= 0) & (v0 >= 0) & (u0 + 1 < W) & (v0 + 1 < H)
    keep = np.all(inside, axis=1)

    model = np.full(xx.size, fill_value, dtype=np.float64)
    if np.any(keep):
        u0i = u0[keep]
        v0i = v0[keep]

        # Gather 4 neighbors for each quadrature sample
        I00 = hr_img[v0i, u0i]
        I10 = hr_img[v0i, u0i + 1]
        I01 = hr_img[v0i + 1, u0i]
        I11 = hr_img[v0i + 1, u0i + 1]

        model[keep] = np.mean(
            w00[keep] * I00 +
            w10[keep] * I10 +
            w01[keep] * I01 +
            w11[keep] * I11,
            axis=1,
        )

    return model.reshape((ny, nx))


def write_predictions_and_residuals(
    hr_img: np.ndarray,
    out_wcs: WCS,
    test_paths: List[str],
    data_ext: int | str = 0,
    ivar_ext: Optional[int | str] = None,
    ivar_from_rms_ext: Optional[int | str] = None,
    out_dir: str = 'predictions',
    clobber: bool = True,
    fill_value: float = float('nan'),
    n_subsamples: int = 3,
) -> None:
    """Write predicted images for 'test' exposures + residual maps for subtraction.

    For each test exposure, writes into `out_dir`:
      - <base>_pred.fits  : predicted image on the test exposure pixel grid
      - <base>_resid.fits : data - predicted
      - <base>_chi.fits   : (data - predicted) * sqrt(ivar)  (only if ivar is available)
    """
    import os

    os.makedirs(out_dir, exist_ok=True)
    test_exps = load_exposures(
        test_paths,
        data_ext=data_ext,
        ivar_ext=ivar_ext,
        ivar_from_rms_ext=ivar_from_rms_ext,
    )

    for exp in test_exps:
        pred = predict_exposure_from_hr(
            hr_img,
            out_wcs,
            exp,
            fill_value=fill_value,
            n_subsamples=n_subsamples,
        )
        resid = exp.data.astype(np.float64) - pred

        chi = None
        if exp.ivar is not None:
            chi = resid * np.sqrt(np.clip(exp.ivar, 0.0, np.inf))

        base = os.path.basename(exp.name)
        if base.lower().endswith('.fits'):
            base = base[:-5]
        elif base.lower().endswith('.fit'):
            base = base[:-4]

        hdr = exp.wcs.to_header()
        fits.PrimaryHDU(pred, header=hdr).writeto(
            os.path.join(out_dir, f'{base}_pred.fits'),
            overwrite=clobber,
        )
        fits.PrimaryHDU(resid, header=hdr).writeto(
            os.path.join(out_dir, f'{base}_' + '%.2g_resid.fits' % float(sys.argv[1])),
            overwrite=clobber,
        )
        if chi is not None:
            fits.PrimaryHDU(chi, header=hdr).writeto(
                os.path.join(out_dir, f'{base}_chi.fits'),
                overwrite=clobber,
            )

        print(f"[pred] {exp.name} -> {out_dir}/{base}_pred.fits and _resid.fits" + (" (+chi)" if chi is not None else ""))

def solve_hr_lsqr(
    A_w: sp.csr_matrix,
    y_w: np.ndarray,
    out_shape: Tuple[int, int],
    add_per_exposure_background: bool = False,
    n_exposures: int = 0,
    damp: float = 0.0,
    atol: float = 1e-6,
    btol: float = 1e-6,
    iter_lim: Optional[int] = None,
):
    """
    Solve weighted least squares with LSQR.

    Here `damp` sets the strength of a Laplacian regularization term on the
    high-resolution image, i.e. we minimize

        ||A_w x - y_w||_2^2 + damp^2 ||L x||_2^2

    where L is a discrete 5-point Laplacian acting only on the HR image pixels.
    If add_per_exposure_background=True, the solution vector is
    [hr_image_flat, b0, b1, ...], and the background terms are *not* regularized.
    """
    n_extra_cols = n_exposures if add_per_exposure_background else 0

    if damp > 0:
        L = build_laplacian_regularization(out_shape, n_extra_cols=n_extra_cols)
        A_aug = sp.vstack([A_w, damp * L], format='csr')
        y_aug = np.concatenate([y_w, np.zeros(L.shape[0], dtype=np.float64)])
    else:
        A_aug = A_w
        y_aug = y_w

    res = lsqr(A_aug, y_aug, damp=0.0, atol=atol, btol=btol, iter_lim=iter_lim, show=True)
    x = res[0]
    H, W = out_shape

    if add_per_exposure_background:
        img = x[: H * W].reshape((H, W))
        bkg = x[H * W:]
        if n_exposures and bkg.size != n_exposures:
            assert 0, "[warn] background size mismatch; check n_exposures."

        model = A_w @ x
        from DavidsNM import save_img
        save_img([y_w, model, y_w - model], "data_model_residual.fits")

        return img, bkg, res
    else:
        img = x.reshape((H, W))
        return img, res


# -----------------------
# Example end-to-end usage
# -----------------------

if __name__ == "__main__":
    input_dir = sys.argv[2]
    test_dir = sys.argv[3]
    data_ext = int(sys.argv[4])
    
    paths = glob.glob(input_dir + "/*fits*")#"sim_wcs_dithers/img_*_withsrc.fits")

    exposures = load_exposures(paths, data_ext=data_ext, ivar_ext=None)

    # Choose output grid size and upsample factor.
    # For a 1000x1000 "chunk" from the input and 2x upsampling, output might be 2000x2000.
    upsample = 2
    out_shape = (1000, 1000)

    print("Making output grid...")
    #out_wcs = make_output_grid_from_reference(exposures[0], out_shape=out_shape, upsample=upsample)
    print(exposures[0])
    out_wcs = make_output_wcs_undistorted(exposures[0], out_shape=out_shape, upsample=upsample)
    
    print("Building sparse system...")
    n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else int(os.environ.get("BUILD_N_JOBS", "8"))
    batch_pixels = int(sys.argv[6]) if len(sys.argv) > 6 else int(os.environ.get("BUILD_BATCH_PIXELS", "200000"))
    A_w, y_w = build_sparse_system(
        exposures,
        out_wcs=out_wcs,
        out_shape=out_shape,
        add_per_exposure_background=False,   # often helps if sky levels differ
        n_jobs=n_jobs,
        batch_pixels=batch_pixels,
    )

    print("Solving LSQR...")
    # Solve. `damp` sets the Laplacian regularization strength (0 = none).
    hr_img, info = solve_hr_lsqr(
        A_w, y_w,
        out_shape=out_shape,
        add_per_exposure_background=False,
        n_exposures=len(exposures),
        damp=float(sys.argv[1]),#1e-3,
        iter_lim=1500,
    )

    print("LSQR iters:", info[2], "||r||:", info[3], "damp:", info[8] if len(info) > 8 else "n/a")
    #print("Per-exposure backgrounds:", bkg)

    # Save high-res output
    hdu = fits.PrimaryHDU(hr_img, header=out_wcs.to_header())
    hdu.writeto("hr_model_damp=%.2g.fits" % float(sys.argv[1]), overwrite=True)



    # --- Optional: forward-model onto additional *test* images for subtraction ---
    test_paths = glob.glob(test_dir + "/*fits*")
    if len(test_paths) > 0:
        print(f"Writing predictions for {len(test_paths)} test images...")
        write_predictions_and_residuals(hr_img, out_wcs, test_paths, data_ext = data_ext, out_dir="predictions")
    else:
        print("No test images found (looked for " + test_dir + "/*fits).")

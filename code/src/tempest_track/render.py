"""Synthetic scanning-laser-sheet image renderer using synth_images.py."""
from __future__ import annotations

import argparse, hashlib, io, json, math, tomllib, zipfile
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any
import numpy as np, tomli_w

from scipy.special import gammainc
from scipy.stats import norm
from tempest_track._camera_response import active_crlb_bg, active_crlb_variance, apply_camera_frame, parse_camera_response
from tempest_track._render_parallel import _compute_frame_spots, pack_sweeps_parallel, render_sweeps_parallel
from tempest_track._sheet_model import parse_sheet_model, sheet_model_weight
from tempest_track._spot_optics import format_spec_help, log_clamp_hits, parse_spot_optics, render_rotated_spot, rotated_half, spot_shape_for_crossing, spot_window
from tempest_track._vendor import synth_images as vsi
from tempest_track._workers import resolve_workers
from tempest_track.contracts import (
    SIMULATE_REQUIRED, apply_grey_map, file_sha256, grey_map_local_step,
    load_setup, manifest_identity, map_raw_frame, resolve_size_classes, validate_format,
)

FWHM_TO_SIGMA = 1.0 / 2.3548200450309493
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
REFERENCE_KINDS = ("lab_run", "declared_setup", "declared_setup_with_spot_ref")
VISIBILITY_RULE = (
    "drawn: expected on-sensor peak exp_peak >= 1.0 count on every drawn frame "
    "(forward or turn, no centre-in-view filter; frame kind via contracts.map_raw_frame); "
    "scored: max(exp_crlb_x_px, exp_crlb_y_px) <= benchmark.scored_crlb_max_px "
    "(3x3 Fisher for x, y, flux in linear intensity over on-sensor pixels of unclipped spot-alone "
    "mu_alone=mu_i+bg_sl with V=gain*max(mu_alone,0)*I[shot_noise&noise]+(read_noise^2 if noise else 0)"
    "+grey_step^2/12; grey_map_rule={rule}; grey_step={step_mode})"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.formatter_class = lambda prog: argparse.RawDescriptionHelpFormatter(prog, width=80)
    parser.epilog = (
        "Rendering scope (refused with exit 2 outside scope):\n"
        "  - optics.spot_shape == 'gaussian'\n"
        "  - --stride == 1 and truth_traj source in ('simulation', 'replay') at camera frame cadence\n"
        "Real-reference pinning in meta.json (optional; required by score --realism):\n"
        "  - --reference-kind lab_run|declared_setup_with_spot_ref requires --reference-manifest\n"
        "    pointing to a single-file zip_tiff ingest manifest.json; lab_run also requires\n"
        "    source setup data.source_manifest_sha256 == manifest_identity(--reference-manifest).\n"
        "  - --reference-kind declared_setup forbids --reference-manifest (pins archive sha as null).\n"
        + format_spec_help()
    )
    parser.add_argument("--no-noise", action="store_true",
                        help="Disable Poisson shot noise and Gaussian read noise.")
    parser.add_argument(
        "--reference-kind", choices=REFERENCE_KINDS, default=None,
        help="Optional realism reference kind to pin in meta.json (expected_reference_kind).",
    )
    parser.add_argument(
        "--reference-manifest", default=None,
        help="Real run's ingest manifest.json (for lab_run or declared_setup_with_spot_ref).",
    )
    parser.add_argument(
        "--release-tier", choices=("dev", "frozen"), default="dev",
        help="Bundle tier: 'dev' keeps integer render_seed; 'frozen' writes render_seed=null.",
    )
    parser.add_argument(
        "--brightness-mode", choices=("random", "matched"), default="random",
        help="Particle brightness draw: 'random' log-normal or 'matched' per-class quantiles.",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Worker processes for parallel sweep rendering (default: 1 = serial; bounded by Slurm allocation and affinity).",
    )


def resolve_reference_pin(
    vals: dict[str, Any], reference_kind: str | None, reference_manifest: str | Path | None,
) -> dict[str, Any]:
    """Validate optional --reference-kind / --reference-manifest and return meta.json pin fields."""
    if reference_kind is None:
        if reference_manifest is not None:
            raise ValueError("--reference-manifest requires --reference-kind")
        return {}
    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"Unsupported --reference-kind {reference_kind!r}; expected {REFERENCE_KINDS}")
    if reference_kind == "declared_setup":
        if reference_manifest is not None:
            raise ValueError("--reference-kind declared_setup does not accept --reference-manifest")
        return {"expected_reference_kind": "declared_setup", "expected_real_archive_sha256": None}
    if reference_manifest is None or not str(reference_manifest).strip():
        raise ValueError(f"--reference-kind {reference_kind} requires --reference-manifest")
    mp = Path(reference_manifest)
    manifest = validate_format("manifest", mp)
    src = manifest["source"]
    if src["kind"] != "zip_tiff":
        raise ValueError(
            f"--reference-manifest source.kind={src['kind']!r}; expected real 'zip_tiff' manifest")
    files = src["files"]
    if len(files) != 1:
        raise ValueError(f"--reference-manifest must list 1 archive file, got {len(files)}")
    if reference_kind == "lab_run":
        src_msha = str(vals["data"].get("source_manifest_sha256") or "")
        ref_id = manifest_identity(manifest, mp)
        if not src_msha or src_msha != ref_id:
            raise ValueError(
                f"lab_run requires source setup data.source_manifest_sha256 ({src_msha!r}) "
                f"== manifest_identity({mp.name}) ({ref_id!r})"
            )
    return {"expected_reference_kind": reference_kind,
            "expected_real_archive_sha256": str(files[0]["sha256"])}


def meters_to_pixels(
    x_m: np.ndarray, y_m: np.ndarray, z_m: np.ndarray, meta: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ox, oy, oz = meta["origin_m"]
    sx, sy, sz = meta.get("axis_signs", (1, 1, 1))
    px = meta["pixel_scale_m"]
    px_x, px_y = (float(px[0]), float(px[1])) if isinstance(px, (list, tuple)) else (float(px), float(px))
    dz = meta.get("slice_spacing_m")
    xp = (np.asarray(x_m, dtype=float) - ox) / (sx * px_x) - 0.5
    yp = (np.asarray(y_m, dtype=float) - oy) / (sy * px_y) - 0.5
    zs = (np.full_like(xp, np.nan) if (meta.get("planar_only") or dz is None)
          else (np.asarray(z_m, dtype=float) - oz) / (sz * float(dz)) - 0.5)
    return xp, yp, zs


def _gauss_int(a: float, b: float, s: float) -> float:
    """Integral of exp(-0.5 (d/s)^2) over [a, b] (0 when b <= a)."""
    if b <= a:
        return 0.0
    s2 = math.sqrt(2.0) * s
    return math.sqrt(0.5 * math.pi) * s * (math.erf(b / s2) - math.erf(a / s2))


def _gg_int(a: float, b: float, w: float, beta: float) -> float:
    """Integral of exp(-|d / w|^beta) over [a, b], a and b on one side of 0 (0 when b <= a)."""
    if b <= a:
        return 0.0
    c = w * math.gamma(1.0 / beta) / beta
    def g(d: float) -> float:
        return math.copysign(c * float(gammainc(1.0 / beta, (abs(d) / w) ** beta)), d)
    return g(b) - g(a)


def sheet_exposure_weight(
    z_p0: float, z_p1: float, z_a: float, z_b: float, sigma_z: float, fwhm_sl: float, profile: str,
    *, sigma_up: float | None = None, sigma_down: float | None = None, betas: tuple[float, float] | None = None,
) -> float:
    """Mean sheet weight over one exposure; d = sheet centre - particle (slices) moves linearly from d0 to d1.
    With sigma_up and sigma_down (gaussian only) the profile is split: the half of the sheet towards higher slice
    index (which lights a particle above the sheet centre, d < 0) has width sigma_up, the other half sigma_down.
    With betas = (beta_up, beta_down) as well, each half is exp(-|d / w|^beta) with the half-maximum width of its
    Gaussian (`sheet_exponents`)."""
    d0, d1 = z_a - z_p0, z_b - z_p1
    lo, hi = (d0, d1) if d0 <= d1 else (d1, d0)
    span = hi - lo
    if profile == "gaussian" and sigma_up is not None and sigma_down is not None and betas is not None:
        bu, bd = betas
        hw = math.sqrt(2.0 * math.log(2.0))   # half-width at half maximum per unit sigma
        wu, wd = sigma_up * hw / math.log(2.0) ** (1.0 / bu), sigma_down * hw / math.log(2.0) ** (1.0 / bd)
        if span < 1e-12:
            d = 0.5 * (d0 + d1)
            return math.exp(-((-d / wu) ** bu if d < 0.0 else (d / wd) ** bd))
        w = (_gg_int(lo, min(hi, 0.0), wu, bu) + _gg_int(max(lo, 0.0), hi, wd, bd)) / span
        return max(0.0, min(1.0, w))
    if profile == "gaussian" and sigma_up is not None and sigma_down is not None:
        if span < 1e-12:
            d = 0.5 * (d0 + d1)
            return math.exp(-0.5 * (d / (sigma_up if d < 0.0 else sigma_down)) ** 2)
        w = (_gauss_int(lo, min(hi, 0.0), sigma_up) + _gauss_int(max(lo, 0.0), hi, sigma_down)) / span
        return max(0.0, min(1.0, w))
    if profile == "gaussian":
        if span < 1e-12:
            return math.exp(-0.5 * (0.5 * (d0 + d1) / sigma_z) ** 2)
        s2 = math.sqrt(2.0) * sigma_z
        w = (math.sqrt(0.5 * math.pi) * sigma_z / span) * (math.erf(hi / s2) - math.erf(lo / s2))
        return max(0.0, min(1.0, w))
    if profile == "tophat":
        hw = 0.5 * fwhm_sl
        if span < 1e-12:
            return 1.0 if abs(0.5 * (d0 + d1)) <= hw else 0.0
        return max(0.0, min(1.0, max(0.0, min(hi, hw) - max(lo, -hw)) / span))
    raise ValueError(f"Unsupported sheet_profile {profile!r}")


def exposure_crlb(
    e_int: float, xp: float, yp: float, nx: int, ny: int, bg: float,
    sig_px: float, read_n: float, shot_n: bool, *,
    gain: float = 1.0, noise: bool = True, grey_step: float | Callable[[np.ndarray], np.ndarray] = 1.0,
    shape: tuple[float, float, float | None, float | None] | None = None,
    crosstalk: tuple[float, float, float, float] | None = None,
    camera_response: dict[str, Any] | None = None, sl_bg: int | None = None,
) -> tuple[float, float]:
    """3x3 Fisher Cramér-Rao centre bounds (sigma_x, sigma_y) in px for spot alone on bg: the round spot of width
    sig_px, or, with shape (sigma_x, sigma_y, k_x, k_y) or crosstalk, the spot as drawn (`_drawn_spot`)."""
    if shape is not None or crosstalk is not None:
        m = _drawn_spot(xp, yp, nx, ny, shape or (sig_px, sig_px, None, None), crosstalk)
        if m is None or m[2].shape[0] < 2 or m[2].shape[1] < 2 or e_int <= 0.0:
            return math.inf, math.inf
        psf, d_x, d_y = m[2], m[3], m[4]
        rows, cols = np.arange(m[0], m[0] + psf.shape[0]), np.arange(m[1], m[1] + psf.shape[1])
    else:
        half = int(math.ceil(4.0 * sig_px)) + 1
        s2, inv_n = math.sqrt(2.0) * sig_px, 1.0 / (math.sqrt(2.0 * math.pi) * sig_px)
        c, r = int(round(xp)), int(round(yp))
        cols = np.arange(max(c - half, 0), min(c + half + 1, nx))
        rows = np.arange(max(r - half, 0), min(r + half + 1, ny))
        if len(cols) < 2 or len(rows) < 2 or e_int <= 0.0:
            return math.inf, math.inf
        gx = 0.5 * (vsi._erf((cols + 0.5 - xp) / s2) - vsi._erf((cols - 0.5 - xp) / s2))
        gy = 0.5 * (vsi._erf((rows + 0.5 - yp) / s2) - vsi._erf((rows - 0.5 - yp) / s2))
        dgx = inv_n * (np.exp(-0.5 * ((cols - 0.5 - xp) / sig_px) ** 2)
                       - np.exp(-0.5 * ((cols + 0.5 - xp) / sig_px) ** 2))
        dgy = inv_n * (np.exp(-0.5 * ((rows - 0.5 - yp) / sig_px) ** 2)
                       - np.exp(-0.5 * ((rows + 0.5 - yp) / sig_px) ** 2))
        psf, d_x, d_y = np.outer(gy, gx), np.outer(gy, dgx), np.outer(dgy, gx)
    if camera_response is not None:
        mu_alone = e_int * psf + active_crlb_bg(camera_response, bg, rows, cols, sl_bg)
        var = active_crlb_variance(e_int * psf, mu_alone, camera_response, gain, shot_n, noise)
    else:
        mu_alone = e_int * psf + bg
        step = grey_step(mu_alone) if callable(grey_step) else float(grey_step)
        var = ((gain * np.maximum(mu_alone, 0.0) if (shot_n and noise) else 0.0)
               + (read_n * read_n if noise else 0.0) + (step * step) / 12.0)
    J = np.stack([
        (e_int * d_x).ravel(),
        (e_int * d_y).ravel(),
        psf.ravel(),
    ], axis=1)
    F = (J.T / np.ravel(var)) @ J
    try:
        np.linalg.cholesky(F)
        cov = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return math.inf, math.inf
    vx, vy = float(cov[0, 0]), float(cov[1, 1])
    if not (math.isfinite(vx) and math.isfinite(vy) and vx > 0.0 and vy > 0.0):
        return math.inf, math.inf
    return math.sqrt(vx), math.sqrt(vy)


def spot_width_law(opt: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """The optional spot width law (s0, k, z_f, sd): sigma(z) = sqrt(s0^2 + k^2 (z - z_f)^2) px at particle depth z
    (slices, the sheet's coordinate), plus the SD of one width offset per particle and sweep. None when absent."""
    if opt.get("spot_sigma_focus_px") is None:
        return None
    return (float(opt["spot_sigma_focus_px"]), float(opt["spot_defocus_px_per_sl"]), float(opt["spot_focus_sl"]),
            float(opt.get("spot_sigma_sweep_sd_px") or 0.0))


def spot_sigma_at(law: tuple[float, float, float, float], z_sl: float, offset: float = 0.0) -> float:
    """Spot width (px) of the law at depth z_sl plus a per-particle, per-sweep offset, never below 0.1 px."""
    s0, k, zf, _ = law
    return max(math.sqrt(s0 * s0 + (k * (z_sl - zf)) ** 2) + offset, 0.1)


def _draw_spots(pix: list[tuple[float, float, float]], bright: list[float], sigmas: list[float],
                ny: int, nx: int) -> np.ndarray:
    """Pixel-integrated round Gaussians with one width each (vsi.expected_counts with per-spot psf_sigma)."""
    img = np.zeros((ny, nx))
    for (xp, yp, _), b, s in zip(pix, bright, sigmas):
        p = _spot_patch(xp, yp, b, s, ny, nx)
        if p is not None:
            img[p[0]:p[1], p[2]:p[3]] += p[4]
    return img


def _gg_scale(s: float, beta: float) -> float:
    """Scale w of the generalized Gaussian exp(-|t / w|^beta) whose SD is s."""
    return s * math.sqrt(math.gamma(1.0 / beta) / math.gamma(3.0 / beta))


def _axis_fracs(idx: np.ndarray, p: float, s: float, k: float | None, beta: float | None = None) -> np.ndarray:
    """Share of a spot's light in each pixel idx along one axis: a round Gaussian of width s (k None), or a split
    Gaussian with its mode at p, width s - k below p and s + k above (k > 0: more light on the + side); with beta, the
    symmetric generalized Gaussian exp(-|t / w|^beta) of SD s centred at p (`spot_x_exponent`; k is then unused)."""
    if beta is not None:
        w, a = _gg_scale(s, beta), 1.0 / beta
        def cdf(t: np.ndarray) -> np.ndarray:
            return 0.5 + 0.5 * np.sign(t) * gammainc(a, (np.abs(t) / w) ** beta)
        return cdf(idx + 0.5 - p) - cdf(idx - 0.5 - p)
    if k is None:
        s2 = math.sqrt(2.0) * s
        return 0.5 * (vsi._erf((idx + 0.5 - p) / s2) - vsi._erf((idx - 0.5 - p) / s2))
    sm, sp = s - k, s + k
    lo, hi, a, b = idx - 0.5 - p, idx + 0.5 - p, math.sqrt(2.0) * sm, math.sqrt(2.0) * sp
    return (sm * (vsi._erf(np.minimum(hi, 0.0) / a) - vsi._erf(np.minimum(lo, 0.0) / a))
            + sp * (vsi._erf(np.maximum(hi, 0.0) / b) - vsi._erf(np.maximum(lo, 0.0) / b))) / (sm + sp)


def _axis_dfrac(idx: np.ndarray, p: float, s: float, k: float | None, beta: float | None = None) -> np.ndarray:
    """Derivative in p of `_axis_fracs`: the profile's density at each pixel's lower edge minus that at its upper edge
    (the split Gaussian's density is exp(-t^2 / 2 w^2) / (sqrt(2 pi) s), w = s - k below the mode, s + k above; with
    beta, beta exp(-|t / w|^beta) / (2 w Gamma(1 / beta)))."""
    def dens(t: np.ndarray) -> np.ndarray:
        if beta is not None:
            w = _gg_scale(s, beta)
            return beta * np.exp(-((np.abs(t) / w) ** beta)) / (2.0 * w * math.gamma(1.0 / beta))
        w = s if k is None else np.where(t < 0.0, s - k, s + k)
        return np.exp(-0.5 * (t / w) ** 2) / (math.sqrt(2.0 * math.pi) * s)
    return dens(idx - 0.5 - p) - dens(idx + 0.5 - p)


def drawn_half(shape: tuple[Any, ...]) -> int:
    """Half-size (px) of the window `_spot_patch` draws a spot of shape (sigma_x, sigma_y, k_x, k_y[, beta_x]) in."""
    if shape and shape[0] == "rot2d": return rotated_half(shape[1], shape[2])
    sx, sy, kx, ky = shape[:4]
    return int(np.ceil(4 * (max(sx, sy) + max(abs(kx or 0.0), abs(ky or 0.0))))) + 1


def _drawn_spot(xp: float, yp: float, nx: int, ny: int, shape: tuple[Any, ...],
                ct: tuple[float, float, float, float] | None) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None:
    """One spot of unit flux exactly as the frame gets it: `_spot_patch`'s window and values for shape
    (sigma_x, sigma_y, k_x, k_y), zero-padded by one pixel and passed through the pixel crosstalk ct (None: none), and
    its derivatives in xp and yp: (first row, first column, values, d/dxp, d/dyp), all within the frame. None when the
    window misses the frame."""
    if shape and shape[0] == "rot2d":
        if (m := render_rotated_spot(xp, yp, nx, ny, shape[1], shape[2], shape[3], pad=1 if ct is not None else 0, need_grad=True)) is None: return None
        psf, d_x, d_y = (apply_crosstalk(a, ct) for a in m[2:5]) if ct is not None else m[2:5]
        return m[0], m[1], psf, d_x, d_y  # type: ignore[return-value]
    sx, sy, kx, ky, bx = (*shape, None)[:5]   # beta_x: the x exponent (`spot_x_exponent`), None without it
    half, pad = drawn_half(shape), (1 if ct is not None else 0)
    if (win := spot_window(xp, yp, half, nx, ny, pad=pad)) is None:
        return None
    c, r, cols, rows = win
    in_x, in_y = np.abs(cols - c) <= half, np.abs(rows - r) <= half   # the drawn window; the padding ring stays zero
    gx, gy = np.where(in_x, _axis_fracs(cols, xp, sx, kx, bx), 0.0), np.where(in_y, _axis_fracs(rows, yp, sy, ky), 0.0)
    dgx, dgy = np.where(in_x, _axis_dfrac(cols, xp, sx, kx, bx), 0.0), np.where(in_y, _axis_dfrac(rows, yp, sy, ky), 0.0)
    psf, d_x, d_y = np.outer(gy, gx), np.outer(gy, dgx), np.outer(dgy, gx)
    if ct is not None:
        psf, d_x, d_y = apply_crosstalk(psf, ct), apply_crosstalk(d_x, ct), apply_crosstalk(d_y, ct)
    return int(rows[0]), int(cols[0]), psf, d_x, d_y


def exposure_peak(e_int: float, xp: float, yp: float, c: int, r: int, sig: float,
                  shape: tuple[float, float, float | None, float | None] | None,
                  ct: tuple[float, float, float, float] | None, nx: int, ny: int) -> float:
    """Truth's expected peak: for the round spot of width sig, its expected signal in pixel (row r, column c), the
    nearest pixel; with shape or crosstalk, the largest expected signal of the spot as drawn (`_drawn_spot`)."""
    if shape is None and ct is None:
        s2 = math.sqrt(2.0) * sig
        mx = 0.5 * (math.erf((c + 0.5 - xp) / s2) - math.erf((c - 0.5 - xp) / s2))
        my = 0.5 * (math.erf((r + 0.5 - yp) / s2) - math.erf((r - 0.5 - yp) / s2))
        return e_int * mx * my
    m = _drawn_spot(xp, yp, nx, ny, shape or (sig, sig, None, None), ct)
    return 0.0 if m is None else float(e_int * m[2].max())


def _spot_patch(xp: float, yp: float, b: float, s: float | tuple[Any, ...],
                ny: int, nx: int) -> tuple[int, int, int, int, np.ndarray] | None:
    """One pixel-integrated spot (row and column bounds, values), cut at 4 widths: s a width (round Gaussian) or
    (sigma_x, sigma_y, k_x, k_y), one profile per axis (`_axis_fracs`; k None: symmetric). None when the cut window
    misses the frame."""
    if isinstance(s, tuple) and s[0] == "rot2d":
        m = render_rotated_spot(xp, yp, nx, ny, s[1], s[2], s[3])
        return None if m is None else (m[0], m[0] + m[2].shape[0], m[1], m[1] + m[2].shape[1], b * m[2])
    sx, sy, kx, ky, bx = (*s, None)[:5] if isinstance(s, tuple) else (s, s, None, None, None)
    if (win := spot_window(xp, yp, drawn_half((sx, sy, kx, ky)), nx, ny)) is None:
        return None
    _, _, cols, rows = win
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1,
            b * np.outer(_axis_fracs(rows, yp, sy, ky), _axis_fracs(cols, xp, sx, kx, bx)))


def _geom_meta(vals: dict[str, Any]) -> dict[str, Any]:
    cam, sw = vals["camera"], vals["sweep"]
    px = cam["pixel_scale_mm"]
    px_m = [float(v) * 1e-3 for v in px] if isinstance(px, list) else float(px) * 1e-3
    dz_mm = sw.get("slice_spacing_mm")
    return {"origin_m": cam["origin_m"], "axis_signs": cam["axis_signs"], "pixel_scale_m": px_m,
            "slice_spacing_m": float(dz_mm) * 1e-3 if dz_mm is not None else None,
            "planar_only": dz_mm is None}


def sheet_span(info: dict[str, Any], sw: dict[str, Any], dt_f: float, half_e: float,
               fwd: list[int], turn_order: list[int], *, turn_scale: float = 1.0,
               turn_shift: float = 0.0) -> tuple[float, float] | None:
    if info["reason"] == "partial_sweep":
        return None
    s_idx, direc, pat = int(info["sweep"]), sw["sweep_direction"], sw["sweep_pattern"]
    asc = (direc in ("up", "sweep-relative") or (direc == "up_first" and s_idx % 2 == 0)
           or (direc == "down_first" and s_idx % 2 == 1))
    n_fwd = len(fwd)
    z_start, z_end = (0.0, float(n_fwd - 1)) if asc else (float(n_fwd - 1), 0.0)
    if info["active"]:
        zc = float(info["z_sl"])
        v_fwd = (1.0 if asc else -1.0) / dt_f if n_fwd > 1 else 0.0
        return zc - v_fwd * half_e, zc + v_fwd * half_e
    sl = int(info["slice_idx"])
    if pat == "sawtooth":
        m_turn = max(1, len(turn_order))
        j = turn_order.index(sl) if sl in turn_order else 0
        if turn_scale == 1.0 and turn_shift == 0.0:
            v_fb = (z_start - z_end) / (m_turn * dt_f)
            zm = z_end + ((j + 0.5) / m_turn) * (z_start - z_end)
        else:
            s_fwd, z_mid = (1.0 if asc else -1.0), 0.5 * (z_start + z_end)
            z_start_t = z_mid + s_fwd * turn_shift + 0.5 * turn_scale * (z_start - z_end)
            z_end_t = z_mid + s_fwd * turn_shift - 0.5 * turn_scale * (z_start - z_end)
            v_fb = (z_start_t - z_end_t) / (m_turn * dt_f)
            zm = z_end_t + ((j + 0.5) / m_turn) * (z_start_t - z_end_t)
        return zm - v_fb * half_e, zm + v_fb * half_e
    zd = z_start if sl < min(fwd) else z_end
    return zd, zd


_sheet_span = sheet_span


def _npz_bytes(img: np.ndarray) -> bytes:
    npy = io.BytesIO()
    np.save(npy, img, allow_pickle=False)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("img.npy", date_time=ZIP_TIME), npy.getvalue(),
                    compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def _draw_brightness(
    opt: dict[str, Any], traj_sc: np.ndarray, c_cnt: np.ndarray, c_b: np.ndarray,
    *, bm_planar: bool, mode: str, rng: np.random.Generator,
) -> np.ndarray:
    flux, sd = float(opt["spot_flux_counts"]), float(opt["brightness_sd"])
    if mode == "random":
        b = flux * np.exp(rng.normal(0.0, sd, size=len(traj_sc)))
        return b * c_b[traj_sc] if not bool(np.all(c_b == 1.0)) else b
    if mode != "matched":
        raise ValueError(f"Unsupported --brightness-mode {mode!r}")
    out = np.empty(len(traj_sc), dtype=float)
    use_geomean = (not bm_planar) and len(c_cnt) == 1
    for c, n_c in enumerate(int(x) for x in c_cnt):
        if n_c <= 0:
            continue
        if n_c == 1:
            raw = np.ones(1, dtype=float)
        else:
            z = norm.ppf((np.arange(n_c, dtype=float) + 0.5) / n_c)
            q = (z - float(np.mean(z))) / float(np.std(z, ddof=0))
            raw = np.exp(sd * q)
        scale = 1.0 if use_geomean else float(np.median(raw))
        out[traj_sc == c] = rng.permutation((flux * float(c_b[c])) * (raw / scale))
    return out


def _brightness_factors(
    opt: dict[str, Any], traj_sc: np.ndarray, n_cls: int, n_rows: int, seed: int,
) -> np.ndarray | None:
    """One brightness factor (median 1) per sweep row and particle: exp of a draw per crossing with the SD of the
    particle's class (optics.brightness_crossing_sd; own stream [seed, 9]) plus a draw per sweep shared by every
    particle (optics.brightness_sweep_sd; own stream [seed, 11]). None when both are absent, empty or zero."""
    def num(v: Any) -> bool:
        return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))

    raw_c, raw_s = opt.get("brightness_crossing_sd"), opt.get("brightness_sweep_sd")
    raw_c = [] if raw_c is None or (isinstance(raw_c, str) and raw_c == "") else raw_c
    raw_s = 0.0 if raw_s is None or (isinstance(raw_s, str) and raw_s == "") else raw_s
    if not (isinstance(raw_c, (list, tuple, np.ndarray)) and all(map(num, np.ravel(np.asarray(raw_c, dtype=object))))):
        raise ValueError("optics.brightness_crossing_sd must be a list of numbers, one per size class")
    if not num(raw_s):
        raise ValueError("optics.brightness_sweep_sd must be a number")
    c_sd = np.asarray(raw_c, dtype=float) if len(raw_c) else None
    s_sd = float(raw_s)
    if c_sd is not None and (c_sd.shape != (n_cls,) or not bool(np.all(np.isfinite(c_sd))) or bool(np.any(c_sd < 0.0))):
        raise ValueError("optics.brightness_crossing_sd needs one finite value >= 0 per size class")
    if not (math.isfinite(s_sd) and s_sd >= 0.0):
        raise ValueError("optics.brightness_sweep_sd must be a finite number >= 0")
    has_c = c_sd is not None and bool(np.any(c_sd > 0.0))
    if not has_c and s_sd == 0.0:
        return None
    log_f = np.zeros((n_rows, traj_sc.size))
    if has_c:
        log_f += np.random.default_rng([int(seed), 9]).standard_normal(log_f.shape) * c_sd[traj_sc]  # type: ignore
    if s_sd > 0.0:
        log_f += np.random.default_rng([int(seed), 11]).standard_normal((n_rows, 1)) * s_sd
    return np.exp(log_f)


def pixel_crosstalk(opt: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """The optional pixel crosstalk (optics.pixel_crosstalk): the shares of each pixel's signal that appear in its
    +x, -x, +y and -y neighbour (x columns, y rows). None when absent, empty or all zero."""
    raw = opt.get("pixel_crosstalk")
    if raw is None or (isinstance(raw, str) and raw == "") or (isinstance(raw, (list, tuple)) and len(raw) == 0):
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 4 and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v)) and float(v) >= 0.0 for v in raw)
    if not ok or sum(float(v) for v in raw) >= 1.0:
        raise ValueError("optics.pixel_crosstalk needs four finite shares >= 0 (to +x, -x, +y, -y) summing below 1")
    ct = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    return ct if any(v > 0.0 for v in ct) else None


def sheet_exponents(opt: dict[str, Any]) -> tuple[float, float] | None:
    """The optional shape of the split sheet's halves (optics.sheet_exponents): (beta_up, beta_down), each half
    exp(-|d / w|^beta) with the half-maximum width of sheet_fwhm_up_mm or sheet_fwhm_down_mm. None when absent, empty
    or [2, 2] (Gaussian halves)."""
    raw = opt.get("sheet_exponents")
    if raw is None or (isinstance(raw, str) and raw == "") or (isinstance(raw, (list, tuple)) and len(raw) == 0):
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 2 and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v)) and 0.5 <= float(v) <= 8.0 for v in raw)
    if not ok:
        raise ValueError("optics.sheet_exponents needs two exponents in [0.5, 8] (upper half, lower half)")
    if opt.get("sheet_fwhm_up_mm") is None or opt.get("sheet_fwhm_down_mm") is None:
        raise ValueError("optics.sheet_exponents needs the split sheet (optics.sheet_fwhm_up_mm and sheet_fwhm_down_mm)")
    b = (float(raw[0]), float(raw[1]))
    return None if b == (2.0, 2.0) else b


def spot_skew(opt: dict[str, Any], law: tuple[float, float, float, float] | None
              ) -> tuple[float, float, float, float, float] | None:
    """The optional spot skew (optics.spot_skew_px = [b_x, c_x, b_y, c_y], px) and the factor on its growth above
    focus (optics.spot_skew_above_focus, a; absent or empty: 1): on each axis the spot is a split Gaussian whose
    half-widths differ by 2 k, k = b + c (z_f - z) below the width law's focus depth z_f (slices) and
    k = b + a c (z - z_f) above it. Returns (b_x, c_x, b_y, c_y, a); None when the skew is absent, empty or all zero;
    it needs the spot width law."""
    raw_a = opt.get("spot_skew_above_focus")
    a = 1.0
    if not (raw_a is None or (isinstance(raw_a, str) and raw_a == "")):
        if not (isinstance(raw_a, (int, float, np.integer, np.floating)) and not isinstance(raw_a, (bool, np.bool_))
                and math.isfinite(float(raw_a)) and float(raw_a) >= 0.0):
            raise ValueError("optics.spot_skew_above_focus needs one finite number >= 0")
        a = float(raw_a)
    raw = opt.get("spot_skew_px")
    if raw is None or (isinstance(raw, str) and raw == "") or (isinstance(raw, (list, tuple)) and len(raw) == 0):
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 4 and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v)) for v in raw)
    if not ok:
        raise ValueError("optics.spot_skew_px needs four finite numbers (b_x, c_x, b_y, c_y)")
    sk = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    if not any(v != 0.0 for v in sk):
        return None
    if law is None:
        raise ValueError("optics.spot_skew_px needs the spot width law (optics.spot_sigma_focus_px and its fields)")
    return (*sk, a)


def spot_focus_y(opt: dict[str, Any], law: tuple[float, float, float, float] | None) -> float | None:
    """The optional in-focus spot width along y (optics.spot_sigma_focus_y_px, px): the y axis then follows the width
    law with this s0 (x keeps optics.spot_sigma_focus_px). None when absent, empty or equal to the x width; it needs the
    spot width law."""
    raw = opt.get("spot_sigma_focus_y_px")
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    if not (isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, (bool, np.bool_))
            and math.isfinite(float(raw)) and float(raw) > 0.0):
        raise ValueError("optics.spot_sigma_focus_y_px needs one finite width > 0 (px)")
    if law is None:
        raise ValueError("optics.spot_sigma_focus_y_px needs the spot width law (optics.spot_sigma_focus_px and its fields)")
    return None if float(raw) == law[0] else float(raw)   # equal to the x width: round spots, as without the field


def spot_x_exponent(opt: dict[str, Any], law: tuple[float, float, float, float] | None,
                    sk: tuple[float, float, float, float, float] | None) -> tuple[float, float, float, float] | None:
    """The optional flat-topped spot profile along x (optics.spot_x_exponent = [beta_far, d_far, beta_near, d_near]):
    x is the symmetric generalized Gaussian exp(-|t / w|^beta) with the law's width as its SD, beta = beta_far at
    depth below focus d = z_f - z >= d_far (slices), beta_near at d <= d_near, linear between. None when absent, empty
    or both exponents 2 (Gaussian); it needs the spot width law and no x skew."""
    raw = opt.get("spot_x_exponent")
    if raw is None or (isinstance(raw, str) and raw == "") or (isinstance(raw, (list, tuple)) and len(raw) == 0):
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 4 and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
        and math.isfinite(float(v)) for v in raw)
    xb = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])) if ok else None
    if xb is None or not (2.0 <= xb[0] <= 10.0 and 2.0 <= xb[2] <= 10.0 and xb[1] > xb[3]):
        raise ValueError("optics.spot_x_exponent needs [beta_far, d_far, beta_near, d_near]: exponents in [2, 10], "
                         "d_far > d_near (slices below focus)")
    if xb[0] == 2.0 and xb[2] == 2.0:
        return None   # Gaussian: frames byte for byte as without the field
    if law is None:
        raise ValueError("optics.spot_x_exponent needs the spot width law (optics.spot_sigma_focus_px and its fields)")
    if sk is not None and (sk[0] != 0.0 or sk[1] != 0.0):
        raise ValueError("optics.spot_x_exponent draws a symmetric x profile: clear the x terms of optics.spot_skew_px")
    return xb


def spot_shape_at(sig_x: float, law: tuple[float, float, float, float], sk: tuple[float, float, float, float, float] | None,
                  s0y: float | None, z_sl: float, offset: float,
                  xb: tuple[float, float, float, float] | None = None) -> float | tuple[Any, ...]:
    """How `_spot_patch` draws one spot of law width sig_x at depth z_sl (slices) with its width offset: sig_x itself
    (round) when neither the skew, the y focus width nor the x exponent is set, else (sigma_x, sigma_y, k_x, k_y):
    sigma_y from the law with s0 = s0y, and k per axis (`spot_skew`), kept within 0.9 of that axis's width (None: no
    skew); with xb (`spot_x_exponent`), a fifth element beta_x at this depth below focus."""
    if sk is None and s0y is None and xb is None:
        return sig_x
    sig_y = sig_x if s0y is None else spot_sigma_at((s0y, law[1], law[2], law[3]), z_sl, offset)
    if sk is None:
        base: tuple[Any, ...] = (sig_x, sig_y, None, None)
    else:
        d = abs(z_sl - law[2]) if sk[4] == 1.0 else (law[2] - z_sl if z_sl < law[2] else sk[4] * (z_sl - law[2]))
        base = (sig_x, sig_y, min(max(sk[0] + sk[1] * d, -0.9 * sig_x), 0.9 * sig_x),
                min(max(sk[2] + sk[3] * d, -0.9 * sig_y), 0.9 * sig_y))
    if xb is None:
        return base
    bf, df, bn, dn = xb
    d_f = law[2] - z_sl   # depth below focus (slices)
    bx = bf if d_f >= df else bn if d_f <= dn else bn + (bf - bn) * (d_f - dn) / (df - dn)
    return (*base, bx)


def apply_crosstalk(sig: np.ndarray, ct: tuple[float, float, float, float] | None) -> np.ndarray:
    """The noiseless signal image after pixel crosstalk: each pixel keeps 1 - sum(ct) of its signal and gives the
    shares ct = (+x, -x, +y, -y) to those neighbours; a share leaving the frame is lost. ct None: sig itself."""
    if ct is None:
        return sig
    px, mx, py, my = ct
    out = sig * (1.0 - (px + mx + py + my))
    out[:, 1:] += px * sig[:, :-1]
    out[:, :-1] += mx * sig[:, 1:]
    out[1:, :] += py * sig[:-1, :]
    out[:-1, :] += my * sig[1:, :]
    return out


def render_trajectory(
    vals: dict[str, Any], traj: dict[str, Any], *, seed: int = 101, noise: bool = True, stride: int = 1,
    release_tier: str = "dev", brightness_mode: str = "random",
    seed_salt: str | None = None, hide_seed: bool = False,
    workers: int = 1, _npz_out: list[bytes] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any], dict[str, Any], dict[str, Any]]:
    nw = resolve_workers(workers)
    if int(stride) != 1:
        raise ValueError(f"--stride {stride} is outside render scope (only --stride 1)")
    if release_tier not in ("dev", "frozen"):
        raise ValueError(f"Unsupported --release-tier {release_tier!r}")
    cam, sw, opt = vals["camera"], vals["sweep"], vals["optics"]
    if opt["spot_shape"] != "gaussian":
        raise ValueError(
            f"spot_shape={opt['spot_shape']!r} outside rendering scope (only 'gaussian')")
    tmeta = json.loads(str(traj["meta_json"].item()))
    src_kind = str(tmeta.get("source", ""))
    if src_kind not in ("simulation", "replay"):
        raise ValueError(f"truth_traj source={src_kind!r} must be 'simulation' or 'replay'")
    dt_f = 1.0 / float(cam["frame_rate_hz"])
    traj_t, traj_x, traj_v, traj_a = traj["t"], traj["x"], traj["v"], traj["a"]
    if abs(float(tmeta["dt_s"]) - dt_f) > 1e-9 * dt_f or (
        len(traj_t) > 1 and not np.allclose(np.diff(traj_t), dt_f, rtol=1e-6, atol=0.0)
    ):
        raise ValueError(f"Trajectory dt_s={tmeta['dt_s']} != camera frame dt={dt_f}")
    nx, ny, bd = int(cam["width_px"]), int(cam["height_px"]), int(cam["bit_depth"])
    if bd > 16:
        raise ValueError(f"Unsupported camera.bit_depth={bd} (> 16)")
    fps, phase = int(sw["frames_per_sweep"]), int(sw["phase_offset_frames"])
    ids = np.asarray(traj["ids"], dtype=np.int64)
    n_files = len(traj_t) // fps
    n_frames = n_files * fps
    n_sweeps = max(0, (n_frames - phase) // fps)
    if n_sweeps < 1:
        raise ValueError(f"Trajectory too short ({len(traj_t)} snapshots) for >= 1 complete sweep")
    n_p = len(ids)
    if "size_class" not in traj or "mass_kg" not in traj:
        raise ValueError("truth_traj missing required size_class or mass_kg arrays")
    sc = resolve_size_classes(vals, require_drag=False)
    c_cnt, c_mass, c_b = sc["class_count"], sc["class_mass_kg"], sc["class_relative_brightness"]
    traj_sc = np.asarray(traj["size_class"], dtype=np.int64)
    traj_m = np.asarray(traj["mass_kg"], dtype=np.float64)
    if traj_sc.shape != (n_p,) or traj_m.shape != (n_p,):
        raise ValueError(f"truth_traj size_class/mass_kg shape mismatch (expected {(n_p,)})")
    if bool(np.any((traj_sc < 0) | (traj_sc >= len(c_cnt)))):
        raise ValueError(f"truth_traj size_class out of range 0..{len(c_cnt) - 1}")
    if not np.array_equal(np.bincount(traj_sc, minlength=len(c_cnt)), c_cnt):
        raise ValueError("truth_traj size_class counts do not match setup particles.size_classes")
    if not np.allclose(traj_m, c_mass[traj_sc], rtol=1e-9, atol=0.0):
        raise ValueError("truth_traj mass_kg does not match setup class masses")
    turn = [int(i) for i in sw["turn_slice_indices"]]
    fwd = [int(i) for i in sw["forward_slice_indices"]] or [s for s in range(fps) if s not in turn]
    turn_order = sorted(i for i in turn if i > max(fwd)) + sorted(i for i in turn if i < min(fwd))
    gmeta = _geom_meta(vals)
    dz_m = gmeta["slice_spacing_m"]
    planar = dz_m is None
    if not planar and opt.get("sheet_fwhm_mm") is None:
        raise ValueError("3D rendering with slice_spacing_mm set requires optics.sheet_fwhm_mm")
    fwhm_sl = 0.0 if planar else (float(opt["sheet_fwhm_mm"]) * 1e-3) / float(dz_m)
    sig_z = fwhm_sl * FWHM_TO_SIGMA
    sig_xy = float(opt["spot_sigma_px"])
    half_xy = int(math.ceil(4.0 * sig_xy)) + 1
    law = spot_width_law(opt)
    if law is not None and planar:
        raise ValueError("optics.spot_sigma_focus_px (spot width law) needs depth: set sweep.slice_spacing_mm")
    fw_up, fw_dn = opt.get("sheet_fwhm_up_mm"), opt.get("sheet_fwhm_down_mm")
    if (fw_up is None) != (fw_dn is None) or (fw_up is not None and (planar or opt["sheet_profile"] != "gaussian")):
        raise ValueError("optics.sheet_fwhm_up_mm and sheet_fwhm_down_mm go together, with depth and a gaussian sheet")
    sh_up, sh_dn = ((None, None) if fw_up is None else
                    tuple(float(v) * 1e-3 / float(dz_m) * FWHM_TO_SIGMA for v in (fw_up, fw_dn)))
    sh_b = sheet_exponents(opt)   # None: Gaussian halves, frames byte for byte as without the field
    cam_slice = vsi.Camera(nx=nx, ny=ny, nz=1, dz=1.0, sheet_fwhm=1.0, psf_sigma=sig_xy,
                           flux=1.0, bit_depth=bd)
    cam_vol = vsi.Camera(nx=nx, ny=ny, nz=1 if planar else len(fwd))
    exp_s, half_e = float(cam["exposure_us"]) * 1e-6, 0.5 * float(cam["exposure_us"]) * 1e-6
    bg_sl = opt["background_by_slice_counts"]
    read_n, shot_n = float(opt["read_noise_counts"]), bool(opt["shot_noise"])
    gain = float(opt["gain_counts_per_e"])
    g_codes = cam.get("grey_codes") or []
    g_levels = cam.get("grey_linear_levels") or []
    g_rule = str(cam.get("grey_map_rule") or "plain_linear")
    full_scale = float((1 << bd) - 1)
    has_map = bool(g_levels)
    grey_map_local_step(0.0, g_codes, g_levels, full_scale=full_scale)
    g_step: float | Callable[[np.ndarray], np.ndarray] = (
        (lambda mu: grey_map_local_step(mu, g_codes, g_levels, full_scale=full_scale)) if has_map else 1.0
    )
    top = min(float(opt["saturation_level"]), float(g_levels[-1]) if has_map else full_scale)
    top_is_int = top == float(int(top))
    scored_max_px = float(vals["benchmark"]["scored_crlb_max_px"])
    dtype = np.uint8 if bd <= 8 else np.uint16
    rng = np.random.default_rng(int(seed))
    bright = _draw_brightness(
        opt, traj_sc, c_cnt, c_b,
        bm_planar=bool(vals["benchmark"].get("planar_only")), mode=brightness_mode, rng=rng,
    )
    w_off = (np.random.default_rng([int(seed), 7]).normal(0.0, law[3], size=(n_files, n_p))
             if law is not None and law[3] > 0.0 else None)   # own stream: the frames' noise draws stay as they were
    b_fac = _brightness_factors(opt, traj_sc, len(c_cnt), n_files, int(seed))   # None: no brightness spreads
    ct = pixel_crosstalk(opt)   # None: no crosstalk, frames byte for byte as without the field
    sk = spot_skew(opt, law)   # None: symmetric spots, frames byte for byte as without the field
    s0y = spot_focus_y(opt, law)   # None: the y width equals the x width, frames byte for byte as without the field
    xb = spot_x_exponent(opt, law, sk)   # None: Gaussian x profile, frames byte for byte as without the field
    so = parse_spot_optics(opt, law, sk, xb)
    cr = parse_camera_response(cam, opt, fps, ny, nx, full_scale, seed=int(seed))
    if planar and opt.get("sheet_params"):
        raise ValueError("optics.sheet_params needs depth: set sweep.slice_spacing_mm")
    sm = None if planar else parse_sheet_model(opt, float(sw["slice_spacing_mm"]), len(fwd))
    sz = float(cam["axis_signs"][2])
    cfg: dict[str, Any] = {
        "n_frames": n_frames, "fps": fps, "phase": phase, "ny": ny, "nx": nx, "bd": bd,
        "dtype": str(np.dtype(dtype)), "n_p": n_p, "ids": ids, "bright": bright, "b_fac": b_fac,
        "sw": sw, "gmeta": gmeta, "planar": planar, "dz_m": dz_m, "sz": sz,
        "dt_f": dt_f, "half_e": half_e, "fwd": fwd, "turn_order": turn_order,
        "sig_z": sig_z, "fwhm_sl": fwhm_sl, "sheet_profile": opt["sheet_profile"],
        "sh_up": sh_up, "sh_dn": sh_dn, "sig_xy": sig_xy, "half_xy": half_xy,
        "law": law, "bg_sl": bg_sl, "read_n": read_n, "shot_n": shot_n, "gain": gain,
        "noise": noise, "has_map": has_map, "g_codes": list(g_codes), "g_levels": list(g_levels),
        "full_scale": full_scale, "top": top, "scored_max_px": scored_max_px, "crosstalk": ct,
        "skew": sk, "focus_y": s0y, "sheet_betas": sh_b, "x_beta": xb,
        "spot_optics": so, "cam_resp": cr, "sheet_model": sm, "seed": int(seed),
    }
    if nw > 1 and n_files > 1:
        pack_npz = _npz_out is not None
        out_items, exp_cols = render_sweeps_parallel(
            cfg=cfg, n_files=n_files, w_off=w_off, traj_x=traj_x, traj_v=traj_v,
            top_is_int=top_is_int, rng=rng, max_workers=nw, pack_npz=pack_npz,
        )
        if _npz_out is not None:
            _npz_out.extend(out_items)
            sweep_imgs = []
        else:
            sweep_imgs = out_items
    else:
        exp_cols = ([], [], [], [], [], [], [], [], [])
        sweep_imgs, clamp_hits = [], [0]
        for f_block in range(n_files):
            stack = np.empty((fps, ny, nx), dtype=dtype)
            for s_off in range(fps):
                f = f_block * fps + s_off
                bg, pix_f, b_f, sg_f = _compute_frame_spots(f, traj_x[f], traj_v[f], cfg, w_off, g_step, exp_cols, clamp_hits)
                if law is not None or so is not None:
                    sig = _draw_spots(pix_f, b_f, sg_f, ny, nx)
                else:
                    sig = (vsi.expected_counts(np.asarray(pix_f, dtype=float), np.asarray(b_f, dtype=float),
                                               cam_slice)[0]
                           if pix_f else np.zeros((ny, nx), dtype=float))
                sig = apply_crosstalk(sig, ct)
                if cr is not None:
                    stack[s_off] = apply_camera_frame(sig, int((f - phase) % fps), bg, f, int(seed), cr, gain, shot_n, noise, top, dtype)
                elif (not has_map and noise and shot_n and gain == 1.0
                        and read_n > 0.0 and bg >= 0.0 and top_is_int):
                    cam_n = vsi.Camera(nx=nx, ny=ny, nz=1, background=bg, read_noise=read_n, bit_depth=bd)
                    stack[s_off] = np.minimum(vsi.add_noise(sig, cam_n, rng), int(top)).astype(dtype)
                else:
                    img = sig + bg
                    if noise:
                        if shot_n:
                            img = gain * rng.poisson(np.maximum(img, 0.0) / gain).astype(float)
                        if read_n > 0.0:
                            img = img + rng.normal(0.0, read_n, img.shape)
                    if has_map:
                        stack[s_off] = apply_grey_map(
                            np.clip(img, 0.0, top), g_codes, g_levels, full_scale=full_scale, dtype=dtype)
                    else:
                        stack[s_off] = np.clip(np.rint(img), 0.0, top).astype(dtype)
            sweep_imgs.append(stack)
        log_clamp_hits(clamp_hits[0])
    exp_f, exp_id, exp_x, exp_y, exp_i, exp_pk, exp_sx, exp_sy, exp_scored = exp_cols
    # Build sweep-level truth arrays and (for simulation) exact interval averages
    is_sim = src_kind == "simulation"
    terms = list(tmeta["terms"]) if is_sim else []
    K = n_sweeps
    tr: dict[str, Any] = {
        "t": np.empty(K), "ids": ids, "size_class": traj_sc, "mass_kg": traj_m,
        "xyz": np.empty((K, n_p, 3)), "pix": np.empty((K, n_p, 3)),
        "in_view": np.zeros((K, n_p), dtype=bool), "brightness": bright,
        "v": np.empty((K, n_p, 3)), "a": np.empty((K, n_p, 3)),
        "t_lit": np.empty((K, n_p)), "pix_at_lit": np.empty((K, n_p, 3)),
        **({"avg_valid": np.zeros((K, n_p), dtype=bool),
            "a_avg": np.full((K, n_p, 3), np.nan), "f_total": np.full((K, n_p, 3), np.nan),
            **{f"f_{tm}": np.full((K, n_p, 3), np.nan) for tm in terms}} if is_sim else {}),
        "exp_raw_frame": np.asarray(exp_f, dtype=np.int64),
        "exp_truth_id": np.asarray(exp_id, dtype=np.int64),
        "exp_x_px": np.asarray(exp_x, dtype=float), "exp_y_px": np.asarray(exp_y, dtype=float),
        "exp_intensity": np.asarray(exp_i, dtype=float), "exp_peak": np.asarray(exp_pk, dtype=float),
        "exp_crlb_x_px": np.asarray(exp_sx, dtype=float), "exp_crlb_y_px": np.asarray(exp_sy, dtype=float),
        "exp_scored": np.asarray(exp_scored, dtype=bool),
    }
    mid_frames: list[int] = []
    for s in range(K):
        f_list = [(f, info["z_sl"]) for f in range(phase + s * fps, phase + (s + 1) * fps)
                  if (info := map_raw_frame(f, n_frames, sw))["active"]]
        f_mid = f_list[len(f_list) // 2][0]
        mid_frames.append(f_mid)
        tr["t"][s], tr["xyz"][s], tr["v"][s], tr["a"][s] = (
            traj_t[f_mid], traj_x[f_mid], traj_v[f_mid], traj_a[f_mid])
        tr["pix"][s] = np.column_stack(meters_to_pixels(
            traj_x[f_mid, :, 0], traj_x[f_mid, :, 1], traj_x[f_mid, :, 2], gmeta))
        if planar:
            tr["t_lit"][s], tr["pix_at_lit"][s] = traj_t[f_mid], tr["pix"][s]
        else:
            fs = [fl[0] for fl in f_list]
            zs_sh = np.asarray([float(fl[1]) for fl in f_list])
            pix_s = np.stack([np.column_stack(meters_to_pixels(
                traj_x[f, :, 0], traj_x[f, :, 1], traj_x[f, :, 2], gmeta)) for f in fs], axis=0)
            for i in range(n_p):
                g = pix_s[:, i, 2] - zs_sh
                idx = next((j for j in range(len(fs) - 1) if g[j] == 0.0 or g[j] * g[j + 1] <= 0.0), None)
                if idx is None:
                    j0 = int(np.argmin(np.abs(g)))
                    tr["t_lit"][s, i], tr["pix_at_lit"][s, i] = traj_t[fs[j0]], pix_s[j0, i]
                else:
                    al = 0.0 if g[idx] == g[idx + 1] else max(0.0, min(1.0, -g[idx] / (g[idx + 1] - g[idx])))
                    tr["t_lit"][s, i] = (1.0 - al) * traj_t[fs[idx]] + al * traj_t[fs[idx + 1]]
                    tr["pix_at_lit"][s, i] = (1.0 - al) * pix_s[idx, i] + al * pix_s[idx + 1, i]
        pl = tr["pix_at_lit"][s]
        pl_v = np.column_stack([pl[:, 0], pl[:, 1], np.zeros(n_p)]) if planar else pl
        tr["in_view"][s] = vsi.in_view(pl_v, cam_vol)
        if is_sim and s >= 1:
            slc = slice(mid_frames[s - 1] + 1, f_mid + 1)
            tr["avg_valid"][s] = np.all(traj["avg_valid"][slc], axis=0)
            tr["a_avg"][s] = (tr["v"][s] - tr["v"][s - 1]) / (tr["t"][s] - tr["t"][s - 1])
            tr["f_total"][s] = np.mean(traj["f_total"][slc], axis=0)
            for tm in terms:
                tr[f"f_{tm}"][s] = np.mean(traj[f"f_{tm}"][slc], axis=0)
    slice_dt = dt_f if fps > 1 else 0.0
    if slice_dt == 0.0:
        del tr["t_lit"], tr["pix_at_lit"]
    rmeta = {
        "camera": {k: cam[k] for k in ("width_px", "height_px", "bit_depth", "pixel_scale_mm",
                                       "frame_rate_hz", "exposure_us", "axis_signs")},
        "origin": list(cam["origin_m"]), "n_frames": n_frames, "dt_frame": dt_f,
        "render_seed": None if (release_tier == "frozen" or hide_seed) else int(seed),
        "seed_sha256": hashlib.sha256(
            (f"{seed_salt}:{int(seed)}" if seed_salt else str(int(seed))).encode()
        ).hexdigest(),
        "release_tier": release_tier, "units": {"origin": "m", "dt_frame": "s", "slice_dt_s": "s"},
        "slice_dt_s": slice_dt, "sweep_pattern": sw["sweep_pattern"],
        "sweep_direction": sw["sweep_direction"], "turn_slice_indices": turn,
    }
    t_units = {"t": "s", "mass_kg": "kg", "xyz": "m", "pix": "px", "brightness": "counts", "v": "m/s",
               "a": "m/s^2", "exp_x_px": "px", "exp_y_px": "px", "exp_intensity": "counts",
               "exp_peak": "counts", "exp_crlb_x_px": "px", "exp_crlb_y_px": "px",
               **({"a_avg": "m/s^2", "f_total": "N", **{f"f_{tm}": "N" for tm in terms}} if is_sim else {})}
    if slice_dt > 0.0:
        t_units.update(t_lit="s", pix_at_lit="px")
    vis_rule = (f"drawn: exp_peak>=1.0; scored: max(exp_crlb_x_px,exp_crlb_y_px)<=benchmark.scored_crlb_max_px "
                f"(active camera_response V=gain*max(mu_i,0)*I[shot_noise&noise]+((temporal_rn^2+fpn_sigma^2) if noise else 0)"
                f"+active_code_width(mu_i+b_active)^2/12; grey_map_rule={g_rule}; comb={cr['comb_bin_edges']})"
                if cr is not None else VISIBILITY_RULE.format(rule=g_rule, step_mode="contracts.grey_map_local_step" if has_map else "1.0 (plain linear)"))
    tr_meta_base: dict[str, Any] = {
        "visibility_rule": vis_rule,
        "units": t_units, "source": src_kind,
        **({"averaging": {"method": "interval_mean", "window_s": fps * dt_f, "alignment": "backward"},
            "terms": terms} if is_sim else {}),
    }
    timing = {"time_unit": "s", "epoch": "exposure_midpoint", "raw_timestamp_meaning": "exposure_midpoint",
              "midpoint_offset_s": 0.0, "midpoint_offset_source": "known",
              "time_origin_utc": "2026-01-01T00:00:00Z", "t0_s": float(traj_t[0]), "dt_s": dt_f,
              "frame_rate_hz": float(cam["frame_rate_hz"]), "exposure_s": exp_s,
              "time_source": "synthetic", "frame_times_npy": None}
    return sweep_imgs, tr, rmeta, {"timing": timing, "tr_meta_base": tr_meta_base,
                                   "dtype": str(np.dtype(dtype)), "n_frames": n_frames}


def write_sweep_bundle(
    out_dir: Path, vals: dict[str, Any], sweep_imgs: list[np.ndarray], aux: dict[str, Any],
    *, archive_dest: Path | None = None, archive_write_path: Path | None = None,
    workers: int = 1, _npz_blobs: list[bytes] | None = None,
) -> tuple[Path, str]:
    """Write rendered sweep stacks as frames.zip (zip_sweep_npz) + manifest.json."""
    nw = resolve_workers(workers)
    blobs = _npz_blobs
    if blobs is None and nw > 1 and len(sweep_imgs) > 1:
        blobs = pack_sweeps_parallel(sweep_imgs, nw)
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive_dest is not None:
        final_z = archive_dest.resolve()
        zpath = archive_write_path.resolve() if archive_write_path is not None else final_z
        zpath.parent.mkdir(parents=True, exist_ok=True)
        src_ref = str(final_z)
    else:
        zpath, src_ref = out_dir / "frames.zip", "frames.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        if blobs is not None:
            for s, blob in enumerate(blobs):
                zf.writestr(zipfile.ZipInfo(f"sweep_{s:04d}.npz", date_time=ZIP_TIME), blob)
        else:
            for s, stack in enumerate(sweep_imgs):
                zf.writestr(zipfile.ZipInfo(f"sweep_{s:04d}.npz", date_time=ZIP_TIME), _npz_bytes(stack))
    cam, sw = vals["camera"], vals["sweep"]
    manifest = {
        "schema_version": "1.0", "dataset_id": vals["experiment"]["name"], "n_frames": aux["n_frames"],
        "source": {"path": src_ref, "kind": "zip_sweep_npz", "sweep_pattern": "sweep_{sweep:04d}.npz",
                   "slices_per_file": int(sw["frames_per_sweep"]),
                   "files": [{"path": src_ref, "sha256": file_sha256(zpath),
                              "bytes": zpath.stat().st_size}]},
        "image": {"width_px": int(cam["width_px"]), "height_px": int(cam["height_px"]),
                  "bit_depth": int(cam["bit_depth"]), "dtype": aux["dtype"]},
        "timing": aux["timing"], "warnings": [],
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mpath, manifest_identity(manifest, mpath)


def run(args: argparse.Namespace) -> int:
    def _refuse(reason: str, nxt: str) -> int:
        print(f"REFUSED [render]: {reason}\nNext: {nxt}")
        return 2
    setup_path, traj_path, out_dir = Path(args.setup), Path(args.traj), Path(args.out)
    try:
        vals, _ = load_setup(setup_path, required=SIMULATE_REQUIRED)
        validate_format("truth_traj", traj_path)
    except (OSError, ValueError) as exc:
        return _refuse(f"Invalid setup or trajectory: {exc}", "just simulate --preview")
    try:
        ref_pin = resolve_reference_pin(
            vals, getattr(args, "reference_kind", None), getattr(args, "reference_manifest", None))
        nw = resolve_workers(getattr(args, "workers", 1))
    except (OSError, ValueError) as exc:
        return _refuse(str(exc), f"just render --setup {setup_path} --traj {traj_path} --preview")
    try:
        with np.load(traj_path, allow_pickle=False) as d:
            traj = {k: d[k] for k in d.files}
        npz_blobs: list[bytes] | None = [] if nw > 1 else None
        imgs, tr, rmeta, aux = render_trajectory(
            vals, traj, seed=args.seed, noise=not args.no_noise, stride=args.stride,
            release_tier=getattr(args, "release_tier", "dev"),
            brightness_mode=getattr(args, "brightness_mode", "random"),
            seed_salt=getattr(args, "seed_salt", None),
            hide_seed=bool(getattr(args, "hide_seed", False)),
            workers=nw, _npz_out=npz_blobs,
        )
    except (OSError, KeyError, ValueError, RuntimeError, EOFError, BrokenProcessPool) as exc:
        return _refuse(str(exc), f"just render --setup {setup_path} --traj {traj_path} --preview")
    rmeta.update(ref_pin)
    arch_dest = Path(args.archive_dest).resolve() if getattr(args, "archive_dest", None) else None
    arch_write = Path(args.archive_write_path).resolve() if getattr(args, "archive_write_path", None) else None
    try:
        _, m_sha = write_sweep_bundle(
            out_dir, vals, imgs, aux, archive_dest=arch_dest, archive_write_path=arch_write,
            workers=nw, _npz_blobs=(npz_blobs or None),
        )
    except (OSError, KeyError, ValueError, RuntimeError, EOFError, BrokenProcessPool) as exc:
        return _refuse(str(exc), f"just render --setup {setup_path} --traj {traj_path} --preview")
    (out_dir / "meta.json").write_text(json.dumps(rmeta, indent=2) + "\n", encoding="utf-8")
    raw_setup = tomllib.loads(setup_path.read_text(encoding="utf-8"))
    pub = {k: v for k, v in raw_setup.items() if k != "simulation"}
    pub["data"]["archive_path"] = {"value": str(arch_dest) if arch_dest else "frames.zip", "source": "given", "note": "Rendered sweep archive"}
    pub["data"]["camera_file_format"] = {"value": "zip_sweep_npz", "source": "given", "note": "Sweep NPZ zip"}
    pub["data"]["run_sheet_path"] = {"value": "", "source": "given", "note": "Synthetic bundle"}
    pub["data"]["reference_tracks_path"] = {"value": "", "source": "given", "note": "Synthetic bundle"}
    pub["data"]["source_manifest_sha256"] = {
        "value": m_sha, "source": "computed", "note": "manifest_identity"}
    pub["data"].pop("source_archive_sha256", None)  # the source run's archive, not this bundle's
    (out_dir / "setup.toml").write_text(tomli_w.dumps(pub), encoding="utf-8")
    tr["meta_json"] = np.array(json.dumps({"manifest_sha256": m_sha, **aux["tr_meta_base"]}))
    tpath = out_dir.parent / f"{out_dir.name}_truth.npz"
    np.savez_compressed(tpath, **tr)
    staged_arch = arch_write if (arch_write is not None and arch_dest is not None and arch_write != arch_dest) else None
    validate_format("render_output", out_dir, archive_path=staged_arch)
    return 0

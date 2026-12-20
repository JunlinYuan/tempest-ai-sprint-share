"""Parallel sweep rendering helpers for tempest_track.render (bit-identical to serial)."""
from __future__ import annotations

import errno
import math
import mmap
import os
import tempfile
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np

from tempest_track._camera_response import apply_camera_frame
from tempest_track._vendor import synth_images as vsi
from tempest_track._workers import map_pool, worker_pool
from tempest_track.contracts import apply_grey_map, grey_map_local_step, map_raw_frame

RING_MAX_BYTES = 256 * 1024 * 1024


def _make_g_step(
    has_map: bool, g_codes: list[int], g_levels: list[float], full_scale: float,
) -> float | Any:
    if not has_map:
        return 1.0
    return lambda mu: grey_map_local_step(mu, g_codes, g_levels, full_scale=full_scale)


def _spot_patches_law(
    pix_f: list[tuple[float, float, float]],
    b_f: list[float],
    sg_f: list[Any],
    ny: int,
    nx: int,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    from tempest_track import render as rnd   # the serial path's own spot drawing, so both paths stay identical
    patches = (rnd._spot_patch(xp, yp, b, s, ny, nx) for (xp, yp, _), b, s in zip(pix_f, b_f, sg_f))
    return [p for p in patches if p is not None]


def _spot_patches_fixed(
    pix_f: list[tuple[float, float, float]],
    b_f: list[float],
    sig_xy: float,
    ny: int,
    nx: int,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    if not pix_f:
        return []
    patches: list[tuple[int, int, int, int, np.ndarray]] = []
    sig_z = 1.0 / 2.3548200450309493 / 1.0
    half = int(np.ceil(4 * sig_xy)) + 1
    s2 = math.sqrt(2.0) * sig_xy
    slices = np.array([0])
    for (xp, yp, zs), b in zip(np.asarray(pix_f, dtype=float), np.asarray(b_f, dtype=float)):
        c, r = int(round(xp)), int(round(yp))
        cols = np.arange(max(c - half, 0), min(c + half + 1, nx))
        rows = np.arange(max(r - half, 0), min(r + half + 1, ny))
        if not (len(cols) and len(rows)):
            continue
        gx = 0.5 * (vsi._erf((cols + 0.5 - xp) / s2) - vsi._erf((cols - 0.5 - xp) / s2))
        gy = 0.5 * (vsi._erf((rows + 0.5 - yp) / s2) - vsi._erf((rows - 0.5 - yp) / s2))
        w = 1.0 * b * np.exp(-0.5 * ((slices - zs) / sig_z) ** 2)
        patch = (w[:, None, None] * np.outer(gy, gx))[0]
        patches.append((int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1, patch))
    return patches


def _compute_frame_spots(
    f: int,
    traj_x_f: np.ndarray,
    traj_v_f: np.ndarray,
    cfg: dict[str, Any],
    w_off_map: dict[int, np.ndarray] | np.ndarray | None,
    g_step: float | Any,
    exp_cols: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]],
    clamp_hits: list[int] | None = None,
) -> tuple[float, list[tuple[float, float, float]], list[float], list[float]]:
    from tempest_track import render as rnd

    sw = cfg["sw"]
    info = map_raw_frame(f, cfg["n_frames"], sw)
    sl_bg = int((f - cfg["phase"]) % cfg["fps"])
    bg = float(cfg["bg_sl"][sl_bg])
    planar, sm = cfg["planar"], cfg.get("sheet_model")
    span = None if planar else rnd.sheet_span(
        info, sw, cfg["dt_f"], cfg["half_e"], cfg["fwd"], cfg["turn_order"],
        turn_scale=1.0 if sm is None else sm.turn_scale, turn_shift=0.0 if sm is None else sm.turn_shift,
    )
    pix_f: list[tuple[float, float, float]] = []
    b_f: list[float] = []
    sg_f: list[Any] = []   # widths, or (sigma_x, sigma_y, k_x, k_y) (render.spot_shape_at)
    if (planar and info["active"]) or (not planar and span is not None):
        n_p = cfg["n_p"]
        nx, ny = cfg["nx"], cfg["ny"]
        xp, yp, zs = rnd.meters_to_pixels(traj_x_f[:, 0], traj_x_f[:, 1], traj_x_f[:, 2], cfg["gmeta"])
        vz_sl = np.zeros(n_p) if planar else traj_v_f[:, 2] / (cfg["sz"] * float(cfg["dz_m"]))
        bright, b_fac = cfg["bright"], cfg["b_fac"]
        ids = cfg["ids"]
        law = cfg["law"]
        sig_xy, half_xy = cfg["sig_xy"], cfg["half_xy"]
        sig_z, fwhm_sl, sheet_profile = cfg["sig_z"], cfg["fwhm_sl"], cfg["sheet_profile"]
        sh_up, sh_dn = cfg["sh_up"], cfg["sh_dn"]
        half_e = cfg["half_e"]
        read_n, shot_n, gain, noise = cfg["read_n"], cfg["shot_n"], cfg["gain"], cfg["noise"]
        scored_max_px = cfg["scored_max_px"]
        exp_f, exp_id, exp_x, exp_y, exp_i, exp_pk, exp_sx, exp_sy, exp_scored = exp_cols
        w_row = None if w_off_map is None else w_off_map[info["sweep"] or 0]
        for i in range(n_p):
            if planar:
                wz = 1.0
            elif sm is not None:
                wz = rnd.sheet_model_weight(float(zs[i] - half_e * vz_sl[i]), float(zs[i] + half_e * vz_sl[i]),
                                            span[0], span[1], sm)  # type: ignore[index]
            else:
                wz = rnd.sheet_exposure_weight(
                    float(zs[i] - half_e * vz_sl[i]), float(zs[i] + half_e * vz_sl[i]),
                    span[0], span[1], sig_z, fwhm_sl, sheet_profile,  # type: ignore[index]
                    sigma_up=sh_up, sigma_down=sh_dn, betas=cfg.get("sheet_betas"),
                )
            if wz <= 0.0:
                continue
            e_int = (float(bright[i] * wz) if b_fac is None
                     else float(bright[i] * wz * b_fac[info["sweep"] or 0, i]))
            x_i, y_i = float(xp[i]), float(yp[i])
            pix_f.append((x_i, y_i, 0.0))
            b_f.append(e_int)
            sig_i, half_i = sig_xy, half_xy
            so = cfg["spot_optics"]
            if so is not None:
                off_i = 0.0 if (law is None or w_row is None) else float(w_row[i])
                sg_f.append(rnd.spot_shape_for_crossing(so, law, sig_xy, 0.0 if planar else float(zs[i]), off_i, cfg["seed"], int(ids[i]), info["sweep"] or 0, clamp_hits))
            elif law is not None:
                off_i = 0.0 if w_row is None else float(w_row[i])
                sig_i = rnd.spot_sigma_at(law, float(zs[i]), off_i)
                half_i = int(math.ceil(4.0 * sig_i)) + 1
                sg_f.append(rnd.spot_shape_at(sig_i, law, cfg["skew"], cfg["focus_y"], float(zs[i]), off_i, cfg.get("x_beta")))
            shp = sg_f[-1] if sg_f and isinstance(sg_f[-1], tuple) else None   # drawn shape
            if shp is not None or cfg["crosstalk"] is not None:   # the drawn window, with the crosstalk ring
                half_i = rnd.drawn_half(shp or (sig_i, sig_i, None, None)) + (1 if cfg["crosstalk"] is not None else 0)
            c0, r0 = int(round(x_i)), int(round(y_i))
            if -half_i <= c0 <= nx - 1 + half_i and -half_i <= r0 <= ny - 1 + half_i:
                c = min(max(c0, 0), nx - 1)
                r = min(max(r0, 0), ny - 1)
                pk = rnd.exposure_peak(e_int, x_i, y_i, c, r, sig_i, shp, cfg["crosstalk"], nx, ny)
                if pk >= 1.0:
                    sx_b, sy_b = rnd.exposure_crlb(
                        e_int, x_i, y_i, nx, ny, bg, sig_i, read_n, shot_n,
                        gain=gain, noise=noise, grey_step=g_step, shape=shp, crosstalk=cfg["crosstalk"],
                        camera_response=cfg.get("cam_resp"), sl_bg=sl_bg,
                    )
                    exp_f.append(f); exp_id.append(int(ids[i]))
                    exp_x.append(x_i); exp_y.append(y_i)
                    exp_i.append(e_int); exp_pk.append(pk)
                    exp_sx.append(sx_b); exp_sy.append(sy_b)
                    exp_scored.append(max(sx_b, sy_b) <= scored_max_px)
    return bg, pix_f, b_f, sg_f


def _worker_noiseless_chunk(
    task: tuple[int, int, np.ndarray, np.ndarray, dict[int, np.ndarray] | None, dict[str, Any], bool],
) -> tuple[list[Any], tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]]]:
    """Render a chunk of sweeps completely inside a worker when no per-pixel RNG is needed."""
    try:
        from tempest_track import render as rnd

        b0, b1, tx_chunk, tv_chunk, w_off_map, cfg, pack_npz = task
        fps, ny, nx, bd = cfg["fps"], cfg["ny"], cfg["nx"], cfg["bd"]
        dtype = np.dtype(cfg["dtype"])
        law = cfg["law"]
        has_map = cfg["has_map"]
        top = cfg["top"]
        g_codes, g_levels, full_scale = cfg["g_codes"], cfg["g_levels"], cfg["full_scale"]
        g_step = _make_g_step(has_map, g_codes, g_levels, full_scale)
        cam_slice = vsi.Camera(nx=nx, ny=ny, nz=1, dz=1.0, sheet_fwhm=1.0, psf_sigma=cfg["sig_xy"],
                               flux=1.0, bit_depth=bd)
        exp_cols: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]] = (
            [], [], [], [], [], [], [], [], [],
        )
        out_items: list[Any] = []
        f_base, clamp_hits = b0 * fps, [0]
        for f_block in range(b0, b1):
            stack = np.empty((fps, ny, nx), dtype=dtype)
            for s_off in range(fps):
                f = f_block * fps + s_off
                rel = f - f_base
                bg, pix_f, b_f, sg_f = _compute_frame_spots(
                    f, tx_chunk[rel], tv_chunk[rel], cfg, w_off_map, g_step, exp_cols, clamp_hits,
                )
                if law is not None or cfg["spot_optics"] is not None:
                    sig = rnd._draw_spots(pix_f, b_f, sg_f, ny, nx)
                else:
                    sig = (vsi.expected_counts(np.asarray(pix_f, dtype=float), np.asarray(b_f, dtype=float),
                                               cam_slice)[0]
                           if pix_f else np.zeros((ny, nx), dtype=float))
                sig_ct = rnd.apply_crosstalk(sig, cfg["crosstalk"])
                if (cr := cfg.get("cam_resp")) is not None:
                    stack[s_off] = apply_camera_frame(
                        sig_ct, int((f - cfg["phase"]) % fps), bg, f, cfg["seed"],
                        cr, cfg["gain"], cfg["shot_n"], cfg["noise"], top, dtype,
                    )
                elif has_map:
                    stack[s_off] = apply_grey_map(
                        np.clip(sig_ct + bg, 0.0, top), g_codes, g_levels, full_scale=full_scale, dtype=dtype)
                else:
                    stack[s_off] = np.clip(np.rint(sig_ct + bg), 0.0, top).astype(dtype)
            out_items.append(rnd._npz_bytes(stack) if pack_npz else stack)
        rnd.log_clamp_hits(clamp_hits[0])
        return out_items, exp_cols
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def _worker_pre_chunk(
    task: tuple[int, int, np.ndarray, np.ndarray, dict[int, np.ndarray] | None, dict[str, Any]],
) -> list[tuple[list[tuple[float, list[tuple[int, int, int, int, np.ndarray]]]], tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]]]]:
    """Compute per-sweep CRLB exposure rows and sparse spot patches before parent RNG."""
    try:
        from tempest_track import render as rnd
        b0, b1, tx_chunk, tv_chunk, w_off_map, cfg = task
        fps, ny, nx = cfg["fps"], cfg["ny"], cfg["nx"]
        law = cfg["law"]
        sig_xy = cfg["sig_xy"]
        g_step = _make_g_step(cfg["has_map"], cfg["g_codes"], cfg["g_levels"], cfg["full_scale"])
        f_base, clamp_hits = b0 * fps, [0]
        sweeps_out = []
        for f_block in range(b0, b1):
            exp_cols: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]] = (
                [], [], [], [], [], [], [], [], [],
            )
            frames_out: list[tuple[float, list[tuple[int, int, int, int, np.ndarray]]]] = []
            for s_off in range(fps):
                f = f_block * fps + s_off
                rel = f - f_base
                bg, pix_f, b_f, sg_f = _compute_frame_spots(
                    f, tx_chunk[rel], tv_chunk[rel], cfg, w_off_map, g_step, exp_cols, clamp_hits,
                )
                if law is not None or cfg["spot_optics"] is not None:
                    patches = _spot_patches_law(pix_f, b_f, sg_f, ny, nx)
                else:
                    patches = _spot_patches_fixed(pix_f, b_f, sig_xy, ny, nx)
                frames_out.append((bg, patches))
            sweeps_out.append((frames_out, exp_cols))
        rnd.log_clamp_hits(clamp_hits[0])
        return sweeps_out
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def _allocate_ring_file(fh: Any, total_bytes: int) -> bool:
    """Reserve non-sparse backing storage via posix_fallocate; return False if unavailable/unsupported."""
    if total_bytes <= 0:
        return True
    falloc = getattr(os, "posix_fallocate", None)
    if not callable(falloc):
        return False
    try:
        falloc(fh.fileno(), 0, total_bytes)
    except OSError as exc:
        if exc.errno in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
            return False
        raise
    return True


def _quantize_sweep(
    view: np.ndarray,
    fps: int,
    ny: int,
    nx: int,
    bd: int,
    dtype: Any,
    has_map: bool,
    top: float,
    g_codes: list[int],
    g_levels: list[float],
    full_scale: float,
    vsi_flags: list[bool],
    pack_npz: bool,
) -> Any:
    from tempest_track import render as rnd

    stack = np.empty((fps, ny, nx), dtype=dtype)
    top_vsi = float((1 << bd) - 1)
    top_int = int(top)
    for s_off in range(fps):
        img = view[s_off]
        if vsi_flags[s_off]:
            stack[s_off] = np.minimum(
                np.clip(np.rint(img), 0, top_vsi).astype(np.uint16), top_int,
            ).astype(dtype)
        elif has_map:
            stack[s_off] = apply_grey_map(
                np.clip(img, 0.0, top), g_codes, g_levels, full_scale=full_scale, dtype=dtype,
            )
        else:
            stack[s_off] = np.clip(np.rint(img), 0.0, top).astype(dtype)
    return rnd._npz_bytes(stack) if pack_npz else stack


def _worker_post_sweep(
    task: tuple[str, int, int, int, int, int, str, bool, float, list[int], list[float], float, list[bool], bool],
) -> Any:
    """Quantize a noisy sweep from the shared mmap slot and optionally compress to NPZ bytes."""
    try:
        (shm_path, slot_offset, fps, ny, nx, bd, dtype_str, has_map, top,
         g_codes, g_levels, full_scale, vsi_flags, pack_npz) = task
        dtype = np.dtype(dtype_str)
        with open(shm_path, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), length=0, access=mmap.ACCESS_READ)
            try:
                view = np.ndarray((fps, ny, nx), dtype=np.float64, buffer=mm, offset=slot_offset)
                res = _quantize_sweep(
                    view, fps, ny, nx, bd, dtype, has_map, top,
                    g_codes, g_levels, full_scale, vsi_flags, pack_npz,
                )
                del view
            finally:
                mm.close()
        return res
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def _worker_npz_bytes(stack: np.ndarray) -> bytes:
    try:
        from tempest_track import render as rnd
        return rnd._npz_bytes(stack)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def _future_result(fut: Future[Any]) -> Any:
    try:
        return fut.result()
    except (ValueError, BrokenProcessPool):
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def pack_sweeps_parallel(sweep_imgs: list[np.ndarray], max_workers: int) -> list[bytes]:
    """Compress sweep stacks to NPZ bytes in parallel across spawned workers."""
    pool_n = min(max_workers, len(sweep_imgs))
    try:
        return map_pool(_worker_npz_bytes, sweep_imgs, pool_n)
    except (ValueError, BrokenProcessPool):
        raise
    except Exception as exc:
        raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc


def _w_off_slice(
    w_off: np.ndarray | None, b0: int, b1: int, fps: int, n_frames: int, sw: dict[str, Any],
) -> dict[int, np.ndarray] | None:
    if w_off is None:
        return None
    needed: set[int] = set()
    for f in range(b0 * fps, b1 * fps):
        info = map_raw_frame(f, n_frames, sw)
        needed.add(info["sweep"] or 0)
    return {s_idx: w_off[s_idx] for s_idx in needed}


def _extend_exp(
    dst: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]],
    src: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]],
) -> None:
    for d, s in zip(dst, src):
        d.extend(s)


def render_sweeps_parallel(
    *,
    cfg: dict[str, Any],
    n_files: int,
    w_off: np.ndarray | None,
    traj_x: np.ndarray,
    traj_v: np.ndarray,
    top_is_int: bool,
    rng: np.random.Generator,
    max_workers: int,
    pack_npz: bool = False,
) -> tuple[list[Any], tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]]]:
    """Render all n_files sweeps using a spawned worker pool while matching serial output bit-for-bit."""
    from tempest_track import render as rnd
    pool_n = min(max_workers, n_files)
    n_frames, fps, ny, nx, bd, sw = cfg["n_frames"], cfg["fps"], cfg["ny"], cfg["nx"], cfg["bd"], cfg["sw"]
    read_n, shot_n, gain, noise, has_map = cfg["read_n"], cfg["shot_n"], cfg["gain"], cfg["noise"], cfg["has_map"]
    full_scale, top, crosstalk = cfg["full_scale"], cfg["top"], cfg["crosstalk"]
    dtype_str, g_codes_list, g_levels_list = cfg["dtype"], cfg["g_codes"], cfg["g_levels"]
    exp_all: tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]] = (
        [], [], [], [], [], [], [], [], [],
    )
    needs_rng = bool(noise and (shot_n or read_n > 0.0)) and cfg.get("cam_resp") is None

    if not needs_rng:
        chunk_sz = max(1, (n_files + pool_n * 2 - 1) // (pool_n * 2))
        tasks = [
            (
                b0, min(n_files, b0 + chunk_sz),
                traj_x[b0 * fps:min(n_files, b0 + chunk_sz) * fps],
                traj_v[b0 * fps:min(n_files, b0 + chunk_sz) * fps],
                _w_off_slice(w_off, b0, min(n_files, b0 + chunk_sz), fps, n_frames, sw),
                cfg,
                pack_npz,
            )
            for b0 in range(0, n_files, chunk_sz)
        ]
        try:
            results = map_pool(_worker_noiseless_chunk, tasks, pool_n)
        except (ValueError, BrokenProcessPool):
            raise
        except Exception as exc:
            raise RuntimeError(f"render worker failed: {type(exc).__name__}: {exc}") from exc
        out_items: list[Any] = []
        for items, exp_c in results:
            out_items.extend(items)
            _extend_exp(exp_all, exp_c)
        return out_items, exp_all

    # Noisy path: workers compute deterministic spot patches + CRLB ahead of the parent
    # and run post-RNG quantization (+ optional NPZ DEFLATE) via a bounded non-sparse mmap
    # ring buffer (strictly <= RING_MAX_BYTES; oversized sweeps quantize inline in parent),
    # while the parent runs only the exact sequential RNG stream in frame order.
    pre_chunk = max(1, min(4, (n_files // max(pool_n * 4, 1)) or 1))
    chunks = [(b0, min(n_files, b0 + pre_chunk)) for b0 in range(0, n_files, pre_chunk)]
    sweep_bytes = fps * ny * nx * 8
    max_mem_slots = RING_MAX_BYTES // max(sweep_bytes, 1)
    n_slots = min(n_files, pool_n * 2, max_mem_slots)
    max_pre_in_flight = max(2, pool_n)
    vsi_eligible = (not has_map) and noise and shot_n and gain == 1.0 and read_n > 0.0 and top_is_int
    out_slots: list[Any] = [None] * n_files
    work = np.empty((ny, nx), dtype=np.float64)

    def _fill_noisy_sweep(
        slot_buf: np.ndarray,
        work_buf: np.ndarray,
        frames_out: list[tuple[float, list[tuple[int, int, int, int, np.ndarray]]]],
    ) -> list[bool]:
        dst: np.ndarray | None = None
        try:
            vsi_flags: list[bool] = []
            for s_off, (bg, patches) in enumerate(frames_out):
                work_buf.fill(0.0)
                for r0, r1, c0, c1, patch in patches:
                    work_buf[r0:r1, c0:c1] += patch
                if crosstalk is not None:
                    np.copyto(work_buf, rnd.apply_crosstalk(work_buf, crosstalk))
                use_vsi = vsi_eligible and (bg >= 0.0)
                vsi_flags.append(use_vsi)
                np.add(work_buf, bg, out=work_buf)
                dst = slot_buf[s_off]
                if use_vsi:
                    np.copyto(dst, rng.poisson(work_buf), casting="unsafe")
                    dst += rng.normal(0.0, read_n, (ny, nx))
                else:
                    if shot_n:
                        np.maximum(work_buf, 0.0, out=work_buf)
                        if gain != 1.0:
                            np.divide(work_buf, gain, out=work_buf)
                        np.copyto(dst, rng.poisson(work_buf), casting="unsafe")
                        if gain != 1.0:
                            np.multiply(dst, gain, out=dst)
                    else:
                        np.copyto(dst, work_buf)
                    if read_n > 0.0:
                        dst += rng.normal(0.0, read_n, (ny, nx))
            return vsi_flags
        finally:
            dst = None
            slot_buf = None  # type: ignore[assignment]

    def _run_inline_quantize() -> tuple[list[Any], tuple[list[int], list[int], list[float], list[float], list[float], list[float], list[float], list[float], list[bool]]]:
        inline_buf = np.empty((fps, ny, nx), dtype=np.float64)
        with worker_pool(pool_n) as ex:
            pre_queue: deque[tuple[int, int, Future[Any]]] = deque()
            next_chunk = 0

            def _submit_pre_inline() -> None:
                nonlocal next_chunk
                while next_chunk < len(chunks) and len(pre_queue) < max_pre_in_flight:
                    b0, b1 = chunks[next_chunk]
                    next_chunk += 1
                    fut = ex.submit(
                        _worker_pre_chunk,
                        (
                            b0, b1,
                            traj_x[b0 * fps:b1 * fps],
                            traj_v[b0 * fps:b1 * fps],
                            _w_off_slice(w_off, b0, b1, fps, n_frames, sw),
                            cfg,
                        ),
                    )
                    pre_queue.append((b0, b1, fut))

            try:
                _submit_pre_inline()
                while pre_queue:
                    b0, b1, pre_fut = pre_queue.popleft()
                    chunk_res = _future_result(pre_fut)
                    _submit_pre_inline()
                    for off, (frames_out, exp_c) in enumerate(chunk_res):
                        f_block = b0 + off
                        _extend_exp(exp_all, exp_c)
                        vsi_flags = _fill_noisy_sweep(inline_buf, work, frames_out)
                        out_slots[f_block] = _quantize_sweep(
                            inline_buf, fps, ny, nx, bd, np.dtype(dtype_str), has_map, top,
                            g_codes_list, g_levels_list, full_scale, vsi_flags, pack_npz,
                        )
            except BaseException:
                for _, _, pf in pre_queue:
                    pf.cancel()
                raise
        return out_slots, exp_all

    if n_slots < 1:
        # Single float64 sweep exceeds RING_MAX_BYTES: keep pre-RNG parallel in workers and
        # quantize inline in parent without allocating an oversized ring file.
        return _run_inline_quantize()

    total_bytes = n_slots * sweep_bytes
    with tempfile.TemporaryDirectory(prefix="tempest_render_shm_") as tmpdir:
        shm_path = str(Path(tmpdir) / "ring.bin")
        with open(shm_path, "w+b") as fh:
            if not _allocate_ring_file(fh, total_bytes):
                return _run_inline_quantize()
            mm = mmap.mmap(fh.fileno(), length=total_bytes, access=mmap.ACCESS_WRITE)
            shm_arr: np.ndarray | None = np.ndarray((n_slots, fps, ny, nx), dtype=np.float64, buffer=mm)
            slot_buf: np.ndarray | None = None
            try:
                with worker_pool(pool_n) as ex:
                    pre_queue = deque()
                    post_in_flight: dict[Future[Any], tuple[int, int]] = {}
                    free_slots: deque[int] = deque(range(n_slots))
                    next_chunk = 0

                    def _submit_pre() -> None:
                        nonlocal next_chunk
                        while next_chunk < len(chunks) and len(pre_queue) < max_pre_in_flight:
                            b0, b1 = chunks[next_chunk]
                            next_chunk += 1
                            fut = ex.submit(
                                _worker_pre_chunk,
                                (
                                    b0, b1,
                                    traj_x[b0 * fps:b1 * fps],
                                    traj_v[b0 * fps:b1 * fps],
                                    _w_off_slice(w_off, b0, b1, fps, n_frames, sw),
                                    cfg,
                                ),
                            )
                            pre_queue.append((b0, b1, fut))

                    def _drain_post(*, block_for_one: bool) -> None:
                        if not post_in_flight:
                            return
                        done = [f for f in post_in_flight if f.done()]
                        if not done and block_for_one:
                            done_set, _ = wait(post_in_flight.keys(), return_when=FIRST_COMPLETED)
                            done = list(done_set)
                        for df in done:
                            fb, sid = post_in_flight.pop(df)
                            out_slots[fb] = _future_result(df)
                            free_slots.append(sid)

                    try:
                        _submit_pre()
                        while pre_queue:
                            b0, b1, pre_fut = pre_queue.popleft()
                            chunk_res = _future_result(pre_fut)
                            _submit_pre()
                            for off, (frames_out, exp_c) in enumerate(chunk_res):
                                f_block = b0 + off
                                _extend_exp(exp_all, exp_c)
                                _drain_post(block_for_one=not free_slots)
                                while not free_slots:
                                    _drain_post(block_for_one=True)
                                sid = free_slots.popleft()
                                assert shm_arr is not None
                                slot_buf = shm_arr[sid]
                                vsi_flags = _fill_noisy_sweep(slot_buf, work, frames_out)
                                slot_buf = None
                                pfut = ex.submit(
                                    _worker_post_sweep,
                                    (
                                        shm_path, sid * sweep_bytes, fps, ny, nx, bd, dtype_str,
                                        has_map, top, g_codes_list, g_levels_list, full_scale,
                                        vsi_flags, pack_npz,
                                    ),
                                )
                                post_in_flight[pfut] = (f_block, sid)

                        while post_in_flight:
                            _drain_post(block_for_one=True)
                    except BaseException:
                        for _, _, pf in pre_queue:
                            pf.cancel()
                        for pf in post_in_flight:
                            pf.cancel()
                        raise
            finally:
                slot_buf = None
                shm_arr = None
                mm.close()

    return out_slots, exp_all

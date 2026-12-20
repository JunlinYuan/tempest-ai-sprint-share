"""Lab PNAS CSV conversion, sweep/frame alignment, runtime aligned setups, and eval-clip export."""
from __future__ import annotations
import csv, json, math, os, zipfile; from pathlib import Path; from typing import Any
import numpy as np, tomlkit; from scipy import optimize as _opt, signal as _sig
from tempest_track.contracts import (RUN_SHEET_REQUIRED, file_sha256, load_setup, manifest_identity,
    pixels_to_meters, rebase_manifest_path, resolve_local_path, validate_format)
def convert_pnas_csv(src: Path, out: Path) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_name(f".{out.name}.tmp"); sws, nr = set(), 0
    try:
        with src.open(encoding="utf-8") as fi, tmp.open("w", encoding="utf-8", newline="") as fo:
            rd = csv.DictReader(fi); bk = "brightness" if "brightness" in (rd.fieldnames or ()) else "mass"
            w = csv.writer(fo); w.writerow(["frame", "particle", "x", "y", "z", "brightness"])
            for r in rd:
                fr, pid = int(float(r["frame"])), int(float(r["particle"]))
                vs = [float(r[k]) for k in ("x", "y", "z", bk)]
                if fr >= 0 and pid >= 0 and all(math.isfinite(v) for v in vs):
                    w.writerow([fr, pid, *(f"{v:.9g}" for v in vs)]); sws.add(fr); nr += 1
        validate_format("reference_tracks", tmp); tmp.replace(out)
    except Exception: tmp.unlink(missing_ok=True); raise
    return dict(path=str(out), sha256=file_sha256(out), n_rows=nr, n_sweeps=len(sws),
                sweep_min=min(sws, default=0), sweep_max=max(sws, default=-1))
def _ref_rows(p: Path, u: str) -> list[tuple[int, int, list[float]]]:
    m = 1.0 if u == "m" else 1e-3; _z = lambda v: float("nan") if v in ("", None) else float(v) * m
    with p.open(encoding="utf-8") as fh: return [(int(r["frame"]), int(r["particle"]),
        [float(r["x"]) * m, float(r["y"]) * m, _z(r.get("z"))]) for r in csv.DictReader(fh)]
def _load_ref(p: Path, u: str) -> dict[int, np.ndarray]:
    b: dict[int, list[list[float]]] = {}; [b.setdefault(f, []).append(x) for f, _, x in _ref_rows(p, u)]
    return {s: np.asarray(v, float) for s, v in b.items()}
def _desc(xy: np.ndarray) -> np.ndarray:
    if (n := xy.shape[0]) < 2: return np.zeros(5)
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)[np.triu_indices(n, 1)]
    return np.array([float(n), *np.quantile(np.sort(d), (0.0, 0.25, 0.5, 1.0))])
def _eval_off(off: int, ts: dict[int, Any], rs: dict[int, Any], pr: list[int], rm: float) -> Any:
    if len(ov := [s for s in pr if (s + off) in rs]) < 3: return None
    best, nr0 = None, rs[ov[0] + off].shape[0] * ts[ov[0]].shape[0]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        c = np.vstack([(rs[s + off][None, :, :2] - (ts[s][:, :2] * [sx, sy])[:, None, :]).reshape(-1, 2)
                       for s in ov[:4]])
        d2 = np.sum((c[:nr0, None, :] - c[None, :, :]) ** 2, axis=2)
        ox0, oy0 = np.median(c[d2[int(np.argmax(np.sum(d2 <= rm * rm, axis=1)))] <= rm * rm], axis=0)
        mt, mr, swm, nt = [], [], [], 0
        for s in ov:
            a, b = ts[s], rs[s + off]; nt += min(a.shape[0], b.shape[0])
            dm = np.linalg.norm((a[:, :2] * [sx, sy] + [ox0, oy0])[:, None, :] - b[None, :, :2], axis=2)
            ri, ci = _opt.linear_sum_assignment(np.where(dm <= rm, dm, 1e6)); ok = dm[ri, ci] <= rm
            if np.any(ok): mt.append(a[ri[ok]]); mr.append(b[ci[ok]]); swm.extend([s] * int(ok.sum()))
        if not mt: continue
        ta, ra = np.vstack(mt), np.vstack(mr)
        ox, oy = float(np.median(ra[:, 0] - sx * ta[:, 0])), float(np.median(ra[:, 1] - sy * ta[:, 1]))
        rms = float(np.sqrt(np.mean(np.sum((ra[:, :2] - (ta[:, :2] * [sx, sy] + [ox, oy])) ** 2, axis=1))))
        inl = float(ta.shape[0]) / max(nt, 1); sc = inl - rms / max(rm, 1e-9)
        if best is None or sc > best["sc"]:
            best = dict(offset=off, sx=sx, sy=sy, ox=ox, oy=oy, rms=rms, inl=inl, ta=ta, ra=ra,
                        sw_m=np.asarray(swm, np.int64), sc=sc)
    return best
def align_tracks_to_reference(tracks_path: Path, ref_csv: Path, setup: dict[str, Any], *,
        excluded_tool_sweeps: set[int] | None = None, excluded_ref_sweeps: set[int] | None = None,
        max_probe_sweeps: int = 80) -> dict[str, Any]:
    ex_t, ex_r = excluded_tool_sweeps or set(), excluded_ref_sweeps or set()
    cam, swc = setup["camera"], setup["sweep"]; px = cam["pixel_scale_mm"]
    px_x, px_y = ([float(v) * 1e-3 for v in px] if isinstance(px, (list, tuple)) else [float(px) * 1e-3] * 2)
    pl = bool(setup["benchmark"].get("planar_only")) or swc.get("slice_spacing_mm") in (None, "")
    dz = None if pl else float(swc["slice_spacing_mm"]) * 1e-3
    with np.load(tracks_path, allow_pickle=False) as d:
        tf, tx, ty, tz = d["frame"].astype(np.int64), d["x_px"], d["y_px"], d["z_sl"]
    ts = {int(s): np.column_stack(((tx[m] + .5) * px_x, (ty[m] + .5) * px_y, np.full(int(m.sum()), np.nan)
          if pl else (tz[m] + .5) * float(dz))) for s in np.unique(tf) if s not in ex_t for m in (tf == s,)}
    ru = str(setup["data"].get("reference_tracks_units") or "mm")
    rs = {s: v for s, v in _load_ref(ref_csv, ru).items() if s not in ex_r}
    tsw, rsw = [sorted(s for s, a in d_.items() if a.shape[0] >= 2) for d_ in (ts, rs)]
    miss = lambda r, **ex: dict(status="not found", reason=r, ref_sweep_offset=None, origin_m=None,
        axis_signs=None, z_sign_supported=False, histogram_registration_ok=False, **ex)
    if len(tsw) < 3 or len(rsw) < 3: return miss("insufficient_sweeps")
    pr = tsw[::max(1, len(tsw) // max_probe_sweeps)][:max_probe_sweeps]; r0, r1 = rsw[0], rsw[-1]
    ra_, rh = np.zeros((r1 - r0 + 1, 5)), np.zeros(r1 - r0 + 1, bool)
    for s in rsw: ra_[s - r0], rh[s - r0] = _desc(rs[s][:, :2]), True
    td = np.vstack([_desc(ts[s][:, :2]) for s in pr]); nn = max(float(np.median(ra_[rh, 1])), 1e-4)
    wt, pa = np.array([0.05, *(1.0 / nn,) * 4]), np.asarray(pr, np.int64)
    offs = np.arange(r0 - pr[-1], r1 - pr[0] + 1, dtype=np.int64); sca = np.full(offs.size, np.inf)
    for b0 in range(0, offs.size, 4096):
        ob = offs[b0:b0 + 4096]; ix = ob[:, None] + pa[None, :] - r0
        sf = np.clip(ix, 0, ra_.shape[0] - 1); vl = (ix >= 0) & (ix < ra_.shape[0]) & rh[sf]
        df = np.mean(np.abs((ra_[sf] - td[None, :, :]) * wt), axis=2); ct = np.sum(vl, axis=1)
        sca[b0:b0 + ob.size] = np.where(ct >= 3, np.sum(np.where(vl, df, 0), 1) / np.maximum(ct, 1), np.inf)
    top: list[int] = []
    for i in np.argsort(sca).tolist():
        if not math.isfinite(sca[i]) or len(top) >= 6: break
        if all(abs(int(offs[i]) - p) > 2 for p in top): top.append(int(offs[i]))
    rm = 0.35 * max(nn, float(setup["particles"].get("typical_spacing_mm") or 0) * 1e-3, 5e-4)
    if not (ev := sorted((e for o in top if (e := _eval_off(o, ts, rs, pr, rm))), key=lambda e: -e["sc"])):
        return miss("no_overlapping_candidate")
    best, sec = ev[0], (ev[1] if len(ev) > 1 else None)
    ta, ra, sx, sy, ox, oy = best["ta"], best["ra"], best["sx"], best["sy"], best["ox"], best["oy"]
    if best["inl"] < 0.60 or best["rms"] > 0.25 * rm / 0.35:
        return miss("low_inlier_or_high_rms", best_inlier=best["inl"], best_rms_m=best["rms"])
    if sec and not (best["rms"] < 0.55 * sec["rms"] or (best["inl"] - sec["inl"]) >= 0.15):
        return miss("insufficient_decoy_margin", best_offset=best["offset"], second_offset=sec["offset"])
    slp = lambda a, b: float(np.polyfit(a, b, 1)[0]) if np.std(a) > 1e-6 else 1.0
    scx, scy = slp(sx * ta[:, 0], ra[:, 0]), slp(sy * ta[:, 1], ra[:, 1])
    fov = max(float(cam["width_px"]) * px_x, float(cam["height_px"]) * px_y, 1e-3)
    if max(abs(scx - 1.0), abs(scy - 1.0)) > (st := min(0.05, max(0.015, 0.25 * nn / fov))):
        return miss("scale_ratio_mismatch", scale_x=scx, scale_y=scy, scale_tol=st)
    swu = np.unique(best["sw_m"]); _se = lambda r: (float(np.std([np.mean(r[best["sw_m"] == s]) for s in swu],
        ddof=1) / math.sqrt(len(swu))) if len(swu) > 1 else float(np.std(r)))
    sex, sey = _se((ra[:, 0] - (ox + sx * ta[:, 0])) / px_x), _se((ra[:, 1] - (oy + sy * ta[:, 1])) / px_y)
    dr = max(abs(scx - 1) * float(cam["width_px"]), abs(scy - 1) * float(cam["height_px"]))
    cdr = max(abs(scx - 1) * float(np.ptp(ta[:, 0])) / px_x, abs(scy - 1) * float(np.ptp(ta[:, 1])) / px_y)
    sz, oz, zsup, zc = 1, 0.0, False, None
    okz = (not pl and dz is not None) and (np.isfinite(ta[:, 2]) & np.isfinite(ra[:, 2]))
    if okz is not False and int(okz.sum()) >= 6 and np.std(ta[okz, 2]) > 1e-9 and np.std(ra[okz, 2]) > 1e-9:
        if abs(c := float(np.corrcoef(ta[okz, 2], ra[okz, 2])[0, 1])) >= 0.70:
            sz, zsup, zc = (1 if c >= 0 else -1), True, float(abs(c))
            oz = float(np.median(ra[okz, 2] - sz * ta[okz, 2]))
    return dict(status="matched", ref_sweep_offset=int(best["offset"]), origin_m=[ox, oy, oz],
        axis_signs=[int(sx), int(sy), int(sz)], z_sign_supported=zsup, z_corr=zc, scale_x=scx, scale_y=scy,
        inlier_fraction=float(best["inl"]), rms_xy_m=float(best["rms"]), origin_se_px=[sex, sey],
        scale_drift_px=float(dr), cloud_drift_px=float(cdr),
        histogram_registration_ok=bool(max(sex, sey) < 0.05 and dr < 0.05))
def write_aligned_setup(base_setup: Path, out_setup: Path, *, alignment: dict[str, Any], ref_csv: Path,
        spot_sigma_px: float | None = None, close_pass_distance_mm: float | None = None) -> Path:
    if not ref_csv.exists(): raise FileNotFoundError(f"Missing ref_csv: {ref_csv}")
    doc, nt = tomlkit.parse(base_setup.read_text()), "Temporary baseline alignment."
    ed: list[Any] = [("data", "reference_tracks_path", str(ref_csv.resolve()), "published, unconfirmed")]
    if alignment.get("status") == "matched":
        ed += [("camera", "origin_m", [float(v) for v in alignment["origin_m"]], "fitted"),
               ("camera", "axis_signs", [int(v) for v in alignment["axis_signs"]], "fitted")]
        if alignment.get("z_sign_supported") and doc["sweep"]["sweep_direction"]["value"] == "sweep-relative":
            ed.append(("sweep", "sweep_direction", "up", "fitted"))
    for s, k, v in (("optics", "spot_sigma_px", spot_sigma_px), ("benchmark", "close_pass_distance_mm",
        close_pass_distance_mm)):
        if v is not None and not doc[s][k]["value"]: ed.append((s, k, round(float(v), 4), "estimated"))
    for s, k, v, sr in ed: doc[s][k].update(value=v, source=sr, note=nt)
    out_setup.parent.mkdir(parents=True, exist_ok=True); out_setup.write_text(f"# TEMPORARY: {nt}\n" +
        tomlkit.dumps(doc)); load_setup(out_setup, required=RUN_SHEET_REQUIRED); return out_setup
def write_eval_clip(manifest_path: Path, tracks_path: Path, ref_csv: Path, setup_path: Path,
        sweep_range: tuple[int, int], ref_sweep_offset: int, out_dir: Path) -> dict[str, Path]:
    od, off, (s0, s1) = out_dir, int(ref_sweep_offset), (int(sweep_range[0]), int(sweep_range[1]))
    od.mkdir(parents=True, exist_ok=True); man = validate_format("manifest", manifest_path)
    sws = load_setup(setup_path, required=RUN_SHEET_REQUIRED)[0]["sweep"]
    fps, ph = int(sws["frames_per_sweep"]), int(sws["phase_offset_frames"])
    f0, nf, src, tim = ph + s0 * fps, (s1 - s0 + 1) * fps, dict(man["source"]), dict(man["timing"])
    oa = resolve_local_path(src["path"], manifest_path).resolve()
    if src["kind"] == "zip_tiff":
        src["path"] = os.path.relpath(oa, od.resolve()); src.pop("clip_of", None)
        src["member_start_index"] = int(src["member_start_index"]) + f0
    else:
        cz, pf = od / "frames.zip", src["sweep_pattern"].format
        with zipfile.ZipFile(oa, "r") as zi, zipfile.ZipFile(cz, "w") as zo:
            for j, s in enumerate(range(s0, s1 + 1)): zo.writestr(pf(sweep=j), zi.read(pf(sweep=s)))
        src.update(path="frames.zip", files=[dict(path="frames.zip", sha256=file_sha256(cz),
                                                  bytes=cz.stat().st_size)])
    if fn := tim.get("frame_times_npy"):
        ft = np.load(resolve_local_path(fn, manifest_path))[f0:f0 + nf].astype(float)
        np.save(od / "frame_times.npy", ft); tim.update(frame_times_npy="frame_times.npy", t0_s=float(ft[0]))
    else: tim["t0_s"] = float(tim["t0_s"]) + f0 * float(tim["dt_s"])
    cm, mp = {**man, "n_frames": nf, "source": src, "timing": tim}, od / "manifest.json"
    mp.write_text(json.dumps(cm, indent=2) + "\n"); validate_format("manifest", mp)
    swd = (doc := tomlkit.parse(setup_path.read_text()))["sweep"]; swd["phase_offset_frames"]["value"] = 0
    if swd["sweep_pattern"]["value"] == "triangle" and (s0 % 2 == 1):
        swd["sweep_direction"]["value"] = {"up_first": "down_first", "down_first": "up_first"}.get(
            swd["sweep_direction"]["value"], swd["sweep_direction"]["value"])
    sp, tr, rc = od / "clip_setup.toml", od / "tracks.npz", od / "reference_tracks.csv"
    sp.write_text(tomlkit.dumps(doc))
    with np.load(tracks_path, allow_pickle=False) as td:
        tm, m = json.loads(str(td["meta_json"].item())), (td["frame"] >= s0) & (td["frame"] <= s1)
        arrs = {k: (td[k][m] - s0 if k == "frame" else td[k][m]) for k in td.files if k != "meta_json"}
    tm.update(manifest_sha256=manifest_identity(cm, mp), setup_path=str(sp),
              manifest_path=rebase_manifest_path(mp, Path.cwd(), tr))
    np.savez_compressed(tr, meta_json=np.array(json.dumps(tm, allow_nan=False)), **arrs)
    validate_format("tracks", tr)
    with ref_csv.open(encoding="utf-8") as fi, rc.open("w", encoding="utf-8", newline="") as fo:
        rd = csv.DictReader(fi); w = csv.DictWriter(fo, fieldnames=rd.fieldnames or []); w.writeheader()
        [w.writerow({**r, "frame": rs - s0}) for r in rd if s0 <= (rs := int(r["frame"]) - off) <= s1]
    validate_format("reference_tracks", rc); return dict(manifest=mp, setup=sp, tracks=tr, ref_csv=rc)
def velocity_spread_same_window(tracks_path: Path, ref_csv: Path, setup: dict[str, Any], *,
                                window_s: float = 0.08) -> dict[str, Any]:
    dt = 1.0 / float(setup["sweep"]["sweep_rate_hz"]); w = max(3, int(round(window_s / dt)) | 1)
    dm = 2 if bool(setup["benchmark"].get("planar_only")) or not setup["sweep"].get("slice_spacing_mm") else 3
    def _sp(sw: np.ndarray, pid: np.ndarray, xyz: np.ndarray) -> float | None:
        vs = [_sig.savgol_filter(sg, w, 2, deriv=1, delta=dt, axis=0) for p in np.unique(pid[pid >= 0])
              for m in (pid == p,) for oi in (np.argsort(sw[m]),)
              for sg in np.split(xyz[m][oi, :dm], np.flatnonzero(np.diff(sw[m][oi]) != 1) + 1)
              if sg.shape[0] >= w and np.all(np.isfinite(sg))]
        return None if not vs else float(np.sqrt(np.mean(((v := np.vstack(vs)) - v.mean(0)) ** 2) * dm))
    with np.load(tracks_path, allow_pickle=False) as d:
        xm, ym, zm = pixels_to_meters(d["x_px"], d["y_px"], d["z_sl"], json.loads(str(d["meta_json"].item())))
        tsp = _sp(d["frame"].astype(np.int64), d["track_id"].astype(np.int64), np.column_stack((xm, ym, zm)))
    a0, a1, a2 = zip(*rws) if (rws := _ref_rows(ref_csv, str(setup["data"].get("reference_tracks_units")
        or "mm"))) else ((), (), ())
    lsp = _sp(np.asarray(a0, np.int64), np.asarray(a1, np.int64), np.asarray(a2, float).reshape(-1, 3))
    return dict(dims=dm, window_sweeps=w, dt_s=dt, tool_speed_spread_m_s=tsp, lab_speed_spread_m_s=lsp)

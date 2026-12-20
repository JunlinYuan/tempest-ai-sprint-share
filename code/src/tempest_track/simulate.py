"""SI molecular-dynamics wrapper around Michael's mdtrack.py with saved interval forces."""
from __future__ import annotations

import argparse, importlib, inspect, json, math, tomllib
from pathlib import Path
from typing import Any
import numpy as np, tomli_w

from tempest_track._vendor import mdtrack as md
from tempest_track.contracts import (
    SIMULATE_REQUIRED, load_setup, map_raw_frame, pixels_to_meters, resolve_size_classes, validate_format,
)

KB_SI = 1.380649e-23
FORCE_PARAM_SPECS: dict[str, tuple[str, str, str]] = {
    "rc_m": ("common", "m", "Pair cutoff radius"),
    "k_xy_n_m": ("common", "N/m", "Horizontal trap stiffness (opt for --match)"),
    "k_z_n_m": ("common", "N/m", "Vertical trap stiffness (opt for 3D --match)"),
    "A_yuk_j_m": ("yukawa", "J*m", "Yukawa strength q^2/(4*pi*eps_0)"),
    "lambda_d_m": ("yukawa", "m", "Yukawa screening length"),
    "eps_j": ("lj", "J", "Lennard-Jones well depth"),
    "sigma_m": ("lj", "m", "Lennard-Jones length scale"),
    "potential": ("optional", "-", "Pair potential: 'yukawa' (default) or 'lj'"),
    "trap_center_m": ("optional", "m", "[xc, yc, zc] trap centre (default: camera/lit mid)"),
    "thermal_enabled": ("optional", "-", "Enable Langevin thermal force (default: true)"),
    "n_substeps": ("optional", "-", "Override BAOAB substeps per output frame"),
    "burn_in_s": ("optional", "s", "Override equilibration duration before t=0"),
    "gravity_m_s2": ("optional", "m/s^2", "Gravitational acceleration g_z >= 0 (default: 9.80665)"),
    "height_sd_m": ("optional", "m", "One per size class: SD of each particle's own equilibrium height about its class "
                    "layer (default none: one height per class; drawn once per run, own random stream)"),
    "dust_temperature_z_k": ("optional", "K", "Dust temperature of the vertical (z) motion only (default none: "
                             "simulation.dust_temperature_k on all three axes); fitted by simulate --match to each "
                             "class's depth motion within a particle when particles.class_depth_sd_mm is set"),
    "lambda_d_class_m": ("optional", "m", "One per size class: that class's Yukawa screening length; the pair of "
                         "classes a and b uses sqrt(lambda_a lambda_b) (Yu et al., PNAS 2025, Materials and Methods) in "
                         "place of lambda_d_m, its force minus the derivative of its own potential (default none: "
                         "lambda_d_m for every pair); yukawa only"),
    "k_xy_class_factor": ("optional", "-", "One per size class: multiplies that class's horizontal trap stiffness "
                          "(charge factor x k_xy_n_m) (default none: 1 for every class); simulate --match fits it, "
                          "first class fixed at 1, to each class's rms radius over the first class's when "
                          "particles.class_rms_radius_mm is set"),
    "dust_temperature_z_class_factor": ("optional", "-", "One per size class: multiplies the vertical dust "
                                        "temperature (dust_temperature_z_k, else dust_temperature_k) for that class "
                                        "(default none: 1 for every class)"),
    "height_wander_sd_m": ("optional", "m", "One per size class: SD of a slow, smooth wander of each particle's "
                           "vertical equilibrium (an Ornstein-Uhlenbeck process of time height_wander_time_s followed "
                           "with a lag of the same time: autocorrelation (1 + t/tau) exp(-t/tau), little power at the "
                           "vertical oscillation; own random stream, stationary from the start), applied as the force "
                           "charge factor x k_z_n_m x wander and recorded as the term 'wander' (random forcing, like "
                           "'thermal': not in the recorded acceleration a) (default none: no wander); needs "
                           "height_wander_time_s"),
    "height_wander_time_s": ("optional", "s", "One per size class: time tau of that wander (> 0; unused where the SD "
                             "is 0)"),
    "wake_charge_fraction": ("optional", "-", "Ion wake (Yu et al., PNAS 2025, SI Eq. S21): the positive charge "
                             "under each particle as a fraction q~ of the particle's charge magnitude (SI Fig. S2: "
                             "0.5); the force on i from j and j's wake is no longer minus the force on j from i "
                             "(default none: no wake); needs wake_distance_m and wake_cutoff; yukawa only"),
    "wake_distance_m": ("optional", "m", "Ion wake: distance h of the wake below its particle (> 0; the lab's model: "
                        "0.3 x the Debye length, Shu, Li, Yu, Burton, arXiv:2602.16074, p. 9)"),
    "wake_cutoff": ("optional", "-", "Ion wake: dimensionless cutoff b (> 0) of SI Eq. S21 that keeps the wake "
                    "attraction finite near the wake (SI Fig. S2: 0.2)"),
    "charge_height_length_m": ("optional", "m", "Charge against height (SI Eq. S17): the pair force uses each "
                               "particle's charge times (l - z)/(l - charge_height_ref_m) at its current height z, "
                               "with l this length (SI Fig. S2: 1 mm; the trap keeps the class charge) (default none: "
                               "charges do not change with height); needs charge_height_ref_m"),
    "charge_height_ref_m": ("optional", "m", "Charge against height: the height z at which the class charges "
                            "(A_yuk_j_m and charge_factor) apply (Fig. 4 of the paper: z = 0.03 mm)"),
    "charge_floor_c": ("optional", "C", "Charge against height: smallest charge magnitude (SI Eq. S17: 8e-16 C) "
                       "(default none: no floor other than zero)"),
    "omega_z_rad_s": (
        "optional",
        "rad/s",
        "Effective gas-frame angular velocity about trap z-axis (default: 0.0); surrogate for vortical ion-drag "
        "circulation driven by the electrode magnet (Yu et al., PNAS 2025, doi:10.1073/pnas.2505725122, p. 5 & M&M "
        "p. 7 of 8; paper gives no rate; +7.11 rad/s is clip-average dust rotation measured on public 15p tracks). "
        "Implements azimuthal drive m*gamma*omega_z*r_xy (exact steady-state equivalence holds only for that force "
        "law); forces.py subtracts still-gas drag, so omitted swirl is partially absorbed by the force fit (not "
        "residual-only)",
    ),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    groups = (("common", "Common"), ("yukawa", "Yukawa"), ("lj", "LJ"), ("optional", "Optional"))
    lines = ["Supported [simulation] force_params keys (strict; unknown keys refused):"] + [
        f"  {hdr}: " + "; ".join(f"{k} [{u}]: {d}" for k, (g, u, d) in FORCE_PARAM_SPECS.items() if g == grp)
        for grp, hdr in groups
    ]
    parser.formatter_class = lambda prog: argparse.RawDescriptionHelpFormatter(prog, width=80)
    parser.epilog = "\n".join(lines)
    parser.add_argument("--sweeps", type=int, default=50, help="Number of full sweeps to record.")
    parser.add_argument("--burn-in-s", type=float, help="Override equilibration duration in seconds.")
    parser.add_argument("--matched-setup-out",
                        help="Write hidden setup TOML with fitted [simulation] (required for --match).")
    parser.add_argument("--match-seeds", type=int, default=1,
                        help="--match on the mean of this many seeds (default 1: one run).")


def scalar_pair_force(pair_fn: Any, r: float) -> float:
    return float(r * pair_fn(np.array([r * r], dtype=float))[1][0])


def _parse_force_params(fp: dict[str, Any], m: float, *, require_trap: bool) -> tuple[Any, float]:
    if bad := sorted(set(fp) - set(FORCE_PARAM_SPECS)):
        raise ValueError(f"Unknown simulation.force_params keys {bad}")
    pot = str(fp.get("potential", "yukawa"))
    if pot not in md.POTENTIALS:
        raise ValueError(f"Unsupported potential {pot!r}; choose from {sorted(md.POTENTIALS)}")
    req = ["rc_m"] + (["A_yuk_j_m", "lambda_d_m"] if pot == "yukawa" else ["eps_j", "sigma_m"])
    req += ["k_xy_n_m", "k_z_n_m"] if require_trap else []
    if missing := [k for k in req if fp.get(k) in (None, "")]:
        raise ValueError(f"Missing simulation.force_params keys for {pot!r}: {missing}")
    rc = float(fp["rc_m"])
    kw = ({"A_yuk": float(fp["A_yuk_j_m"]), "lambda_D": float(fp["lambda_d_m"])} if pot == "yukawa"
          else {"eps": float(fp["eps_j"]), "sigma": float(fp["sigma_m"])})
    return md.POTENTIALS[pot](md.Params(potential=pot, m=m, rc=rc, **kw)), rc


def _trap_center(vals: dict[str, Any], fp: dict[str, Any]) -> np.ndarray:
    if fp.get("trap_center_m") is not None:
        return np.asarray(fp["trap_center_m"], dtype=float)
    cam, sw = vals["camera"], vals["sweep"]
    px = cam["pixel_scale_mm"]
    px_m = [float(v) * 1e-3 for v in px] if isinstance(px, list) else float(px) * 1e-3
    dz_mm, ph = sw.get("slice_spacing_mm"), int(sw.get("phase_offset_frames") or 0)
    n_f, lit = ph + int(sw["frames_per_sweep"]), {int(i) for i in (sw.get("lit_slice_indices") or ())}
    act = [i for f in range(ph, n_f)
           if (i := map_raw_frame(f, n_f, sw))["active"] and not math.isnan(float(i["z_sl"]))]
    zs = [float(i["z_sl"]) for i in act if i["slice_idx"] in lit] or [float(i["z_sl"]) for i in act]
    meta = {"origin_m": cam["origin_m"], "axis_signs": cam["axis_signs"], "pixel_scale_m": px_m,
            "slice_spacing_m": float(dz_mm) * 1e-3 if dz_mm is not None else None,
            "planar_only": dz_mm is None}
    xm, ym, zm = pixels_to_meters(np.array([0.5 * (cam["width_px"] - 1)]),
                                  np.array([0.5 * (cam["height_px"] - 1)]),
                                  np.array([0.5 * (min(zs) + max(zs)) if zs else 0.0]), meta)
    return np.array([float(xm[0]), float(ym[0]), 0.0 if math.isnan(float(zm[0])) else float(zm[0])])


def slowest_relaxation_rate(gamma: float, m: float, k_xy: float, k_z: float) -> float:
    if gamma <= 0.0:
        return 0.0
    omegas = [math.sqrt(k / m) for k in (k_xy, k_z) if k > 0.0]
    if not omegas:
        return gamma
    w_min, hg = min(omegas), 0.5 * gamma
    return hg if hg <= w_min else (w_min * w_min) / (hg + math.sqrt(hg * hg - w_min * w_min))


def _class_pair_laws(fp: dict[str, Any], m: float, n_cls: int) -> list[list[Any]] | None:
    """force_params.lambda_d_class_m (one screening length per size class): the Yukawa pair law of classes a and b,
    laws[a][b], with screening length sqrt(lambda_a lambda_b) and its own shift at rc, so that each pair's force is
    minus the derivative of its own potential. None when absent or empty (every pair uses lambda_d_m)."""
    raw = fp.get("lambda_d_class_m")
    if raw is None or (isinstance(raw, str) and raw == "") or (isinstance(raw, (list, tuple)) and len(raw) == 0):
        return None
    if str(fp.get("potential", "yukawa")) != "yukawa":
        raise ValueError("simulation.force_params.lambda_d_class_m needs potential 'yukawa'")
    if not isinstance(raw, (list, tuple)) or len(raw) != n_cls or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or v <= 0
            for v in raw):
        raise ValueError(f"simulation.force_params.lambda_d_class_m needs one finite number > 0 per size class "
                         f"({n_cls})")
    lam, rc, a_yuk = [float(v) for v in raw], float(fp["rc_m"]), float(fp["A_yuk_j_m"])
    return [[md.make_yukawa(md.Params(potential="yukawa", m=m, rc=rc, A_yuk=a_yuk, lambda_D=math.sqrt(la * lb)))
             for lb in lam] for la in lam]


def _pair_forces_multi(x: np.ndarray, pair_fn: Any, rc2: float, q: np.ndarray,
                       laws: list[list[Any]] | None = None, cls: np.ndarray | None = None) -> np.ndarray:
    """Pair forces scaled by the charge factors q; with laws (_class_pair_laws) and each particle's size class cls,
    every pair uses the law of its two classes in place of pair_fn."""
    i, j = md._pair_indices(x.shape[0])
    d = x[i] - x[j]
    r2 = np.einsum("ij,ij->i", d, d)
    k = r2 < rc2
    if laws is None:
        i, j, fij = i[k], j[k], d[k] * (q[i[k]] * q[j[k]] * pair_fn(r2[k])[1])[:, None]
    else:
        if cls is None:
            raise ValueError("per-class pair laws need each particle's size class")
        i, j, d, r2 = i[k], j[k], d[k], r2[k]
        ci, cj, f_r = cls[i], cls[j], np.zeros(r2.size)
        for a, row in enumerate(laws):
            for b, law in enumerate(row):
                if (s := (ci == a) & (cj == b)).any():
                    f_r[s] = law(r2[s])[1]
        fij = d * (q[i] * q[j] * f_r)[:, None]
    f = np.zeros_like(x)
    np.add.at(f, i, fij); np.add.at(f, j, -fij)
    return f


_WAKE_KEYS = ("wake_charge_fraction", "wake_distance_m", "wake_cutoff")
_HEIGHT_KEYS = ("charge_height_length_m", "charge_height_ref_m")
EPS0 = 8.8541878128e-12


def _is_set(v: Any) -> bool:
    return not (v is None or (isinstance(v, str) and v == ""))


def wake_height_params(fp: dict[str, Any], c_q: np.ndarray) -> dict[str, Any] | None:
    """The ion wake (SI Eq. S21) and charge against height (SI Eq. S17) fields, checked: q~ (qt), h, b, the charge
    length l (lq, None: no height dependence), the reference height zref, the floor as a fraction of each class's
    charge, the Yukawa strength A and the screening length of each pair of classes (sqrt rule under
    lambda_d_class_m). None when neither is set or q~ = 0 without height fields: today's force."""
    w_on, h_on = [k for k in _WAKE_KEYS if _is_set(fp.get(k))], [k for k in _HEIGHT_KEYS if _is_set(fp.get(k))]
    if not w_on and not h_on:
        if _is_set(fp.get("charge_floor_c")):
            raise ValueError("simulation.force_params.charge_floor_c needs charge_height_length_m and "
                             "charge_height_ref_m")
        return None
    if str(fp.get("potential", "yukawa")) != "yukawa":
        raise ValueError("simulation.force_params wake and charge-height fields need potential 'yukawa'")

    def num(k: str, lo: float | None, strict: bool) -> float:
        v = fp[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or (
                lo is not None and (v <= lo if strict else v < lo)):
            raise ValueError(f"simulation.force_params.{k} must be a finite number"
                             + ("" if lo is None else f" {'>' if strict else '>='} {lo}"))
        return float(v)

    n_cls, a_yuk = len(c_q), float(fp["A_yuk_j_m"])
    wh: dict[str, Any] = {"qt": 0.0, "h": 0.0, "b": 0.0, "lq": None, "zref": 0.0, "floor": np.zeros(n_cls),
                          "A": a_yuk}
    if w_on:
        if len(w_on) != len(_WAKE_KEYS):
            raise ValueError("simulation.force_params: the wake needs wake_charge_fraction, wake_distance_m and "
                             "wake_cutoff together")
        wh.update(qt=num("wake_charge_fraction", 0.0, False), h=num("wake_distance_m", 0.0, True),
                  b=num("wake_cutoff", 0.0, True))
    if h_on:
        if len(h_on) != len(_HEIGHT_KEYS):
            raise ValueError("simulation.force_params: charge against height needs charge_height_length_m and "
                             "charge_height_ref_m together")
        lq, zr = num("charge_height_length_m", 0.0, True), num("charge_height_ref_m", None, False)
        if lq <= zr:
            raise ValueError("simulation.force_params.charge_height_length_m must exceed charge_height_ref_m")
        wh.update(lq=lq, zref=zr)
        if _is_set(fp.get("charge_floor_c")):
            wh["floor"] = num("charge_floor_c", 0.0, True) / (np.asarray(c_q, float) * math.sqrt(
                4.0 * math.pi * EPS0 * a_yuk))
    elif _is_set(fp.get("charge_floor_c")):
        raise ValueError("simulation.force_params.charge_floor_c needs charge_height_length_m and "
                         "charge_height_ref_m")
    if wh["qt"] == 0.0 and wh["lq"] is None:
        return None
    raw = fp.get("lambda_d_class_m")
    lam = ([float(v) for v in raw] if isinstance(raw, (list, tuple)) and len(raw) == n_cls
           else [float(fp["lambda_d_m"])] * n_cls)
    wh["lam"] = np.sqrt(np.outer(lam, lam))
    return wh


def charge_height_factor(z: np.ndarray, wh: dict[str, Any], cls: np.ndarray) -> np.ndarray | float:
    """Each particle's charge at height z over its class charge: (l - z)/(l - zref), not below the floor."""
    if wh["lq"] is None:
        return 1.0
    return np.maximum((wh["lq"] - z) / (wh["lq"] - wh["zref"]), wh["floor"][cls])


def pair_forces_wake(x: np.ndarray, pair_fn: Any, rc2: float, q: np.ndarray, cls: np.ndarray,
                     wh: dict[str, Any], laws: list[list[Any]] | None = None) -> np.ndarray:
    """Pair forces of SI Eq. S21 with the charges of SI Eq. S17: the force on i is its charge times the field of j
    and of j's wake (a charge q~ |q_j| at h below j, attraction cut off by b), F_i = A q_i q_j [Yukawa(r) d -
    q~ e^(-r_w/lam) (1/r_w + 1/lam)/r_w^2 / (1 + b lam e^(-r_w/lam)/r_w)^2 d_w,i] with d_w,i = x_i - (x_j - h z^);
    F_j likewise from i's wake, so F_i != -F_j. The Yukawa part is the pair law (pair_fn or the class laws)."""
    i, j = md._pair_indices(x.shape[0])
    d = x[i] - x[j]
    r2 = np.einsum("ij,ij->i", d, d)
    k = r2 < rc2
    i, j, d, r2 = i[k], j[k], d[k], r2[k]
    if laws is None:
        f_r = pair_fn(r2)[1]
    else:
        ci, cj, f_r = cls[i], cls[j], np.zeros(r2.size)
        for a, row in enumerate(laws):
            for b, law in enumerate(row):
                if (s := (ci == a) & (cj == b)).any():
                    f_r[s] = law(r2[s])[1]
    qz = q * charge_height_factor(x[:, 2], wh, cls)
    qq = qz[i] * qz[j]
    fi = d * (qq * f_r)[:, None]
    fj = -fi
    if wh["qt"] > 0.0:
        lam, hz = wh["lam"][cls[i], cls[j]], np.array([0.0, 0.0, wh["h"]])
        for a, b, f_a in ((i, j, fi), (j, i, fj)):
            dw = x[a] - x[b] + hz
            rw = np.sqrt(np.einsum("ij,ij->i", dw, dw))
            e = np.exp(-rw / lam)
            f_a -= dw * (qq * _wake_f_over_r(rw, lam, wh))[:, None]
    f = np.zeros_like(x)
    np.add.at(f, i, fi); np.add.at(f, j, fj)
    return f


def _wake_f_over_r(rw: np.ndarray, lam: Any, wh: dict[str, Any]) -> np.ndarray:
    """Magnitude over distance of the wake attraction at unit charges: -(dU_w/dr_w)/r_w with U_w = -A q~ e^(-r_w/lam)
    / r_w / (1 + b u_w), u_w = lam e^(-r_w/lam)/r_w."""
    e = np.exp(-rw / lam)
    return wh["A"] * wh["qt"] * e * (1.0 / rw + 1.0 / lam) / (rw * rw) / (1.0 + wh["b"] * lam * e / rw) ** 2


def _wake_laws(wh: dict[str, Any]) -> list[Any]:
    """The wake attraction of each distinct pair screening length, as pair laws (energy unused) for the step rule."""
    return [lambda r2, lam=float(lam): (None, _wake_f_over_r(np.sqrt(r2), lam, wh)) for lam in np.unique(wh["lam"])]


def _choose_n_substeps(dt_out: float, c_m: np.ndarray, c_g: np.ndarray, c_q: np.ndarray, k_xy: float,
                       k_z: float, pair_fn: Any, rc: float, r_ref: float, override: Any = None,
                       omega_z: float = 0.0) -> int:
    if override is not None:
        return max(1, int(override))
    w_trap, w_pair = float(np.max(np.sqrt(c_q * max(k_xy, k_z, 0.0) / c_m))), 0.0
    if 0.0 < r_ref < rc and (h := min(1e-4 * r_ref, 0.25 * (rc - r_ref))) > 0.0:
        df = scalar_pair_force(pair_fn, r_ref + h) - scalar_pair_force(pair_fn, r_ref - h)
        w_pair = math.sqrt(float(np.max(c_q)) * float(np.max(c_q / c_m)) * abs(df) / (2.0 * h))
    w_rot = abs(omega_z) if omega_z != 0.0 else 0.0
    rates = [r for r in (50.0 * max(w_trap, w_pair, w_rot), 20.0 * float(np.max(c_g))) if r > 0.0]
    return max(1, math.ceil(dt_out * max(rates))) if rates else 1


def _init_state(n: int, m_vec: np.ndarray, t_dust: float, k_z: float, center: np.ndarray, z_eq: np.ndarray,
                a0: float, depth_m: float | None, thermal: bool, single: bool,
                rng: np.random.Generator) -> tuple[np.ndarray, Any]:
    sig_z = depth_m if (depth_m and depth_m > 0) else (
        math.sqrt(KB_SI * t_dust / k_z) if (k_z > 0 and t_dust > 0) else 0.1 * a0)
    r_xy = (math.sqrt(n / math.pi) * a0 if sig_z <= 0.5 * a0
            else math.sqrt(max(1e-12, 3.0 * n * a0**3 / (4.0 * math.pi * sig_z))))
    x, placed, rmin, tries = np.empty((n, 3)), 0, 0.5 * a0, 0
    while placed < n:
        tries += 1
        rmin = rmin * 0.85 if tries % 20000 == 0 else rmin
        ang, rad = rng.uniform(0.0, 2.0 * math.pi), r_xy * math.sqrt(rng.uniform(0.0, 1.0))
        c_i = center if single else np.array([center[0], center[1], float(z_eq[placed])])
        cand = c_i + np.array([rad * math.cos(ang), rad * math.sin(ang), rng.normal(0.0, sig_z)])
        if placed == 0 or np.min(np.sum((x[:placed] - cand) ** 2, axis=1)) >= rmin * rmin:
            x[placed], placed = cand, placed + 1
    v_sd: Any = (math.sqrt(KB_SI * t_dust / float(m_vec[0])) if single
                 else np.sqrt(KB_SI * t_dust / m_vec)[:, None]) if (thermal and t_dust > 0) else 0.0
    v = rng.normal(0.0, v_sd, (n, 3)) if (thermal and t_dust > 0) else np.zeros((n, 3))
    return x, (v - v.mean(axis=0, keepdims=True) if n > 1 else v)


def _ou_coeffs(gamma: float, dt: float, m: float, t_dust: float, thermal: bool) -> tuple[float, ...]:
    if gamma <= 0.0:
        return 1.0, 0.0, 0.0, 0.0
    tau, c1 = gamma * dt, math.exp(-gamma * dt)
    if not thermal or t_dust <= 0.0:
        return c1, 0.0, 0.0, 0.0
    e1, e2, sig = -math.expm1(-tau), -math.expm1(-2.0 * tau), math.sqrt(2.0 * gamma * KB_SI * t_dust / m)
    var_x, cov_xw = e2 / (2.0 * gamma), e1 / gamma
    sd_x = math.sqrt(var_x)
    v_cond = (dt * (tau * tau / 12.0) * (1.0 - tau * tau / 10.0) if tau < 1e-3
              else max(0.0, dt - cov_xw**2 / var_x))
    return c1, sig * sd_x, m * sig * (cov_xw / sd_x), m * sig * math.sqrt(v_cond)


def _t_z_value(fp: dict[str, Any]) -> float | None:
    """force_params.dust_temperature_z_k: None when absent or empty, else a finite number > 0 (else ValueError)."""
    raw = fp.get("dust_temperature_z_k")
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or raw <= 0:
        raise ValueError("simulation.force_params.dust_temperature_z_k must be a finite number > 0")
    return float(raw)


def _per_class(fp: dict[str, Any], key: str, n_cls: int, *, zero_ok: bool = False) -> np.ndarray | None:
    """force_params.<key>: None when absent or empty, else one finite number per size class (> 0, or >= 0 with
    zero_ok); anything else raises ValueError naming the key."""
    raw = fp.get(key)
    if raw in (None, "", []):
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != n_cls or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
            or (v < 0 if zero_ok else v <= 0) for v in raw):
        raise ValueError(f"simulation.force_params.{key} needs one finite number {'>= 0' if zero_ok else '> 0'} "
                         "per size class")
    return np.asarray(raw, dtype=float)


def _k_xy_factor(fp: dict[str, Any], n_cls: int) -> np.ndarray | None:
    """force_params.k_xy_class_factor: None when absent or empty, else one finite number > 0 per size class."""
    return _per_class(fp, "k_xy_class_factor", n_cls)


def _wander(fp: dict[str, Any], n_cls: int) -> tuple[np.ndarray, np.ndarray] | None:
    """force_params.height_wander_sd_m (>= 0) and height_wander_time_s (> 0), one per size class: None when the SD is
    absent, empty or all zero; a time without an SD, or an SD > 0 without a time, raises ValueError."""
    sd = _per_class(fp, "height_wander_sd_m", n_cls, zero_ok=True)
    tau = _per_class(fp, "height_wander_time_s", n_cls)
    if sd is None and tau is not None:
        raise ValueError("simulation.force_params.height_wander_time_s needs height_wander_sd_m")
    if sd is None or not bool(np.any(sd > 0.0)):
        return None
    if tau is None:
        raise ValueError("simulation.force_params.height_wander_sd_m needs height_wander_time_s")
    return sd, tau


def _wander_step(dt: float, tau: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, ...]:
    """Exact one-step update of the smooth wander pair (u, w): u an Ornstein-Uhlenbeck process of time tau, w following
    u with a lag of time tau (stationary var u = 2 h^2, var w = cov(u, w) = h^2). Returns (e, x, l11, l21, l22) with
    u' = e u + l11 xi1 and w' = e (w + x u) + l21 xi1 + l22 xi2 for independent standard normals xi1, xi2; the noise
    integrals use their series below x = dt/tau = 0.1 (no cancellation at small steps)."""
    x = dt / np.asarray(tau, float)
    k = np.arange(2, 26, dtype=float)[:, None]
    lgf = np.cumsum(np.log(np.arange(1, 26, dtype=float)))[1:, None]   # log k! for k = 2..25
    term = lambda c: np.sum(c * np.exp(k * np.log(2.0 * np.clip(x, 1e-300, 0.1)) - lgf), axis=0)
    sgn = (-1.0) ** k
    s1 = np.where(x < 0.1, term(sgn * (k - 1.0)), 1.0 - np.exp(-2.0 * x) * (1.0 + 2.0 * x))
    s2 = np.where(x < 0.1, term(-sgn * (1.0 - k + k * (k - 1.0) / 2.0) * (k >= 3)),
                  1.0 - np.exp(-2.0 * x) * (1.0 + 2.0 * x + 2.0 * x * x))
    q0, q1, q2 = -np.expm1(-2.0 * x) / 2.0, s1 / 4.0, s2 / 4.0
    h2 = 2.0 * np.asarray(h, float)
    return (np.exp(-x), x, h2 * np.sqrt(q0), h2 * q1 / np.sqrt(q0), h2 * np.sqrt(np.maximum(q2 - q1 * q1 / q0, 0.0)))


def _own_heights(raw: Any, s_cls: np.ndarray, n_cls: int, seed: int) -> np.ndarray | None:
    """Each particle's own equilibrium height offset (m) from force_params.height_sd_m (one SD per size class), drawn
    once per run from its own stream ([seed, 17]) and centred within each class; None when absent or all zero."""
    if raw in (None, "", []):
        return None
    h = np.asarray(raw, dtype=float)
    if h.shape != (n_cls,) or not bool(np.all(np.isfinite(h))) or bool(np.any(h < 0.0)):
        raise ValueError("simulation.force_params.height_sd_m needs one finite value >= 0 per size class")
    if not bool(np.any(h > 0.0)):
        return None
    dz = np.random.default_rng([int(seed), 17]).standard_normal(s_cls.size) * h[s_cls]
    for c in range(n_cls):
        sel = s_cls == c
        dz[sel] -= dz[sel].mean() if sel.any() else 0.0
    return dz


def run_simulation(
    vals: dict[str, Any], *, sweeps: int = 50, seed: int = 101, burn_in_s: float | None = None,
    x0: np.ndarray | None = None, v0: np.ndarray | None = None, include_thermal: bool | None = None,
    max_substeps: int = 5_000_000,
) -> dict[str, Any]:
    sim, sw, pt, bm = vals.get("simulation") or {}, vals["sweep"], vals["particles"], vals["benchmark"]
    sc = resolve_size_classes(vals, require_drag=True)
    c_m, c_g, c_q = sc["class_mass_kg"], sc["class_drag_coeff_s_inv"], sc["class_charge_factor"]
    s_cls, m_vec, g_vec, q_vec = sc["size_class"], sc["mass_kg"], sc["drag_coeff_s_inv"], sc["charge_factor"]
    n, m0, single = int(pt["count"]), float(c_m[0]), len(c_m) == 1
    if len(s_cls) != n or bool(np.any(c_g < 0.0)) or sweeps < 1:
        raise ValueError("Require sum(size_classes.count)==particles.count, drag >= 0, and sweeps >= 1")
    fp = dict(sim.get("force_params") or {})
    pair_fn, rc = _parse_force_params(fp, m0, require_trap="trap" in vals["forces"]["terms"])
    laws = _class_pair_laws(fp, m0, len(c_m))   # per-class screening lengths (None: lambda_d_m for every pair)
    if laws is not None and single:
        pair_fn, laws = laws[0][0], None
    wh = wake_height_params(fp, c_q)   # ion wake and charge against height (None: today's reciprocal force)
    raw_g = fp.get("gravity_m_s2", 9.80665)
    if isinstance(raw_g, bool) or not math.isfinite(float(raw_g)) or float(raw_g) < 0.0:
        raise ValueError("simulation.force_params.gravity_m_s2 must be finite >= 0")
    g_z = float(raw_g)
    raw_w = fp.get("omega_z_rad_s", 0.0)
    if isinstance(raw_w, bool) or not math.isfinite(float(raw_w)):
        raise ValueError("simulation.force_params.omega_z_rad_s must be finite")
    omega_z = float(raw_w)
    t_dust = float(sim["dust_temperature_k"]) if sim.get("dust_temperature_k") not in (None, "") else 0.0
    thermal = bool(fp.get("thermal_enabled", True)) if include_thermal is None else bool(include_thermal)
    if thermal and t_dust <= 0.0:
        raise ValueError("simulation.dust_temperature_k (> 0) is required when thermal_enabled is true")
    t_zv = _t_z_value(fp)   # vertical dust temperature: z noise x sqrt(T_z / T)
    f_tz = _per_class(fp, "dust_temperature_z_class_factor", len(c_m))
    s_z: Any = (None if not (thermal and t_dust > 0.0) or (t_zv is None and f_tz is None)
                else math.sqrt(t_zv / t_dust) if f_tz is None
                else np.sqrt((t_zv if t_zv is not None else t_dust) * f_tz[s_cls] / t_dust))
    if single and s_z is not None and np.ndim(s_z):
        s_z = float(s_z[0])
    k_xy, k_z = float(fp.get("k_xy_n_m", 0.0)), float(fp.get("k_z_n_m", 0.0))
    if bm["planar_only"] and "trap" in vals["forces"]["terms"] and k_z <= 0.0:
        raise ValueError("Planar setups with a trap require simulation.force_params.k_z_n_m > 0")
    wnd = _wander(fp, len(c_m))   # slow wander of each particle's vertical equilibrium (None: none)
    if wnd is not None and k_z <= 0.0:
        raise ValueError("simulation.force_params.height_wander_sd_m needs k_z_n_m > 0")
    k_vec, center, rc2 = np.array([k_xy, k_xy, k_z], dtype=float), _trap_center(vals, fp), rc * rc
    dz_own = _own_heights(fp.get("height_sd_m"), s_cls, len(c_m), int(seed))
    f_xy = _k_xy_factor(fp, len(c_m))   # per-class horizontal trap stiffness factor (None: 1 for every class)
    cen = center if dz_own is None else center + np.column_stack([np.zeros(n), np.zeros(n), dz_own])
    dt_out, fps = 1.0 / float(vals["camera"]["frame_rate_hz"]), int(sw["frames_per_sweep"])
    n_int = (int(sweeps) + (1 if int(sw.get("phase_offset_frames") or 0) > 0 else 0)) * fps
    a0 = float(pt.get("typical_spacing_mm") or 1.0) * 1e-3
    r_cp = float(bm.get("close_pass_distance_mm") or (0.5 * a0 * 1e3)) * 1e-3
    n_sub = max(_choose_n_substeps(   # with per-class laws: the stiffest pair law sets the step
        dt_out, c_m, c_g, c_q, k_xy if f_xy is None else k_xy * float(f_xy.max()), k_z, law, rc,
        min(r_cp, 0.5 * a0), fp.get("n_substeps"), omega_z)
        for law in ([pair_fn] if laws is None else [lw for row in laws for lw in row]))
    grav_z = (q_vec * m0 - m_vec) * g_z if (not single and k_z > 0.0) else np.zeros(n)
    has_grav = bool(not single and k_z > 0.0 and np.any(grav_z != 0.0))
    z_eq = center[2] + (grav_z / (q_vec * k_z) if has_grav else np.zeros(n))
    z_eq = z_eq if dz_own is None else z_eq + dz_own
    if wh is not None:   # the same rule on the pair laws and the wake attraction, charges at the equilibrium heights
        c_qh = c_q * float(np.max(charge_height_factor(z_eq, wh, s_cls)))
        direct = [pair_fn] if laws is None else [lw for row in laws for lw in row]
        n_sub = max([n_sub] + [_choose_n_substeps(dt_out, c_m, c_g, c_qh, 0.0, 0.0, law, rc, min(r_cp, 0.5 * a0),
                                                  fp.get("n_substeps"), omega_z)
                               for law in direct + (_wake_laws(wh) if wh["qt"] > 0.0 else [])])
    dt_sub, hdt = dt_out / n_sub, 0.5 * (dt_out / n_sub)
    lam = (0.0 if bool(np.any(c_g <= 0.0)) else min(
        slowest_relaxation_rate(float(gc), float(mc), float(qc) * k_xy * (1.0 if f_xy is None else float(f_xy[c])),
                                float(qc) * k_z)
        for c, (gc, mc, qc) in enumerate(zip(c_g, c_m, c_q))))
    b_s = (float(burn_in_s) if burn_in_s is not None else 0.0 if (x0 is not None or lam <= 0.0)
           else float(fp["burn_in_s"]) if fp.get("burn_in_s") is not None else 3.0 / lam)
    if b_s < 0.0:
        raise ValueError("burn_in_s must be >= 0")
    burn_steps = max(0, int(round(b_s / dt_sub)))
    if burn_steps + n_int * n_sub > max_substeps:
        raise ValueError(f"Step budget exceeded ({burn_steps + n_int * n_sub} > {max_substeps})")
    rng = np.random.default_rng(int(seed))
    def _v_gas(pos: np.ndarray) -> np.ndarray:
        return np.column_stack([-omega_z * (pos[:, 1] - center[1]), omega_z * (pos[:, 0] - center[0]), np.zeros(n)])

    if x0 is not None:
        x, v = np.asarray(x0, float).copy(), np.zeros((n, 3)) if v0 is None else np.asarray(v0, float).copy()
        if x.shape != (n, 3) or v.shape != (n, 3):
            raise ValueError(f"x0/v0 shape must be {(n, 3)}")
    else:
        dm = None if (bm["planar_only"] or pt.get("depth_spread_mm") is None) else float(
            pt["depth_spread_mm"]) * 1e-3
        x, v = _init_state(n, m_vec, t_dust, k_z, center, z_eq, a0, dm, thermal, single and dz_own is None, rng)
        if s_z is not None:
            v[:, 2] *= s_z
        if omega_z != 0.0:
            v = v + _v_gas(x)
    k_mat, g_vec3 = q_vec[:, None] * k_vec, np.column_stack([np.zeros(n), np.zeros(n), grav_z])
    if f_xy is not None:
        k_mat = k_mat * np.column_stack([f_xy[s_cls], f_xy[s_cls], np.ones(n)])
        k_vec = k_vec * np.array([f_xy[0], f_xy[0], 1.0])   # the single-class path

    def _eval_forces(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f_pair = (None if wh is None   # with a wake the force on i from j is not minus that on j from i
                  else pair_forces_wake(pos, pair_fn, rc2, np.ones(n) if single else q_vec, s_cls, wh, laws))
        if single:
            return (md.pair_forces(pos, pair_fn, rc2)[0] if f_pair is None else f_pair), -k_vec * (pos - cen)
        return (_pair_forces_multi(pos, pair_fn, rc2, q_vec, laws, s_cls) if f_pair is None else f_pair,
                -k_mat * (pos - cen) + (g_vec3 if has_grav else 0.0))

    fp_arr, ft_arr = _eval_forces(x)
    ou_c = np.array([_ou_coeffs(float(gc), dt_sub, float(mc), t_dust, thermal) for gc, mc in zip(c_g, c_m)])
    c1, sd_v, j_c1, j_c2 = ((float(ou_c[0, i]) for i in range(4)) if single
                            else (ou_c[s_cls, i : i + 1] for i in range(4)))
    if s_z is not None:
        ax = (np.array([1.0, 1.0, s_z]) if np.ndim(s_z) == 0
              else np.column_stack([np.ones(n), np.ones(n), s_z]))
        sd_v, j_c1, j_c2 = sd_v * ax, j_c1 * ax, j_c2 * ax
    m_op, im_op, mg_op = ((m0, 1.0 / m0, m0 * float(c_g[0])) if single  # type: ignore[assignment]
                          else (m_vec[:, None], (1.0 / m_vec)[:, None], (m_vec * g_vec)[:, None]))
    any_drag, z0 = bool(np.any(c_g > 0.0)), np.zeros_like(x)
    do_th = any_drag and thermal and t_dust > 0.0
    fw_arr: np.ndarray | None = None
    if wnd is not None:   # smooth equilibrium wander w (exact pair update per substep, own stream [seed, 19]): k_z,i w
        h_p, tau_p = wnd[0][s_cls], wnd[1][s_cls]
        rng_w, kz_p, zn = np.random.default_rng([int(seed), 19]), k_z * (np.ones(n) if single else q_vec), np.zeros(n)
        w_e, w_x, w_l11, w_l21, w_l22 = _wander_step(dt_sub, tau_p, h_p)
        w = h_p * rng_w.standard_normal(n)
        u = w + h_p * rng_w.standard_normal(n)   # stationary start: var w = cov(u, w) = h^2, var u = 2 h^2
        fw_arr = np.column_stack([zn, zn, kz_p * w])

    def _step() -> tuple[np.ndarray, ...]:
        nonlocal x, v, fp_arr, ft_arr, fw_arr, w, u
        fp0, ft0, fw0 = fp_arr, ft_arr, fw_arr
        v1 = v + hdt * im_op * (fp0 + ft0 if fw0 is None else fp0 + ft0 + fw0)
        xh = x + hdt * v1
        if omega_z != 0.0 and any_drag:
            u_g = _v_gas(xh)
            if do_th:
                xi1, xi2 = rng.standard_normal(x.shape), rng.standard_normal(x.shape)
                v2, j_th = u_g + c1 * (v1 - u_g) + sd_v * xi1, j_c1 * xi1 + j_c2 * xi2
            else:
                v2, j_th = u_g + c1 * (v1 - u_g), z0
        elif do_th:
            xi1, xi2 = rng.standard_normal(x.shape), rng.standard_normal(x.shape)
            v2, j_th = c1 * v1 + sd_v * xi1, j_c1 * xi1 + j_c2 * xi2
        else:
            v2, j_th = (c1 * v1 if any_drag else v1), z0
        j_dr = m_op * (v2 - v1) - j_th if any_drag else z0
        x = xh + hdt * v2
        fp_arr, ft_arr = _eval_forces(x)
        if fw0 is None:
            v = v2 + hdt * im_op * (fp_arr + ft_arr)
            return hdt * (fp0 + fp_arr), hdt * (ft0 + ft_arr), j_dr, j_th
        xi1, xi2 = rng_w.standard_normal(n), rng_w.standard_normal(n)
        u, w = w_e * u + w_l11 * xi1, w_e * (w + w_x * u) + w_l21 * xi1 + w_l22 * xi2
        fw_arr = np.column_stack([zn, zn, kz_p * w])
        v = v2 + hdt * im_op * (fp_arr + ft_arr + fw_arr)
        return hdt * (fp0 + fp_arr), hdt * (ft0 + ft_arr), j_dr, j_th, hdt * (fw0 + fw_arr)

    for _ in range(burn_steps):
        _step()
    K, inv_dt = n_int + 1, 1.0 / dt_out
    terms = ("pair", "trap", "drag", "thermal") + (() if wnd is None else ("wander",))
    out: dict[str, Any] = {
        "t": np.arange(K, dtype=float) * dt_out, "ids": np.arange(n, dtype=np.int64),
        "size_class": s_cls, "mass_kg": m_vec,
        "x": np.empty((K, n, 3)), "v": np.empty((K, n, 3)), "a": np.empty((K, n, 3)),
        "avg_valid": np.zeros((K, n), dtype=bool),
        **{k: np.full((K, n, 3), np.nan) for k in ("a_avg", "f_total", *(f"f_{t}" for t in terms))},
    }
    v_dr0 = (v - _v_gas(x)) if omega_z != 0.0 else v
    out["x"][0], out["v"][0], out["a"][0] = x, v, im_op * (fp_arr + ft_arr - mg_op * v_dr0)
    for k in range(1, K):
        acc = [np.zeros_like(x) for _ in terms]
        for _ in range(n_sub):
            for i, d_j in enumerate(_step()):
                acc[i] += d_j
        v_dr = (v - _v_gas(x)) if omega_z != 0.0 else v
        out["x"][k], out["v"][k], out["a"][k] = x, v, im_op * (fp_arr + ft_arr - mg_op * v_dr)
        out["avg_valid"][k], out["a_avg"][k] = True, (out["v"][k] - out["v"][k - 1]) * inv_dt
        for nm, imp in zip(terms, acc):
            out[f"f_{nm}"][k] = imp * inv_dt
        out["f_total"][k] = sum(out[f"f_{nm}"][k] for nm in terms)
    units = {"t": "s", "mass_kg": "kg", "x": "m", "v": "m/s", "a": "m/s^2", "a_avg": "m/s^2", "f_total": "N",
             **{f"f_{t}": "N" for t in terms}}
    out["meta_json"] = np.array(json.dumps({
        "source": "simulation", "seed": int(seed), "dt_s": dt_out,
        "averaging": {"method": "interval_mean", "window_s": dt_out, "alignment": "backward"},
        "terms": list(terms), "units": units,
    }))
    return out


def _window_width(reference_window_s: float | None, dt: float) -> int:
    w = max(3, int(round(reference_window_s / dt))) if reference_window_s else 3
    return w + (1 - w % 2)


def measure_motion(
    t: np.ndarray, x: np.ndarray, *, planar_only: bool = False,
    reference_window_s: float | None = None, reference_window_kernel: str = "savgol_poly2",
    window_samples: int | None = None,
) -> dict[str, float | None]:
    if reference_window_kernel != "savgol_poly2":
        raise ValueError(
            f"Unsupported reference_window_kernel {reference_window_kernel!r}; only 'savgol_poly2' supported")
    k_len, n, _ = x.shape
    dt = float((t[-1] - t[0]) / (k_len - 1)) if k_len > 1 else 1.0
    w = int(window_samples) if window_samples is not None else _window_width(reference_window_s, dt)
    if w < 3 or w % 2 == 0:
        raise ValueError(f"window_samples must be odd >= 3 (got {w})")
    if k_len < w:
        raise ValueError(f"Need >= {w} sweep samples for reference_window_s={reference_window_s} "
                         f"(got {k_len})")
    try:
        fn = getattr(importlib.import_module("tempest_track.calibrate"), "measure_motion", None)
        if callable(fn) and {"t", "x", "planar_only"}.issubset(params := inspect.signature(fn).parameters):
            kw: dict[str, Any] = {"planar_only": planar_only, "reference_window_s": reference_window_s,
                                  "reference_window_kernel": reference_window_kernel}
            if "window_samples" in params:
                kw["window_samples"] = w
            return fn(t, x, **kw)
    except ModuleNotFoundError:
        pass
    pos, spacing_mm = (x[:, :, :2] if planar_only else x), None
    if n >= 2:
        dist = np.sqrt(np.sum((pos[:, :, None, :] - pos[:, None, :, :]) ** 2, axis=-1))
        dist[:, np.arange(n), np.arange(n)] = np.inf
        spacing_mm = float(np.mean(np.min(dist, axis=-1)) * 1e3)
    u = np.arange(-(w // 2), w // 2 + 1, dtype=float) * dt
    v_sm = sum((u[j] / float(np.sum(u * u))) * pos[j : k_len - w + 1 + j] for j in range(w))
    v_rel = v_sm - v_sm.mean(axis=1, keepdims=True)
    return {"typical_spacing_mm": spacing_mm,
            "typical_speed_m_s": float(np.sqrt(np.mean(np.sum(v_rel * v_rel, axis=-1)))),
            "depth_spread_mm": None if planar_only else float(np.std(x[:, :, 2]) * 1e3)}


def match_motion(
    vals: dict[str, Any], motion_vals: dict[str, Any], *, sweeps: int = 50, seed: int = 101,
    burn_in_s: float | None = None, max_iter: int = 10, match_seeds: int = 1,
) -> tuple[dict[str, Any], dict[str, Any], float, list[dict[str, Any]], bool]:
    """Fit k_xy, k_z, T_dust to the motion targets, on the mean of match_seeds runs (seeds seed+1000.. while
    fitting; seed.. for the final check; 1: one run, as before). When motion_vals has particles.class_depth_sd_mm,
    each particle's own height spread (force_params.height_sd_m) is fixed at the measured class_height_sd_mm and the
    vertical dust temperature (force_params.dust_temperature_z_k) is fitted so that the depth motion within a
    particle, sqrt(class_depth_sd^2 - class_height_sd^2), and so each class's layer thickness, match. When it has
    particles.class_rms_radius_mm, each further class's horizontal trap factor (force_params.k_xy_class_factor, first
    class's held) is fitted to that class's rms radius over the first class's. Simulated classes are the true
    size classes."""
    from tempest_track.measures import class_layer_statistics
    sc = resolve_size_classes(vals, require_drag=True)
    if bool(np.any(sc["class_drag_coeff_s_inv"] <= 0.0)):
        raise ValueError("--match requires all particles.size_classes drag_coeff_s_inv > 0")
    if int(vals["particles"]["count"]) < 2:
        raise ValueError("--match requires particles.count >= 2")
    m0, m_vec, bm, pt = (float(sc["class_mass_kg"][0]), sc["mass_kg"],
                         motion_vals["benchmark"], motion_vals["particles"])
    planar = bool(bm["planar_only"])
    tgt_a, tgt_v = float(pt["typical_spacing_mm"]), float(pt["typical_speed_m_s"])
    tgt_z = None if planar else (None if pt.get("depth_spread_mm") is None else float(pt["depth_spread_mm"]))
    if tgt_v <= 0.0 or (not planar and (tgt_z is None or tgt_z <= 0.0)):
        raise ValueError("--match requires positive typical_speed_m_s (and depth_spread_mm if non-planar)")
    tols = {"typical_spacing_mm": float(bm["tol_spacing"]), "typical_speed_m_s": float(bm["tol_speed"]),
            "depth_spread_mm": float(bm["tol_depth_close_pass"])}
    tgt_l = None if (planar or not pt.get("class_depth_sd_mm")) else [float(v) for v in pt["class_depth_sd_mm"]]
    if tgt_l is not None and (len(tgt_l) != len(sc["class_count"]) or min(tgt_l) <= 0.0):
        raise ValueError("--match needs particles.class_depth_sd_mm > 0, one per size class")
    if int(match_seeds) < 1:
        raise ValueError("--match-seeds must be >= 1")
    work = {**vals, "simulation": dict(vals.get("simulation") or {})}
    fp = dict(work["simulation"].get("force_params") or {})
    pair_fn, _ = _parse_force_params(fp, m0, require_trap=False)
    t_dust = float(work["simulation"].get("dust_temperature_k")
                   or (tgt_v**2 / ((2 if planar else 3) * KB_SI * float(np.mean(1.0 / m_vec)))))
    if planar and not (fp.get("k_z_n_m") and float(fp["k_z_n_m"]) > 0.0):
        raise ValueError("Planar --match requires simulation.force_params.k_z_n_m > 0")
    omega_z = float(fp.get("omega_z_rad_s", 0.0) or 0.0)
    k_xy_cent = (float(np.max(sc["class_mass_kg"] / sc["class_charge_factor"])) * omega_z * omega_z
                 if omega_z != 0.0 else 0.0)
    k_z = float(fp.get("k_z_n_m") or (KB_SI * t_dust / ((tgt_z * 1e-3) ** 2)))  # type: ignore[operator]
    k_xy = float(fp.get("k_xy_n_m")
                 or max(1e-18, abs(scalar_pair_force(pair_fn, tgt_a * 1e-3)) / (tgt_a * 1e-3) + 1.2 * k_xy_cent))
    fps, ref_w = int(work["sweep"]["frames_per_sweep"]), bm.get("reference_window_s")
    ref_k, hist = str(bm.get("reference_window_kernel") or ""), []
    h_sd = t_z = w_t = None
    if tgt_l is not None:   # own heights fixed at the measured spreads; T_z fitted to the motion within a particle
        h_sd = ([float(v) * 1e-3 for v in pt["class_height_sd_mm"]] if pt.get("class_height_sd_mm")
                else [float(v) for v in (fp.get("height_sd_m") or [0.0] * len(tgt_l))])
        if len(h_sd) != len(tgt_l) or any(not (t > h * 1e3 >= 0.0) for t, h in zip(tgt_l, h_sd)):
            raise ValueError("--match needs particles.class_height_sd_mm >= 0 and below class_depth_sd_mm, one per "
                             "size class")
        w_t = [math.sqrt(t * t - (h * 1e3) ** 2) for t, h in zip(tgt_l, h_sd)]
        t_z = _t_z_value(fp) or t_dust
        tols.update({f"class_{q}_sd_mm[{c}]": float(bm["tol_depth_close_pass"])
                     for q in ("depth", "within") for c in range(len(tgt_l))})
    n_cls = len(sc["class_count"])
    tgt_r = None if not pt.get("class_rms_radius_mm") or n_cls < 2 else [float(v) for v in pt["class_rms_radius_mm"]]
    f_xy, f0 = None, _k_xy_factor(fp, n_cls)
    if tgt_r is not None:   # per-class horizontal trap factor (first held) to the radius ratios
        if len(tgt_r) != n_cls or min(tgt_r) <= 0.0:
            raise ValueError("--match needs particles.class_rms_radius_mm > 0, one per size class")
        f_xy = [1.0] * n_cls if f0 is None else [float(v) for v in f0]   # the first class's factor is held
        tols.update({f"class_rms_radius_ratio[{c}]": float(bm["tol_spacing"]) for c in range(1, n_cls)})
    m_q = [float(m) / float(q) for m, q in zip(sc["class_mass_kg"], sc["class_charge_factor"])]
    # rotation: every held factor sets k_xy's confinement floor (class 0's when the others are fitted; every class's
    # when no radius target fits them and the input's factors pass to the simulator unchanged)
    held = ([(0, f_xy[0])] if f_xy is not None else [] if f0 is None else list(enumerate(map(float, f0))))
    if held and omega_z != 0.0:
        k_xy_cent = max(k_xy_cent, *(m_q[c] * omega_z * omega_z / f for c, f in held))
        k_xy = max(k_xy, 1.05 * k_xy_cent)

    def _confine() -> None:   # rotation: each further class keeps q_c k_xy f_c >= 1.05 m_c omega_z^2
        if f_xy is not None and omega_z != 0.0:
            for c in range(1, n_cls):
                f_xy[c] = max(f_xy[c], 1.05 * m_q[c] * omega_z * omega_z / k_xy)

    _confine()
    if ref_k != "savgol_poly2":
        raise ValueError(f"Unsupported reference_window_kernel {ref_k!r}; only 'savgol_poly2' supported")
    n_sw = int(sweeps) + (1 if int(work["sweep"].get("phase_offset_frames") or 0) > 0 else 0) + 1
    w_req = _window_width(ref_w, fps / float(work["camera"]["frame_rate_hz"]))
    if n_sw < w_req:
        raise ValueError(f"Need >= {w_req} sweep samples for reference_window_s={ref_w} (got {n_sw})")
    clamp = lambda r: max(0.25, min(4.0, r))

    def _fp() -> dict[str, Any]:
        return {**fp, "k_xy_n_m": k_xy, "k_z_n_m": k_z,
                **({} if h_sd is None else {"height_sd_m": list(h_sd), "dust_temperature_z_k": t_z}),
                **({} if f_xy is None else {"k_xy_class_factor": list(f_xy)})}

    def _eval(run_seed: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
        work["simulation"].update(force_params=_fp(), dust_temperature_k=t_dust)
        res, ms = None, []
        for s in range(int(run_seed), int(run_seed) + int(match_seeds)):
            r = run_simulation(work, sweeps=sweeps, seed=s, burn_in_s=burn_in_s)
            m = measure_motion(r["t"][::fps], r["x"][::fps], planar_only=planar,
                               reference_window_s=ref_w, reference_window_kernel=ref_k, window_samples=w_req)
            if tgt_l is not None or tgt_r is not None:   # true size classes
                xs = r["x"][::fps]
                st = class_layer_statistics(xs, np.ones(xs.shape[:2], bool), work, labels=r["size_class"])
                if any(v is None for v in st["depth_sd_mm"]):
                    raise ValueError("--match: a size class has no particles in the run")
                if tgt_l is not None:
                    m["class_depth_sd_mm"], m["class_within_sd_mm"] = st["depth_sd_mm"], st["within_sd_mm"]
                if tgt_r is not None:
                    m["class_rms_radius_mm"] = st["rms_radius_mm"]
            ms.append(m); res = r if res is None else res
        meas = ms[0] if len(ms) == 1 else {   # seed mean (element-wise for per-class lists)
            k: (None if ms[0][k] is None else [float(np.mean(c)) for c in zip(*(m[k] for m in ms))]
                if isinstance(ms[0][k], list) else float(np.mean([m[k] for m in ms]))) for k in ms[0]}
        errs = {"typical_spacing_mm": abs(meas["typical_spacing_mm"] - tgt_a) / tgt_a,
                "typical_speed_m_s": abs(meas["typical_speed_m_s"] - tgt_v) / tgt_v}
        if not planar and tgt_z:
            errs["depth_spread_mm"] = abs(meas["depth_spread_mm"] - tgt_z) / tgt_z
        for c, t_c in enumerate(tgt_l or ()):
            errs[f"class_depth_sd_mm[{c}]"] = abs(meas["class_depth_sd_mm"][c] - t_c) / t_c
        for c, w_c in enumerate(w_t or ()):
            errs[f"class_within_sd_mm[{c}]"] = abs(meas["class_within_sd_mm"][c] - w_c) / w_c
        for c in range(1, len(tgt_r or ())):
            q_t = tgt_r[c] / tgt_r[0]   # type: ignore[index]
            q_m = meas["class_rms_radius_mm"][c] / meas["class_rms_radius_mm"][0]
            errs[f"class_rms_radius_ratio[{c}]"] = abs(q_m - q_t) / q_t
        return res, meas, errs

    for it in range(max_iter):
        _, meas, errs = _eval(seed + 1000)
        hist.append({"iter": it, "T_dust": t_dust, "k_xy": k_xy, "k_z": k_z, "meas": meas, "errs": errs,
                     **({} if h_sd is None else {"height_sd_m": list(h_sd), "T_z": t_z}),
                     **({} if f_xy is None else {"k_xy_class_factor": list(f_xy)})})
        if all(errs[k] <= 0.5 * tols[k] for k in errs):
            break
        t_new = t_dust * clamp((tgt_v / max(meas["typical_speed_m_s"], 1e-12)) ** 1.6)
        if t_z is not None and w_t is not None:   # k_z to the cloud's depth spread; T_z / k_z to the within-SD^2
            k_new = k_z * clamp((meas["depth_spread_mm"] / tgt_z) ** 1.6) if meas["depth_spread_mm"] else k_z
            r_w = float(np.mean([(w / max(float(mw), 1e-12)) ** 2 for w, mw in zip(w_t, meas["class_within_sd_mm"])]))
            t_z, k_z = t_z * clamp(r_w * k_new / k_z), k_new
        elif not planar and tgt_z and meas["depth_spread_mm"]:
            k_z *= clamp((t_new / t_dust) * (meas["depth_spread_mm"] / tgt_z) ** 1.6)
        if f_xy is not None and tgt_r is not None:   # a weaker trap widens that class's ring
            for c in range(1, n_cls):
                q_m = meas["class_rms_radius_mm"][c] / meas["class_rms_radius_mm"][0]
                f_xy[c] *= clamp((q_m / (tgt_r[c] / tgt_r[0])) ** 1.5)
        k_xy_next = k_xy * clamp((meas["typical_spacing_mm"] / tgt_a) ** 1.5)
        k_xy, t_dust = (max(k_xy_next, 1.05 * k_xy_cent) if k_xy_cent > 0.0 else k_xy_next), t_new
        _confine()
    res, meas, errs = _eval(seed)
    hist.append({"iter": "final", "T_dust": t_dust, "k_xy": k_xy, "k_z": k_z, "meas": meas, "errs": errs,
                 **({} if h_sd is None else {"height_sd_m": list(h_sd), "T_z": t_z}),
                 **({} if f_xy is None else {"k_xy_class_factor": list(f_xy)})})
    return res, _fp(), t_dust, hist, all(errs[k] <= tols[k] for k in errs)


def run(args: argparse.Namespace) -> int:
    def _refuse(reason: str, nxt: str) -> int:
        print(f"REFUSED [simulate]: {reason}\nNext: {nxt}")
        return 2
    setup_path = Path(args.setup)
    try:
        vals = load_setup(setup_path, required=SIMULATE_REQUIRED)[0]
        mvals = (load_setup(Path(args.motion_setup), required=SIMULATE_REQUIRED)[0]
                 if args.motion_setup else vals)
    except (FileNotFoundError, ValueError) as exc:
        return _refuse(f"Invalid setup {setup_path}: {exc}", "just calibrate --preview")
    try:
        if args.match:
            if not args.matched_setup_out:
                nxt = (f"just simulate --setup {setup_path} --match "
                       "--matched-setup-out .cache/fitted.toml --preview")
                return _refuse(
                    "--match requires --matched-setup-out to persist fitted hidden force parameters", nxt)
            res, fp, t_dust, hist, ok = match_motion(
                vals, mvals, sweeps=args.sweeps, seed=args.seed, burn_in_s=args.burn_in_s,
                match_seeds=int(getattr(args, "match_seeds", 1)))
            if not ok:
                best = min(hist[:-1], key=lambda h: max(h["errs"].values()))
                return _refuse(f"--match missed tol on seed {args.seed}: final={hist[-1]['errs']} "
                               f"(best iter {best['iter']}: {best['errs']})",
                               f"just simulate --setup {setup_path} --match --sweeps {args.sweeps} --preview")
            raw = tomllib.loads(setup_path.read_text(encoding="utf-8"))
            note = f"Matched ({len(hist)-1} iters); final errs={hist[-1]['errs']}"
            raw.setdefault("simulation", {}).update(
                force_params={"value": fp, "source": "fitted", "note": note},
                dust_temperature_k={"value": t_dust, "source": "fitted", "note": note})
            Path(args.matched_setup_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.matched_setup_out).write_text(tomli_w.dumps(raw), encoding="utf-8")
        else:
            res = run_simulation(vals, sweeps=args.sweeps, seed=args.seed, burn_in_s=args.burn_in_s)
    except ValueError as exc:
        return _refuse(str(exc), f"just simulate --setup {setup_path} --preview")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **res)
    validate_format("truth_traj", out_path)
    return 0

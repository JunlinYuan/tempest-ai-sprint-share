"""Render mdtrack trajectories into scanning-laser-sheet image sweeps.

Each saved mdtrack frame becomes one sweep: a stack of camera images, one per
laser-sheet position along z, with the camera looking along z. The true
particle positions are written next to the images, in pixel and slice
coordinates, so a detector and a linker can be scored exactly.

Forward model (all parameters are in `Camera`):

- The camera sees a box of `nx * px` by `ny * px` by `nz * dz` reduced units.
  The box is centred on y = z = 0 and translates along x at `v_cam`, so a
  cloud drifting with the flow stays in view while stragglers leave it.
- A particle is a point source. In a slice it is a Gaussian spot of width
  `psf_sigma` pixels, integrated exactly over each pixel, with total counts
  `flux * brightness_i * exp(-(z - z_slice)^2 / (2 sheet_sigma^2))`.
- Each pixel gets a constant background, Poisson shot noise on signal plus
  background, Gaussian read noise, and is rounded and clipped to `bit_depth`.

Not modelled: particle motion during a sweep (all slices of a sweep share one
instant), optical aberrations, sheet-position error, and hot or dead pixels.

Coordinates: `img[s, r, c]` is slice s, row r (y), column c (x). Integer pixel
coordinates are pixel centres:

    x_px = (x - x_cam(t)) / px - 0.5,   x_cam(t) = x0 + v_cam * t
    y_px = (y - y0) / px - 0.5
    z_sl = (z - z0) / dz - 0.5

Usage:

    python -m burton_sprint.synth_images traj.npz --out sweeps/ --v_cam 0.5 \
        --stride 4 --seed 101 --preview
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path

import numpy as np

_erf = np.vectorize(erf, otypes=[float])


@dataclass
class Camera:
    nx: int = 256               # pixels along x (columns)
    ny: int = 128               # pixels along y (rows)
    nz: int = 48                # laser-sheet positions per sweep (slices)
    px: float = 0.1             # pixel size, reduced length units
    dz: float = 0.25            # slice spacing, reduced length units
    sheet_fwhm: float = 0.2     # laser-sheet thickness (FWHM), reduced units
    psf_sigma: float = 1.0      # Gaussian spot width, pixels
    flux: float = 4000.0        # total counts of a particle at the sheet centre
    brightness_sd: float = 0.2  # log-normal spread of per-particle brightness
    background: float = 60.0    # counts per pixel
    read_noise: float = 6.0     # counts, Gaussian
    bit_depth: int = 12
    v_cam: float = 0.5          # camera speed along x, reduced units
    x0: float | None = None     # left edge at t = 0; default centres x = 0

    def origin(self):
        x0 = -0.5 * self.nx * self.px if self.x0 is None else self.x0
        return x0, -0.5 * self.ny * self.px, -0.5 * self.nz * self.dz

    def to_pixels(self, x, t):
        """Reduced-unit positions (..., 3) at time t -> (x_px, y_px, z_sl)."""
        x0, y0, z0 = self.origin()
        out = np.empty_like(x, dtype=float)
        out[..., 0] = (x[..., 0] - x0 - self.v_cam * t) / self.px - 0.5
        out[..., 1] = (x[..., 1] - y0) / self.px - 0.5
        out[..., 2] = (x[..., 2] - z0) / self.dz - 0.5
        return out


def in_view(pix, cam: Camera):
    """True where a particle's centre lies inside the imaged volume."""
    return ((pix[..., 0] > -0.5) & (pix[..., 0] < cam.nx - 0.5)
            & (pix[..., 1] > -0.5) & (pix[..., 1] < cam.ny - 0.5)
            & (pix[..., 2] > -0.5) & (pix[..., 2] < cam.nz - 0.5))


def expected_counts(pix, brightness, cam: Camera):
    """Noise-free signal (no background) for one sweep, shape (nz, ny, nx)."""
    img = np.zeros((cam.nz, cam.ny, cam.nx))
    sig_z = cam.sheet_fwhm / 2.3548200450309493 / cam.dz      # in slices
    half = int(np.ceil(4 * cam.psf_sigma)) + 1
    reach = int(np.ceil(4 * sig_z)) + 1
    s2 = sqrt(2.0) * cam.psf_sigma
    for (xp, yp, zs), b in zip(pix, brightness):
        c, r, s = int(round(xp)), int(round(yp)), int(round(zs))
        cols = np.arange(max(c - half, 0), min(c + half + 1, cam.nx))
        rows = np.arange(max(r - half, 0), min(r + half + 1, cam.ny))
        slices = np.arange(max(s - reach, 0), min(s + reach + 1, cam.nz))
        if not (len(cols) and len(rows) and len(slices)):
            continue
        gx = 0.5 * (_erf((cols + 0.5 - xp) / s2) - _erf((cols - 0.5 - xp) / s2))
        gy = 0.5 * (_erf((rows + 0.5 - yp) / s2) - _erf((rows - 0.5 - yp) / s2))
        w = cam.flux * b * np.exp(-0.5 * ((slices - zs) / sig_z) ** 2)
        img[slices[0]:slices[-1] + 1, rows[0]:rows[-1] + 1,
            cols[0]:cols[-1] + 1] += w[:, None, None] * np.outer(gy, gx)
    return img


def add_noise(signal, cam: Camera, rng):
    """Background, shot noise, read noise, and quantization."""
    img = rng.poisson(signal + cam.background).astype(float)
    img += rng.normal(0.0, cam.read_noise, img.shape)
    top = 2 ** cam.bit_depth - 1
    return np.clip(np.rint(img), 0, top).astype(np.uint16)


def render(traj_path, out_dir, cam: Camera, stride=1, seed=0, n_frames=None,
           preview=False):
    """Render every `stride`-th mdtrack frame. Returns the number of sweeps."""
    d = np.load(traj_path)
    x, t = d["x"][::stride], d["t"][::stride]
    if n_frames is not None:
        x, t = x[:n_frames], t[:n_frames]
    K, N, _ = x.shape
    rng = np.random.default_rng(seed)
    brightness = np.exp(rng.normal(0.0, cam.brightness_sd, N))

    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    if preview:
        (out / "preview").mkdir(exist_ok=True)
        import matplotlib.image as mpimg

    pix = np.empty((K, N, 3))
    for k in range(K):
        pix[k] = cam.to_pixels(x[k], t[k])
        img = add_noise(expected_counts(pix[k], brightness, cam), cam, rng)
        np.savez_compressed(out / "frames" / f"frame_{k:04d}.npz", img=img)
        if preview:
            mpimg.imsave(out / "preview" / f"frame_{k:04d}.png", img.max(axis=0),
                         cmap="gray", vmin=cam.background - 3 * cam.read_noise,
                         vmax=cam.background + 0.1 * cam.flux)

    np.savez_compressed(out / "truth.npz", t=t, ids=np.arange(N), xyz=x,
                        pix=pix, in_view=in_view(pix, cam), brightness=brightness)
    meta = {"camera": dataclasses.asdict(cam), "origin": cam.origin(),
            "n_frames": K, "dt_frame": float(t[1] - t[0]) if K > 1 else None,
            "stride": stride, "render_seed": seed,
            "image_axes": "img[slice, row(y), col(x)], uint16",
            "pixel_convention": "integer coordinates are pixel/slice centres"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return K


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj", help="mdtrack output .npz")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=None)
    ap.add_argument("--preview", action="store_true",
                    help="also write a max-over-slices PNG per sweep")
    for f in dataclasses.fields(Camera):
        kind = float if f.name == "x0" else type(f.default)
        ap.add_argument(f"--{f.name}", type=kind, default=f.default)
    a = vars(ap.parse_args(argv))
    cam = Camera(**{f.name: a[f.name] for f in dataclasses.fields(Camera)})
    n = render(a["traj"], a["out"], cam, a["stride"], a["seed"], a["n_frames"],
               a["preview"])
    print(f"wrote {n} sweeps of {cam.nz} x {cam.ny} x {cam.nx} to {a['out']}")


if __name__ == "__main__":
    main()

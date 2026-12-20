#!/usr/bin/env python3
"""Spinning latitude/longitude grid on the globe, with the surface speed at five latitudes.

    v = R w cos(phi),  phi the latitude in [-pi/2, pi/2], positive towards the top pole

Takes the middle --seconds of the video and needs the lookback run of that video
(rotation.lookback), which gives the cone-fit centre and size of the globe in every
frame, the spin axis (mean Kabsch axis of the whole run) and the spin rate.

The grid is locked to the surface, not turned at a constant rate. Corners found in
the middle frame are flowed straight to every other frame, and one Kabsch fit per
frame gives the rotation from the middle frame, so errors do not add up and the
grid also follows the small tipping of the globe. The grid's pole is the spin axis
in the middle frame; zero longitude faces the camera there.

The globe's outline is not quite that of a sphere (about 4 px wide and 4 px short in
full_rotation), so the drawn grid is stretched by one fixed affine map that takes the
sphere's outline to the edge seen in the slice. This changes the drawing only, not the rates or speeds.

The speeds use one rate, w = the mean projected rate over the slice. Arrow length
is proportional to speed. The grid is checked by unwrapping the first and last
frames to latitude/longitude and measuring how far the texture has slipped.

From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.surface_velocity
    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.surface_velocity --radius 4.5
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

# time_budget has to come first: importing compare_trackers on its own crashes Python
from rotation.time_budget import VIDEO, Calib  # isort: skip
from rotation.compare_trackers import FB_THR, INNER, LK, Globe, kabsch, lift, project, rays  # isort: skip

HERE = Path(__file__).resolve().parent
RUN = HERE / "out" / "lookback" / "full_rotation_w2s_calibrated_cone"
OUT = HERE / "out" / "surface_velocity"

GRID_DEG = 20
LABEL_LATS = (60, 40, 20, 0, -20)
ARROW = 0.5                         # arrow length at the equator, in globe radii
SS = 3                              # supersampling of the drawn lines
GRID_BGR = (255, 255, 255)
ARROW_BGR = (120, 40, 0)
N_CORNERS = 600


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ------------------------------------------------------------------ geometry
def globes(run, frames, calib, shape):
    """Sphere centre (in globe radii, camera frame) for each frame, from the lookback run."""
    out = {}
    for t in frames:
        c = np.array([run["cx"][t], run["cy"][t]])
        r = float(run["radius"][t])
        C = rays(c[None], calib)[0] / np.sin(np.arctan(r / calib.K[0, 0]))
        inner = np.zeros(shape, np.uint8)
        cv2.circle(inner, (int(round(c[0])), int(round(c[1]))), int(INNER * r), 255, -1)
        out[t] = Globe(inner, C, c, r, inner)
    return out


def body_axes(spin, C):
    """Rows x (lon 0, facing the camera), y (lon 90), north. North is the pole towards image up."""
    north = -spin if spin[1] > 0 else spin
    cam = -C / np.linalg.norm(C)
    x = unit(cam - (cam @ north) * north)
    return np.stack([x, np.cross(north, x), north])


def on_sphere(lat, lon, B):
    lat, lon = np.broadcast_arrays(np.radians(lat), np.radians(lon))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1) @ B


def visible(n, C):
    """A surface point is seen when its normal faces the camera."""
    return np.sum(n * (C + n), axis=-1) < 0


def outline_shape(images, gl, calib):
    """Affine map about the centre, sphere's outline -> observed edge: (2x2 stretch, offset).

    The edge is the strongest colour step within 8 px of the sphere's outline, as a
    median over the frames. The globe sways across the background, so background
    lines do not survive the median.
    """
    k = np.radians(np.arange(0, 360, 2))
    ring = np.column_stack([np.cos(k), np.sin(k)])
    step = np.arange(-8, 8.01, 0.25)
    rims, gaps = [], []
    for t in images:
        g = gl[t]
        u = unit(g.C)
        e = unit(np.cross(u, [0.0, 1.0, 0.0]))
        a = np.arcsin(1.0 / np.linalg.norm(g.C))
        rim = project(np.cos(a) * u + np.sin(a) * ring @ np.stack([e, np.cross(u, e)]), calib)
        out = unit(rim - g.centre_px)
        lab = cv2.cvtColor(cv2.GaussianBlur(images[t], (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
        at = (rim + step[:, None, None] * out).astype(np.float32)
        prof = cv2.remap(lab, at[..., 0], at[..., 1], cv2.INTER_LINEAR)
        jump = np.linalg.norm(prof[8:] - prof[:-8], axis=-1)        # change over 2 px
        rims.append(rim - g.centre_px)
        gaps.append(step[jump.argmax(0) + 4])
    rim, gap = np.mean(rims, axis=0), np.median(gaps, axis=0)
    out = unit(rim)

    def left(x):            # distance still to go from the mapped outline to the edge
        return gap - np.sum((rim @ x[:4].reshape(2, 2).T + x[4:] - rim) * out, axis=1)

    # only movement across the edge is seen, so keep the stretch symmetric (no turn)
    full = lambda y: np.array([y[0], y[1], y[1], y[2], y[3], y[4]])
    fit = least_squares(lambda y: left(full(y)), [1, 0, 1, 0, 0], x_scale=[0.01, 0.01, 0.01, 1, 1],
                        loss="soft_l1", f_scale=0.5)
    x = full(fit.x)
    return (x[:4].reshape(2, 2), x[4:]), float(np.median(np.abs(gap))), float(np.median(np.abs(left(x))))


def to_image(n, g, calib, M):
    """Surface points (unit vectors, camera frame) to pixels on the observed globe."""
    return g.centre_px + (project(g.C + n.reshape(-1, 3), calib) - g.centre_px) @ M[0].T + M[1]


# ------------------------------------------------------------------ tracking
def track(greys, gl, frames, mid, calib):
    """Rotation from the middle frame to every frame."""
    src = greys[mid]
    p0 = cv2.goodFeaturesToTrack(src, N_CORNERS, 0.005, 8, mask=gl[mid].inner, blockSize=7)
    n0 = lift(p0.reshape(-1, 2), gl[mid], calib)
    R = {mid: np.eye(3)}
    stats = {}
    flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    for step in (1, -1):
        t = mid + step
        while t in greys:
            # start the search where the previous frame's rotation puts each corner
            guess = project(gl[t].C + n0 @ R[t - step].T, calib).astype(np.float32).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(src, greys[t], p0, guess.copy(), flags=flags, **LK)
            pb, sb, _ = cv2.calcOpticalFlowPyrLK(greys[t], src, p1, p0.copy(), flags=flags, **LK)
            q = p1.reshape(-1, 2)
            ok = (st.ravel() == 1) & (sb.ravel() == 1)
            ok &= np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < FB_THR
            ok &= np.linalg.norm(q - gl[t].centre_px, axis=1) < 0.9 * gl[t].radius_px
            n1 = lift(q, gl[t], calib)
            ok &= np.all(np.isfinite(n1), axis=1)
            for _ in range(3):                                  # trim outliers at 3 px
                Rt = kabsch(n0[ok], n1[ok])
                err = np.linalg.norm(project(gl[t].C + n0 @ Rt.T, calib) - q, axis=1)
                ok &= err < 3.0
            R[t] = Rt
            stats[t] = (int(ok.sum()), float(np.median(err[ok])))
            t += step
    return R, stats


# ------------------------------------------------------------------ drawing
def font(size, bold=False):
    for name in (("seguisb.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def pill(lines, pad=(9, 4), gap=3, alpha=175):
    """Text lines [(text, font), ...] on a dark rounded box, as float BGR and alpha."""
    sizes = [f.getbbox(s) for s, f in lines]
    heights = [sum(f.getmetrics()) for _, f in lines]
    w = int(max(b[2] for b in sizes)) + 2 * pad[0]
    h = sum(heights) + gap * (len(lines) - 1) + 2 * pad[1]
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 7, fill=(12, 16, 24, alpha))
    y = pad[1]
    for (s, f), dy in zip(lines, heights):
        d.text((pad[0], y), s, font=f, fill=(255, 255, 255, 255))
        y += dy + gap
    a = np.asarray(im, np.float32)
    return a[..., 2::-1].copy(), a[..., 3] / 255.0


def paste(img, sprite, x, y):
    """Alpha-blend a sprite with its top-left corner at a sub-pixel position."""
    rgb, a = sprite
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    h, w = a.shape
    M = np.float32([[1, 0, x - x0], [0, 1, y - y0]])
    size = (w + 1, h + 1)
    a2 = cv2.warpAffine(a, M, size)[..., None]
    c2 = cv2.warpAffine(rgb * a[..., None], M, size)
    roi = img[y0:y0 + h + 1, x0:x0 + w + 1]
    roi[:] = c2 + roi * (1 - a2)


class Layer:
    """Anti-aliased coverage mask, drawn SS times larger and averaged down."""

    def __init__(self, shape):
        self.shape = shape
        self.m = np.zeros((shape[0] * SS, shape[1] * SS), np.uint8)

    def _fix(self, p):
        return np.round(((np.asarray(p) + 0.5) * SS - 0.5) * 16).astype(np.int32)

    def line(self, p, width):
        cv2.polylines(self.m, [self._fix(p).reshape(-1, 1, 2)], False, 255,
                      max(1, int(round(width * SS))), cv2.LINE_AA, 4)

    def poly(self, p):
        cv2.fillPoly(self.m, [self._fix(p).reshape(-1, 1, 2)], 255, cv2.LINE_AA, 4)

    def dot(self, p, r):
        x, y = self._fix(p)
        cv2.circle(self.m, (int(x), int(y)), int(round(r * SS * 16)), 255, -1, cv2.LINE_AA, 4)

    def alpha(self):
        return cv2.resize(self.m, self.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def blend(img, a, bgr):
    img += a[..., None] * (np.float32(bgr) - img)


def draw(image, g, A, calib, M, spin_sign, labels, header):
    """A holds the grid axes of this frame (rows, camera coordinates)."""
    img = image.astype(np.float32)
    shape = img.shape[:2]
    C = g.C

    grid = Layer(shape)
    fine = np.linspace(-180, 180, 361)
    curves = [(on_sphere(lat, fine, A), 2.6 if lat == 0 else 1.4)
              for lat in range(-80, 81, GRID_DEG)]
    curves += [(on_sphere(np.linspace(-80, 80, 161), lon, A), 1.4)
               for lon in range(0, 360, GRID_DEG)]
    for n, width in curves:
        vis = visible(n, C)
        px = to_image(n, g, calib, M)
        cuts = np.flatnonzero(np.diff(vis.astype(int))) + 1
        for idx in np.split(np.arange(len(n)), cuts):
            if vis[idx[0]] and len(idx) > 1:
                grid.line(px[idx], width)
    a = grid.alpha()
    blend(img, 0.45 * np.clip(2.0 * cv2.GaussianBlur(a, (0, 0), 1.6), 0, 1), (0, 0, 0))
    blend(img, 0.8 * a, GRID_BGR)

    halo, body = Layer(shape), Layer(shape)
    spots = []
    for lat in LABEL_LATS:
        n = on_sphere(lat, 0.0, A)
        v = np.cross(spin_sign * A[2], n)           # length cos(lat), along the motion
        p, q = to_image(np.stack([n, n + ARROW * v]), g, calib, M)
        d = unit(q - p)
        s = np.array([-d[1], d[0]])
        neck = q - 13 * d
        for L, e in ((halo, 1.8), (body, 0.0)):
            L.line([p, neck], 3.4 + 2 * e)
            L.poly([q + 1.6 * e * d, neck - e * d + (6.5 + 1.5 * e) * s, neck - e * d - (6.5 + 1.5 * e) * s])
            L.dot(p, 4.6 + e)
        spots.append(p)
    blend(img, halo.alpha(), (255, 255, 255))
    blend(img, body.alpha(), ARROW_BGR)

    for p, sprite in zip(spots, labels):
        paste(img, sprite, p[0] + 12, p[1] - sprite[1].shape[0] / 2)
    paste(img, header, 18, 18)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------- check
def slip(g0, A0, im0, g1, A1, im1, calib, M, px_per_deg=4):
    """How far the texture moved relative to the grid between two frames, in degrees.

    Both frames are unwrapped to latitude/longitude with their own grid, then patches
    of the first are searched for in the second. Returns (lat, d_lon*cos(lat), d_lat, ncc).
    """
    def unwrap(im, g, A):
        lat, lon = np.meshgrid(np.arange(62, -36, -1 / px_per_deg),
                               np.arange(-52, 52, 1 / px_per_deg), indexing="ij")
        n = on_sphere(lat, lon, A)
        m = to_image(n, g, calib, M).reshape(*lat.shape, 2).astype(np.float32)
        ok = np.sum(-n * unit(g.C + n), -1) > 0.3
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return cv2.remap(grey, m[..., 0], m[..., 1], cv2.INTER_LINEAR), ok, lat, lon

    a, oka, lat, _ = unwrap(im0, g0, A0)
    b, okb, _, _ = unwrap(im1, g1, A1)
    half, reach = 5 * px_per_deg, 4 * px_per_deg
    rows = []
    for i in range(half + reach, a.shape[0] - half - reach, 2 * half):
        for j in range(half + reach, a.shape[1] - half - reach, 2 * half):
            big = (slice(i - half - reach, i + half + reach + 1), slice(j - half - reach, j + half + reach + 1))
            if not (oka[big].all() and okb[big].all()):
                continue
            s = cv2.matchTemplate(b[big], a[i - half:i + half + 1, j - half:j + half + 1], cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(s)
            if score < 0.5 or not (0 < x < 2 * reach and 0 < y < 2 * reach):
                continue
            sub = lambda l, c, r: 0.5 * (l - r) / (l - 2 * c + r)
            dx = x + sub(s[y, x - 1], s[y, x], s[y, x + 1]) - reach
            dy = y + sub(s[y - 1, x], s[y, x], s[y + 1, x]) - reach
            f = lat[i, j]
            rows.append((f, dx / px_per_deg * np.cos(np.radians(f)), -dy / px_per_deg, score))
    return np.array(rows).reshape(-1, 4)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", type=Path, default=VIDEO)
    p.add_argument("--run", type=Path, default=RUN, help="lookback run, path without suffix")
    p.add_argument("--radius", type=float, default=4.5, help="globe radius in metres (assumed; the report uses 4.5)")
    p.add_argument("--seconds", type=float, default=10.0)
    args = p.parse_args()

    run = {k: v for k, v in np.load(f"{args.run}.npz").items() if not k.startswith("pair")}
    meta = json.loads(Path(f"{args.run}.json").read_text(encoding="utf-8"))
    calib = Calib(np.array(meta["K"]), np.array(meta["dist"]))
    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    count = int(round(args.seconds * fps))
    first = (total - count) // 2
    frames = range(first, first + count)
    mid = first + count // 2
    if frames[-1] + meta["gap_frames"] >= len(run["cx"]):
        raise SystemExit("the lookback run does not cover the middle of this video")

    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    images = {}
    for t in frames:
        ok, images[t] = cap.read()
        if not ok:
            raise SystemExit(f"cannot read frame {t}")
    cap.release()
    shape = images[mid].shape[:2]
    gl = globes(run, frames, calib, shape)

    spin = unit(np.nansum(run["rotvec"], axis=0))
    B = body_axes(spin, gl[mid].C)
    spin_sign = float(np.sign(spin @ B[2]))
    R, stats = track({t: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for t, im in images.items()},
                     gl, frames, mid, calib)
    axes = {t: B @ R[t].T for t in frames}

    M, before, after = outline_shape({t: images[t] for t in frames[::15]}, gl, calib)

    # each 2 s rate belongs to the middle of its window, so read it one second later
    lag = meta["gap_frames"] // 2
    sel = slice(first + lag, first + count + lag)
    rates = run["rotvec"][sel] @ spin / run["dt_s"][sel]
    omega = float(np.mean(rates))
    span = cv2.Rodrigues(R[frames[-1]] @ R[first].T)[0].ravel()
    omega_direct = float(span @ spin) / ((count - 1) / fps)
    speeds = {lat: args.radius * omega * np.cos(np.radians(lat)) for lat in LABEL_LATS}

    t0, t1 = first / fps, (first + count) / fps
    print(f"{args.video.name}: frames {first}-{frames[-1]}  ({t0:.1f}-{t1:.1f} s)")
    print(f"rate, lookback projection  {np.degrees(omega):.4f} deg/s  "
          f"(range {np.degrees(rates.min()):.3f}-{np.degrees(rates.max()):.3f})")
    print(f"rate, first to last frame  {np.degrees(omega_direct):.4f} deg/s")
    print(f"tipping over the slice     {np.degrees(np.linalg.norm(span - (span @ spin) * spin)):.2f} deg")
    print(f"corners in the fit         min {min(s[0] for s in stats.values())}, "
          f"worst median residual {max(s[1] for s in stats.values()):.2f} px")
    print(f"outline stretch            {np.round(M[0], 4).tolist()}, offset {np.round(M[1], 2).tolist()} px, "
          f"median gap to the globe edge {before:.2f} -> {after:.2f} px")
    for lat, v in speeds.items():
        print(f"  {lat:+3d} deg   {v:.4f} m/s")

    s = slip(gl[first], axes[first], images[first], gl[frames[-1]], axes[frames[-1]], images[frames[-1]], calib, M)
    print(f"texture slip against the grid, first to last frame, {len(s)} patches: "
          f"east {np.median(s[:, 1]):+.2f} deg, north {np.median(s[:, 2]):+.2f} deg, "
          f"median size {np.median(np.hypot(s[:, 1], s[:, 2])):.2f} deg, max {np.hypot(s[:, 1], s[:, 2]).max():.2f} deg")

    sign = lambda lat: "0°" if lat == 0 else f"{'+' if lat > 0 else '−'}{abs(lat)}°"
    labels = [pill([(f"{sign(lat)}   {speeds[lat]:.3f} m/s", font(17, True))]) for lat in LABEL_LATS]
    header = pill([("Surface speed by latitude:  v = Rω cos φ", font(20, True)),
                   (f"R = {args.radius:.1f} m (assumed)    ω = {np.degrees(omega):.3f} °/s = {omega:.4f} rad/s "
                    f"({args.seconds:g} s mean)", font(16))], pad=(14, 9))

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{args.video.stem}_surface_velocity"
    exe = shutil.which("ffmpeg")
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{shape[1]}x{shape[0]}", "-r", f"{fps:.5f}", "-i", "-",
         "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", f"{stem}.mp4"], stdin=subprocess.PIPE)
    for t in frames:
        out = draw(images[t], gl[t], axes[t], calib, M, spin_sign, labels, header)
        enc.stdin.write(out.tobytes())
        if t == mid:
            cv2.imwrite(f"{stem}.png", out)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    print(f"wrote {stem}.mp4 and {stem}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

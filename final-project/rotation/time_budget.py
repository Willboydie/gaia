#!/usr/bin/env python3
"""Per-frame time budget for segmentation, centre, and angular velocity.

Times ten separate 5 s chunks of one clip. Standalone segmenters share one
preprocess at max_side=640. AOTracker is timed as a whole (it preprocesses at
480 px itself). Angular velocity is KLT on every frame plus a fresh KLT step
every 2 s, each followed by RANSAC + Kabsch. Assumed focal length is 800 px.

Base Miniconda is used: it has OpenCV and scikit-learn. The modern env
has OpenCV but not scikit-learn, and the course env is Python 3.9, which
cannot import the current segmenter annotations. From final-project/:

    C:\\Users\\Admin\\miniconda3\\python.exe -m rotation.time_budget
"""
from __future__ import annotations

import csv
import json
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Recorded as arducam_20261203_132427_818.mp4, since renamed.
VIDEO = ROOT.parent / "videos" / "full_rotation.mp4"
OUT = Path(__file__).resolve().parent / "out" / "time_budget"
FOCAL = 800.0
FRAME_MS = 1000.0 / 30.0
N_CHUNKS = 10
CHUNK_S = 5.0
FIRST_S = 10.0
SLOW_S = 2.0

SEG_KEYS = (
    "ransac",
    "colour",
    "gmm",
    "combined_partial",
    "combined",
)
SEG_LABELS = {
    "ransac": "RANSAC",
    "colour": "Colour cues",
    "gmm": "GMM",
    "combined_partial": "Combined, no GrabCut",
    "combined": "Combined",
    "aotracker": "AOTracker",
}

FIELDS = (
    ["chunk", "chunk_start_s", "frame_in_chunk", "t_s", "preprocess_ms"]
    + [f"{k}_ms" for k in SEG_KEYS]
    + [f"ellipse_{k}_ms" for k in SEG_KEYS]
    + ["aotracker_ms", "sphere_ms", "klt_ms", "kabsch_ms", "slow_klt_ms", "slow_kabsch_ms",
       "current_ms", "full_ms"]
)


@dataclass
class Calib:
    """Camera matrix. dist is zero until a calibration file exists."""
    K: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))


def _silhouette_points(mask: np.ndarray, img: np.ndarray | None = None, margin: int = 3) -> np.ndarray:
    """Outline of the largest foreground region, dropping points on the frame or black padding."""
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.empty((0, 2))
    p = max(cnts, key=cv2.contourArea)
    p = p[:, 0, :] if p.ndim == 3 else p
    height, width = mask.shape[:2]
    ok = ((p[:, 0] >= margin) & (p[:, 0] < width - margin)
          & (p[:, 1] >= margin) & (p[:, 1] < height - margin))
    if img is not None:
        grey = img if img.ndim == 2 else img.max(axis=2)
        pad = cv2.dilate((grey <= 4).astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
        ok &= pad[p[:, 1], p[:, 0]] == 0
    return p[ok].astype(np.float64)


def _rays(px: np.ndarray, calib: Calib) -> np.ndarray:
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), calib.K, calib.dist).reshape(-1, 2)
    r = np.column_stack([n, np.ones(len(n))])
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def sphere_from_silhouette(px: np.ndarray, calib: Calib, radius: float):
    """Cone fit: every silhouette ray makes the same angle with the centre direction.

    Returns (C, alpha) with C in units of `radius`, or None.
    """
    if len(px) < 10:
        return None
    rays = _rays(px, calib)
    keep = np.ones(len(rays), bool)
    v = None
    for _ in range(3):
        if int(keep.sum()) < 3:
            return None
        v, *_ = np.linalg.lstsq(rays[keep], np.ones(int(keep.sum())), rcond=None)
        res = np.abs(rays @ v - 1)
        mad = float(np.median(res[keep])) + 1e-12
        keep = res < max(4 * mad, 1e-4)
    cos_a = 1.0 / np.linalg.norm(v)
    if not (0 < cos_a < 1):
        return None
    alpha = np.arccos(cos_a)
    return v * cos_a * radius / np.sin(alpha), alpha


def _install_ao_position() -> None:
    """compare_trackers imports these from ao_position.main, whose source is not in the tree."""
    if "ao_position.main" in sys.modules:
        return
    sys.path.insert(0, str(ROOT))
    pkg = types.ModuleType("ao_position")
    pkg.__path__ = [str(ROOT / "ao_position")]
    pkg.__package__ = "ao_position"
    mod = types.ModuleType("ao_position.main")
    mod.__package__ = "ao_position"
    mod.Calib = Calib
    mod._silhouette_points = _silhouette_points
    mod.sphere_from_silhouette = sphere_from_silhouette
    sys.modules["ao_position"] = pkg
    sys.modules["ao_position.main"] = mod


_install_ao_position()
from image_segmentation.colour import ColourCues, GMMSegmenter  # noqa: E402
from image_segmentation.main import CombinedSegmenter  # noqa: E402
from image_segmentation.preprocessing import Preprocessor  # noqa: E402
from image_segmentation.ransac import Ellipse, RansacSegmenter  # noqa: E402
from image_segmentation.tracker import AOTracker  # noqa: E402
from rotation.compare_trackers import (  # noqa: E402
    INNER,
    RANSAC_PX,
    Globe,
    KLT,
    lift,
    project,
    ransac_rotation,
    rays,
)


def _ms(t0: float) -> float:
    return 1000.0 * (time.perf_counter() - t0)


def _ellipse_ms(segmenter, mask: np.ndarray, scale: float) -> float:
    """Frame-pixel ellipse after segment(). Fitters already did this inside segment()."""
    t0 = time.perf_counter()
    ell = getattr(segmenter, "last_ellipse", None)
    if ell is None:
        ell = Ellipse.of_mask(mask)
    if ell is not None:
        Ellipse.scale(ell, 1.0 / scale)
    return _ms(t0)


def _globe(mask: np.ndarray, img: np.ndarray, calib: Calib):
    """Silhouette -> sphere centre, then the inner disc KLT needs. None if the fit fails."""
    t0 = time.perf_counter()
    sph = sphere_from_silhouette(_silhouette_points(mask, img), calib, 1.0)
    if sph is None:
        return None, _ms(t0)
    centre, alpha = sph
    c = project(np.asarray(centre, np.float64).reshape(1, 3), calib)[0]
    radius = float(calib.K[0, 0] * np.tan(float(alpha)))
    inner = np.zeros(mask.shape[:2], np.uint8)
    if np.isfinite(radius) and radius >= 2:
        cv2.circle(inner, (int(round(float(c[0]))), int(round(float(c[1])))),
                   max(1, int(INNER * radius)), 255, -1)
    gmask = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8) * 255
    globe = Globe(gmask, np.asarray(centre, np.float64), np.asarray(c, np.float64),
                  radius, cv2.bitwise_and(inner, gmask))
    return globe, _ms(t0)


def _start_klt(grey: np.ndarray, globe: Globe | None):
    t0 = time.perf_counter()
    if globe is None:
        return None, _ms(t0)
    try:
        return KLT(grey, globe), _ms(t0)
    except AttributeError:
        # goodFeaturesToTrack returns None when the inner disc has no corners.
        return None, _ms(t0)


def _omega_ms(p0, pk, g0: Globe, g1: Globe, calib: Calib, rng, n0=None) -> float:
    t0 = time.perf_counter()
    if n0 is None:
        n0 = lift(p0, g0, calib)
    nk = lift(pk, g1, calib)
    good = np.all(np.isfinite(n0), axis=1) & np.all(np.isfinite(nk), axis=1)
    if int(good.sum()) >= 3 and g0.radius_px > 1:
        dk = rays(np.nan_to_num(pk), calib)
        w = np.clip(-np.sum(np.nan_to_num(nk) * dk, axis=1), 0.05, 1.0)
        ransac_rotation(n0[good], nk[good], w[good], RANSAC_PX / g0.radius_px, rng)
    return _ms(t0)


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean_ms": float("nan"), "median_ms": float("nan"), "p95_ms": float("nan")}
    return {
        "mean_ms": float(np.mean(x)),
        "median_ms": float(np.median(x)),
        "p95_ms": float(np.percentile(x, 95)),
    }


def _summary_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    idx = np.array([r["frame_in_chunk"] for r in rows])
    steady = idx > 0

    def col(name, sel=None):
        v = np.array([r[name] for r in rows], np.float64)
        if sel is not None:
            v = v[sel]
        return v

    specs = [
        ("preprocess (640 px)", "preprocess_ms"),
        ("RANSAC segment", "ransac_ms"),
        ("Colour cues segment", "colour_ms"),
        ("GMM segment", "gmm_ms"),
        ("Combined, no GrabCut", "combined_partial_ms"),
        ("Combined segment", "combined_ms"),
        ("ellipse after RANSAC", "ellipse_ransac_ms"),
        ("ellipse after colour cues", "ellipse_colour_ms"),
        ("ellipse after GMM", "ellipse_gmm_ms"),
        ("ellipse after combined, no GrabCut", "ellipse_combined_partial_ms"),
        ("ellipse after combined", "ellipse_combined_ms"),
        ("AOTracker", "aotracker_ms"),
        ("sphere centre", "sphere_ms"),
        ("KLT", "klt_ms"),
        ("Kabsch", "kabsch_ms"),
        ("2 s KLT", "slow_klt_ms"),
        ("2 s Kabsch", "slow_kabsch_ms"),
        ("current stack", "current_ms"),
        ("full-segment stack", "full_ms"),
    ]
    out = []
    for label, key in specs:
        all_s = _stats(col(key))
        st = _stats(col(key, steady))
        mean = all_s["mean_ms"]
        out.append({
            "stage": label,
            "column": key,
            **all_s,
            "steady_median_ms": st["median_ms"],
            "steady_p95_ms": st["p95_ms"],
            "frame_budgets": mean / FRAME_MS if np.isfinite(mean) else float("nan"),
        })

    # The 2 s step is zero on most frames. Also report the frames where it actually ran.
    ran = col("slow_klt_ms") > 0
    for label, key in (("2 s KLT (each correction)", "slow_klt_ms"),
                       ("2 s Kabsch (each correction)", "slow_kabsch_ms")):
        ev = _stats(col(key, ran))
        out.append({
            "stage": label,
            "column": key,
            "mean_ms": ev["mean_ms"],
            "median_ms": ev["median_ms"],
            "p95_ms": ev["p95_ms"],
            "steady_median_ms": ev["median_ms"],
            "steady_p95_ms": ev["p95_ms"],
            "frame_budgets": (ev["mean_ms"] / FRAME_MS) if np.isfinite(ev["mean_ms"]) else float("nan"),
            "n": int(ran.sum()),
        })
    return out


def _write_summary(rows: list[dict], out: Path) -> list[dict]:
    summary = _summary_rows(rows)
    path = out / "summary.csv"
    fields = ["stage", "column", "mean_ms", "median_ms", "p95_ms",
              "steady_median_ms", "steady_p95_ms", "frame_budgets", "n"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in summary:
            w.writerow({k: row.get(k, "") for k in fields})
    return summary


def _bar_colors(n: int) -> list[str]:
    cmap = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]
    return [cmap[i % len(cmap)] for i in range(n)]


def _save_plots(rows: list[dict], summary: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The per-correction rows reuse the same column names. Keep the per-frame means.
    by = {}
    for r in summary:
        by.setdefault(r["column"], r)

    def mean(key: str) -> float:
        return float(by[key]["mean_ms"])

    # --- stack_bars: mean ms by stage, two stacks ---
    stages = [
        ("AOTracker", "aotracker_ms", "current"),
        ("Preprocess", "preprocess_ms", "full"),
        ("Combined", "combined_ms", "full"),
        ("Sphere centre", "sphere_ms", "both"),
        ("KLT", "klt_ms", "both"),
        ("Kabsch", "kabsch_ms", "both"),
        ("2 s correction", None, "both"),
    ]
    slow = mean("slow_klt_ms") + mean("slow_kabsch_ms")
    current_parts, full_parts, labels = [], [], []
    for label, key, which in stages:
        val = slow if key is None else mean(key)
        labels.append(label)
        current_parts.append(val if which in ("current", "both") else 0.0)
        full_parts.append(val if which in ("full", "both") else 0.0)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    x = np.arange(2)
    colors = _bar_colors(len(labels))
    bottom_c = np.zeros(2)
    for lab, c_val, f_val, color in zip(labels, current_parts, full_parts, colors):
        h = np.array([c_val, f_val])
        ax.bar(x, h, 0.62, bottom=bottom_c, color=color, label=lab)
        bottom_c = bottom_c + h
    ax.axhline(FRAME_MS, color="black", ls="--", lw=1, label=f"30 fps ({FRAME_MS:.1f} ms)")
    ax.set_xticks(x, ["Current stack\n(AOTracker)", "Full segment\n(Combined every frame)"])
    ax.set_ylabel("Mean milliseconds per frame")
    ax.set_title("Expected time per frame")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "stack_bars.png", dpi=120)
    plt.close(fig)

    # --- segmenters: preprocess + segment, AOTracker as measured ---
    keys = list(SEG_KEYS) + ["aotracker"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xpos = np.arange(len(keys))
    pre = mean("preprocess_ms")
    seg_h = [mean(f"{k}_ms") for k in SEG_KEYS] + [0.0]
    ao_h = [0.0] * len(SEG_KEYS) + [mean("aotracker_ms")]
    ax.bar(xpos, [pre] * len(SEG_KEYS) + [0.0], 0.7, color="#C5C5C5", label="Preprocess (640 px)")
    ax.bar(xpos, seg_h, 0.7, bottom=[pre] * len(SEG_KEYS) + [0.0], color="#4C78A8", label="segment()")
    ax.bar(xpos, ao_h, 0.7, color="#F58518", label="AOTracker (includes 480 px preprocess)")
    ax.axhline(FRAME_MS, color="black", ls="--", lw=1, label=f"30 fps ({FRAME_MS:.1f} ms)")
    ax.set_xticks(xpos, [SEG_LABELS[k] for k in keys], rotation=20, ha="right")
    ax.set_ylabel("Mean milliseconds per frame")
    ax.set_title("Segmentation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "segmenters.png", dpi=120)
    plt.close(fig)

    # --- chunks: mean stack time of each 5 s chunk ---
    chunks = sorted({int(r["chunk"]) for r in rows})
    cur, full, labels_c = [], [], []
    for c in chunks:
        sub = [r for r in rows if int(r["chunk"]) == c]
        cur.append(float(np.mean([r["current_ms"] for r in sub])))
        full.append(float(np.mean([r["full_ms"] for r in sub])))
        labels_c.append(f"{sub[0]['chunk_start_s']:.0f}s")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    xpos = np.arange(len(chunks))
    ax.bar(xpos - 0.18, cur, 0.36, color="#F58518", label="Current stack")
    ax.bar(xpos + 0.18, full, 0.36, color="#4C78A8", label="Full segment stack")
    ax.axhline(FRAME_MS, color="black", ls="--", lw=1, label=f"30 fps ({FRAME_MS:.1f} ms)")
    ax.set_xticks(xpos, labels_c)
    ax.set_xlabel("Chunk start")
    ax.set_ylabel("Mean milliseconds per frame")
    ax.set_title("Stack time by chunk")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chunks.png", dpi=120)
    plt.close(fig)


def _publish(rows: list[dict], out: Path) -> None:
    summary = _write_summary(rows, out)
    _save_plots(rows, summary, out)


def run(video: Path = VIDEO, out: Path = OUT, n_chunks: int = N_CHUNKS,
        chunk_s: float = CHUNK_S, first_s: float = FIRST_S) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_total / fps
    last_start = duration - chunk_s
    if last_start <= first_s:
        sys.exit(f"video is {duration:.1f}s, too short for {n_chunks} chunks of {chunk_s:.0f}s")
    starts = np.linspace(first_s, last_start, n_chunks)
    n_frames = int(round(chunk_s * fps))
    gap = int(round(SLOW_S * fps))
    calib = Calib(np.array([[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1.0]]))

    meta = {
        "video": str(video),
        "python": sys.executable,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": n_total,
        "focal_px": FOCAL,
        "focal_assumed": True,
        "chunk_starts_s": [float(s) for s in starts],
        "chunk_s": chunk_s,
        "frames_per_chunk": n_frames,
        "slow_gap_frames": gap,
        "frame_budget_ms": FRAME_MS,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{video.name}  {width}x{height}  {fps:.3f} fps  {duration:.1f}s", flush=True)
    print(f"{n_chunks} chunks x {n_frames} frames, starts (s): "
          + ", ".join(f"{s:.1f}" for s in starts), flush=True)
    print(f"focal length {FOCAL:.0f} px (assumed), 2 s gap = {gap} frames", flush=True)

    pre = Preprocessor(max_side=640)
    segmenters = [
        ("ransac", RansacSegmenter()),
        ("colour", ColourCues()),
        ("gmm", GMMSegmenter()),
        ("combined_partial", CombinedSegmenter(use_grabcut=False, adapt_iters=0)),
        ("combined", CombinedSegmenter()),
    ]

    frames_path = out / "frames.csv"
    fh = frames_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    writer.writeheader()
    fh.flush()

    rows: list[dict] = []
    t_run = time.perf_counter()
    try:
        for ci, start_s in enumerate(starts):
            start_frame = int(round(float(start_s) * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            tracker = AOTracker()
            klt = None
            p_ref = None
            n_ref = None
            g0 = None
            greys: list[np.ndarray] = []
            globes: list[Globe | None] = []
            print(f"\nchunk {ci + 1}/{n_chunks}  requested t={start_s:.1f}s  frame {start_frame}",
                  flush=True)
            for i in range(n_frames):
                ok, frame = cap.read()
                if not ok:
                    print(f"  short read at frame {i}", flush=True)
                    break
                if i == 0:
                    seen = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    print(f"  first decoded frame index {seen}", flush=True)
                print(f"  frame {i + 1}/{n_frames}", flush=True)
                grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                row = {k: 0.0 for k in FIELDS}
                row["chunk"] = ci
                row["chunk_start_s"] = round(float(start_s), 4)
                row["frame_in_chunk"] = i

                t0 = time.perf_counter()
                data = pre(frame)
                row["preprocess_ms"] = _ms(t0)
                for key, seg in segmenters:
                    t0 = time.perf_counter()
                    mask = seg.segment(data)
                    row[f"{key}_ms"] = _ms(t0)
                    row[f"ellipse_{key}_ms"] = _ellipse_ms(seg, mask, data.scale)

                t0 = time.perf_counter()
                ao_mask, _ao_ell = tracker.update(frame)
                row["aotracker_ms"] = _ms(t0)

                globe, row["sphere_ms"] = _globe(ao_mask, frame, calib)
                pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                row["t_s"] = round(pos / fps, 4)

                t_klt = time.perf_counter()
                if i == 0:
                    klt, row["klt_ms"] = _start_klt(grey, globe)
                    if klt is not None and globe is not None:
                        p_ref = klt.positions().copy()
                        g0 = globe
                        t0 = time.perf_counter()
                        n_ref = lift(p_ref, globe, calib)
                        row["kabsch_ms"] = _ms(t0)
                else:
                    if klt is not None:
                        klt.feed(grey)
                    row["klt_ms"] = _ms(t_klt)
                    if klt is not None and globe is not None and p_ref is not None and g0 is not None:
                        rng = np.random.default_rng(10_000 * ci + i)
                        row["kabsch_ms"] = _omega_ms(p_ref, klt.positions(), g0, globe, calib, rng, n_ref)

                greys.append(grey)
                globes.append(globe)
                if i > 0 and gap > 0 and i % gap == 0:
                    g_key = globes[i - gap]
                    t0 = time.perf_counter()
                    slow, _ = _start_klt(greys[i - gap], g_key)
                    if slow is not None and g_key is not None and globe is not None:
                        p_key = slow.positions().copy()
                        slow.feed(grey)
                        row["slow_klt_ms"] = _ms(t0)
                        rng = np.random.default_rng(50_000 + 10_000 * ci + i)
                        row["slow_kabsch_ms"] = _omega_ms(p_key, slow.positions(), g_key, globe, calib, rng)
                    else:
                        row["slow_klt_ms"] = _ms(t0)

                row["current_ms"] = (row["aotracker_ms"] + row["sphere_ms"] + row["klt_ms"]
                                     + row["kabsch_ms"] + row["slow_klt_ms"] + row["slow_kabsch_ms"])
                row["full_ms"] = (row["preprocess_ms"] + row["combined_ms"] + row["sphere_ms"]
                                  + row["klt_ms"] + row["kabsch_ms"] + row["slow_klt_ms"]
                                  + row["slow_kabsch_ms"])
                writer.writerow(row)
                rows.append(row)
                print(f"    combined {row['combined_ms']:.0f} ms  "
                      f"aotracker {row['aotracker_ms']:.0f} ms  "
                      f"klt {row['klt_ms']:.1f} ms  kabsch {row['kabsch_ms']:.1f} ms",
                      flush=True)

            fh.flush()
            _publish(rows, out)
            elapsed = time.perf_counter() - t_run
            done = ci + 1
            mean_cur = float(np.mean([r["current_ms"] for r in rows]))
            mean_full = float(np.mean([r["full_ms"] for r in rows]))
            print(f"chunk {done} done in {elapsed / done:.0f}s average  "
                  f"running mean current {mean_cur:.1f} ms/frame  "
                  f"full {mean_full:.1f} ms/frame  "
                  f"eta {(elapsed / done) * (n_chunks - done):.0f}s",
                  flush=True)
    finally:
        fh.close()
        cap.release()
    return frames_path


if __name__ == "__main__":
    run()

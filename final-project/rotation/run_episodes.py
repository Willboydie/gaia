#!/usr/bin/env python3
"""Run KLT at 2 s steps, DIS, and the direct sphere fit on 15 windows.

Five 20 s cuts (11 frames, 2 s apart) from each of the three globe videos.
One failed episode is recorded and the batch continues. After the runs, the
last frame of every episode is written to out/episodes/summary.json and
out/episodes/comparison.png.

From final-project/:

    python -m rotation.run_episodes
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEOS = ROOT.parent / "videos"
OUT = Path(__file__).resolve().parent / "out" / "episodes"
METHODS = ("klt_steps", "dis", "direct")
GAP = 2.0
N = 11

# 200 s videos, then the 125.6 s video. Windows do not overlap.
EPISODES = [
    ("arducam_20261130_150843_814.mp4", [20, 55, 90, 125, 160]),
    ("arducam_20261130_152127_422.mp4", [20, 55, 90, 125, 160]),
    ("arducam_20261130_153313_389.mp4", [2, 27, 52, 77, 102]),
]


def episode_dir(video: str, start: float) -> Path:
    return OUT / f"{Path(video).stem}_s{start:g}_g{GAP:g}"


def is_complete(path: Path) -> bool:
    metrics = path / "metrics.json"
    if not metrics.exists():
        return False
    data = json.loads(metrics.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    results = data.get("results", {})
    if meta.get("n") != N or meta.get("gap_s") != GAP:
        return False
    return all(k in results and results[k].get("rows") for k in METHODS)


def run_one(video: str, start: float) -> dict:
    dest = episode_dir(video, start)
    label = f"{Path(video).stem} @ {start:g}s"
    if is_complete(dest):
        print(f"skip {label} (already done)", flush=True)
        return {"video": video, "start_s": start, "ok": True, "skipped": True}
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "rotation.compare_trackers",
        str(VIDEOS / video),
        "--start", str(start), "--gap", str(GAP), "--n", str(N),
        "--only", ",".join(METHODS),
        "--out", str(OUT),
    ]
    print(f"run {label}", flush=True)
    log_dir = OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{Path(video).stem}_s{start:g}.log"
    with log_path.open("w", encoding="utf-8") as log:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if any(s in line for s in ("shown frame", "last frame", "wrote", "Error", "error", "ended", "sphere")):
                print(" ", line.rstrip(), flush=True)
        code = proc.wait()
    ok = code == 0 and is_complete(dest)
    if not ok:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        print(f"FAILED {label} (exit {code})", flush=True)
        return {"video": video, "start_s": start, "ok": False, "exit": code, "log": str(log_path), "tail": tail}
    print(f"done {label}", flush=True)
    return {"video": video, "start_s": start, "ok": True, "skipped": False}


def last_row(method: dict) -> dict:
    row = method["rows"][-1]
    return {
        "alive": row.get("alive"),
        "total": row.get("total"),
        "inlier_ratio": row.get("inlier_ratio"),
        "ncc": row.get("ncc"),
        "ncc_zero_motion": row.get("ncc_zero_motion"),
        "omega_deg_s": row.get("omega_deg_s"),
        "median_res_px": row.get("median_res_px"),
        "ms_per_frame": method.get("ms_per_frame"),
        "t": row.get("t"),
    }


def aggregate(runs: list[dict]) -> dict:
    episodes = []
    for video, starts in EPISODES:
        for start in starts:
            dest = episode_dir(video, start)
            run = next(r for r in runs if r["video"] == video and r["start_s"] == start)
            entry = {"video": video, "start_s": start, "ok": bool(run.get("ok")), "dir": dest.name}
            if not run.get("ok"):
                entry["error"] = run.get("tail") or f"exit {run.get('exit')}"
                episodes.append(entry)
                continue
            data = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
            entry["methods"] = {k: last_row(data["results"][k]) for k in METHODS}
            episodes.append(entry)
    summary = {"gap_s": GAP, "n": N, "span_s": (N - 1) * GAP, "methods": list(METHODS), "episodes": episodes}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    save_comparison(summary, OUT / "comparison.png")
    print(f"wrote {OUT / 'summary.json'}", flush=True)
    return summary


def save_comparison(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [e for e in summary["episodes"] if e.get("ok")]
    labels = [f"{Path(e['video']).stem.split('_')[2]}\n@{e['start_s']:g}s" for e in ok]
    x = list(range(len(ok)))
    names = {"klt_steps": "KLT, 2 s steps", "dis": "DIS dense flow", "direct": "Direct sphere fit"}
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    for key in METHODS:
        ncc = [e["methods"][key]["ncc"] for e in ok]
        omega = [e["methods"][key]["omega_deg_s"] for e in ok]
        axs[0].plot(x, ncc, marker="o", ms=4, label=names[key])
        axs[1].plot(x, omega, marker="o", ms=4, label=names[key])
    axs[0].set(title="Appearance match at t = +20 s", ylabel="mean NCC vs frame 1", ylim=(0, 1.05))
    axs[1].set(title="Rotation rate at t = +20 s", ylabel="deg / s")
    for a in axs:
        a.set_xticks(x, labels, fontsize=8)
        a.grid(alpha=0.3)
        a.set_xlabel("episode (video @ start)")
    axs[0].legend(loc="lower left", fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    runs = []
    flat = [(v, s) for v, starts in EPISODES for s in starts]
    for i, (video, start) in enumerate(flat, 1):
        print(f"[{i}/{len(flat)}]", flush=True)
        runs.append(run_one(video, start))
    summary = aggregate(runs)
    failed = [e for e in summary["episodes"] if not e.get("ok")]
    print(f"{len(summary['episodes']) - len(failed)} ok, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

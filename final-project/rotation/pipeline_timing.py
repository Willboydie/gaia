"""Appendix E (tab:t3-timing): processing time per frame of each pipeline component.

Run from final-project/:

    python -m rotation.pipeline_timing run      # one full turn of each recording (~12 min, keep the machine idle)
    python -m rotation.pipeline_timing table    # summary.json and pipeline_timing_table.tex from the logs

`run` runs lookback.run unchanged over one turn of each recording, with its clock replaced by one that also
records which line of lookback.py read it. The component boundaries are lookback's own timing points
(t0, t1, t2, t_klt, t_kabsch, t_replace, t_end), found in its source, so they survive edits to the file.
Frame k's total is the time from its t0 to frame k+1's t0; "other" is what the components leave of that
(greyscale conversion, taking the frame from the decoder thread, storing results). Decoding runs on its own
thread and is timed separately.

Writes out/robustness/timing/<video>_log.npz, summary.json and out/lookback/pipeline_timing_table.tex.
Absolute times depend on the machine; the report's were on a 12th Gen Intel Core i7-12850HX.
"""
from __future__ import annotations

import inspect
import json
import sys
import time as _time
from pathlib import Path

import numpy as np

import rotation.lookback as L

HERE = Path(__file__).resolve().parent
TIMING = HERE / "out" / "robustness" / "timing"
LOOK = HERE / "out" / "lookback"
VIDEOS = HERE.parent.parent / "videos"
RECORDINGS = {"full_rotation": 464.766, "orange_floor6_full": 425.367}   # true periods (s)
ROWS = [("segment", "Segmentation and ellipse tracking"), ("disc", "Sphere fit and inner disc"),
        ("klt", "KLT, 2\\,s lookback"), ("kabsch", "Kabsch fit and axis projection"),
        ("replace", "Replacing lost points"), ("rest", "Other (greyscale, hand-over, storage)")]


def timing_lines() -> dict:
    """Line numbers in lookback.py of the timing points used by the table."""
    src, first = inspect.getsourcelines(L)
    found = {}
    for i, s in enumerate(src, start=first if first else 1):
        s = s.strip()
        for name in ("t0", "t1", "t2", "t_klt", "t_kabsch", "t_replace", "t_end"):
            if s == f"{name} = time.perf_counter()":
                found.setdefault(name, []).append(i)
    # t_replace is set twice: on the first frame and, the one used here, after Kabsch on later frames.
    lines = {k: v[0] for k, v in found.items()}
    lines["t_replace"] = [n for n in found["t_replace"] if n > lines["t_kabsch"]][0]
    return lines


def run(limit: int | None = None) -> None:
    TIMING.mkdir(parents=True, exist_ok=True)
    for v, per in RECORDINGS.items():
        log, dec = [], []

        class Clock:
            @staticmethod
            def perf_counter():
                x = _time.perf_counter()
                log.append((sys._getframe(1).f_lineno, x))
                return x

        L.time = Clock
        L.OUT = TIMING / v

        def decode(cap, q, limit):
            n = 0
            while limit is None or n < limit:
                a = _time.perf_counter()
                ok, im = cap.read()
                dec.append(_time.perf_counter() - a)
                if not ok:
                    break
                q.put(im)
                n += 1
            q.put(None)
            cap.release()

        L._decode = decode
        a = _time.perf_counter()
        L.run(limit=limit, video=VIDEOS / f"{v}.mp4", period_s=per)
        wall = _time.perf_counter() - a
        np.savez(TIMING / f"{v}_log.npz", line=[n for n, _ in log], t=[x for _, x in log], dec=dec, wall=wall,
                 timing_lines=json.dumps(timing_lines()))
        print("wall", v, round(wall, 1), "s", flush=True)
    L.time = _time


def table() -> dict:
    R = {}
    for v in RECORDINGS:
        z = np.load(TIMING / f"{v}_log.npz")
        lines = json.loads(str(z["timing_lines"])) if "timing_lines" in z else \
            dict(t0=466, t1=468, t2=473, t_klt=486, t_kabsch=517, t_replace=551, t_end=572)  # logs made before
        ln, t = z["line"], z["t"]
        i, e = np.flatnonzero(ln == lines["t0"]), np.flatnonzero(ln == lines["t_end"])
        assert len(i) == len(e)
        n = len(i)

        def at(name, frames):
            return np.array([t[a:b + 1][ln[a:b + 1] == lines[name]][-1] for a, b in zip(i[frames], e[frames])])
        allf, later = slice(None), slice(1, None)
        T0, T1, T2, K0 = at("t0", allf), at("t1", allf), at("t2", allf), at("t_klt", allf)
        K1, KE, E = at("t_kabsch", later), at("t_replace", later), t[e]
        P = {"segment": (T1 - T0)[1:], "disc": (T2 - T1)[1:], "klt": K1 - K0[1:], "kabsch": KE - K1,
             "replace": E[1:] - KE}
        period = np.diff(T0)                       # frame k's t0 to frame k+1's t0
        body = sum(P.values())
        rest = period[1:] - body[:-1]
        stats = lambda x: (1e3 * x.mean(), 1e3 * np.median(x), 1e3 * np.percentile(x, 95))
        r = {k: stats(x) for k, x in P.items()}
        r["rest"] = stats(rest)
        r["total"] = stats(period[1:])
        r["decode"] = stats(z["dec"][:n])
        R[v] = dict(frames=n, wall=float(z["wall"]), ms=r)
        print(v, n, "frames")
        for k, x in r.items():
            print(f"  {k:8s} mean {x[0]:6.2f} median {x[1]:6.2f} p95 {x[2]:6.2f} ms")
    (TIMING / "summary.json").write_text(json.dumps(R), encoding="utf-8")

    V = list(RECORDINGS)
    cell = lambda k: " & ".join(f"{R[v]['ms'][k][0]:.2f} & {100 * R[v]['ms'][k][0] / R[v]['ms']['total'][0]:.1f}"
                                for v in V)
    tot = " & ".join(r"\textbf{%.2f} & \textbf{100.0}" % R[v]["ms"]["total"][0] for v in V)
    dec = sum(R[v]["ms"]["decode"][0] for v in V) / 2
    tex = "\n".join([
        r"% Needs \usepackage{booktabs}. Generated by rotation/pipeline_timing.py",
        f"% Decoding (separate thread, not in the total): {dec:.1f} ms per frame. Frames: "
        + ", ".join(f"{R[v]['frames']}" for v in V),
        r"\begin{tabular}{lrrrr}",
        r"  \toprule",
        r"  & \multicolumn{2}{c}{Recording A} & \multicolumn{2}{c}{Recording B} \\",
        r"  \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"  Component & Mean (ms) & Share (\%) & Mean (ms) & Share (\%) \\",
        r"  \midrule",
        *[f"  {name} & {cell(k)} \\\\" for k, name in ROWS],
        r"  \midrule",
        f"  \\textbf{{Full pipeline}} & {tot} \\\\",
        r"  \bottomrule",
        r"\end{tabular}",
    ]) + "\n"
    (LOOK / "pipeline_timing_table.tex").write_text(tex, encoding="utf-8")
    print(tex)
    return R


if __name__ == "__main__":
    args = sys.argv[1:] or ["table"]
    lim = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    if "run" in args:
        run(lim)
    if "table" in args or "run" in args:
        table()

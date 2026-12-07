"""Task 1d: parameter search for the COMBINED method only, then its final evaluation.

    python tests/report_tests.py                                  # the full run
    python tests/report_tests.py --n 5 --no-apply                 # quick check first
    python tests/report_tests.py --illustrate my_photo.jpg ...    # + default-vs-best panels
    python tests/report_tests.py --from results/run_<...> --illustrate my_photo.jpg
                                  # later: only add panels for new images to an existing run

Steps (all output in --out, default results/run_<date-time>/):
  2_param_search/   param_search.py over --x / --y (default scale x gmm_t, the two 1c
                    parameters); if the best value is on the edge of the grid, that axis
                    is widened and searched again (2_param_search_ext1/, ...), up to
                    --max-extend times; the last one covers the whole range searched
  3_final/          bulk_eval.py, combined method only, with the optimised parameters
                    (passed with --set; your source files are NOT edited)
  1_baseline/       ONLY with --baseline: bulk_eval.py first, hand-picked parameters
  report.txt        best parameters, how they were found, baseline vs final
  best_params.json  the optimised parameters
Finally (full runs only, i.e. no --n) the optimised parameters are written to
image_segmentation/params.json, so segment() and the tracker use them from then on.
--no-apply skips that; --apply forces it after an --n run. Delete params.json to undo.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMN = {"j": "j", "iou": "mean_iou", "dice": "mean_dice"}
LOWER = {"scale": 0.1, "band": 0.005, "gmm_t": 0.0}   # values these parameters cannot go below
UPPER = {"gmm_t": 1.0}                                 # ... or above
T0 = time.perf_counter()


def elapsed():
    return str(timedelta(seconds=int(time.perf_counter() - T0)))


def run(script, args, step):
    cmd = [sys.executable, str(HERE / script), *map(str, args)]
    print(f"\n{'=' * 78}\n{step}  (total {elapsed()})\n$ {' '.join(cmd)}\n{'=' * 78}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(f"{script} failed (exit {r.returncode})")


def parse(spec):
    """'scale=0.85:1.15:7' -> ('scale', lo, hi, n); comma lists -> ('name', None, None, list)."""
    name, _, vals = spec.partition("=")
    if ":" in vals:
        lo, hi, n = vals.split(":")
        return name, float(lo), float(hi), int(n)
    return name, None, None, [float(v) for v in vals.split(",")]


def fmt(axis):
    name, lo, hi, n = axis
    return f"{name}={lo:g}:{hi:g}:{n}" if lo is not None else f"{name}=" + ",".join(f"{v:g}" for v in n)


def read_grid(path, metric):
    """-> (x name, y name, {(x, y): metric}, sorted xs, sorted ys)"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    xn, yn = list(rows[0])[:2]
    vals = {(float(r[xn]), float(r[yn])): float(r[COLUMN[metric]]) for r in rows}
    return xn, yn, vals, sorted({k[0] for k in vals}), sorted({k[1] for k in vals})


def extend(axis, best, values):
    """Widen a lo:hi:n axis by half its range on the side where the best value sits
    (same spacing, so the new heatmap still contains the old one). -> axis or None."""
    name, lo, hi, n = axis
    if lo is None or n < 2:
        return None
    step = (hi - lo) / (n - 1)
    extra = max(1, (n - 1) // 2)
    if best >= hi - 1e-9:
        ceil = UPPER.get(name, float("inf"))
        k = min(extra, int((ceil - hi) / step + 1e-9))
        return (name, lo, hi + k * step, n + k) if k > 0 else None
    if best <= lo + 1e-9:
        floor = LOWER.get(name, -float("inf"))
        k = min(extra, int((lo - floor) / step + 1e-9))
        return (name, lo - k * step, hi, n + k) if k > 0 else None
    return None


def summary_rows(path, method="combined"):
    """The combined rows of a bulk_eval summary.txt (+ its ROC line)."""
    lines = Path(path).read_text().splitlines()
    head = next((ln for ln in lines if ln.startswith("method ")), "")
    rows = [ln for ln in lines if ln.split()[:1] == [method]]
    return head, rows


def illustrate_only(run_dir, images):
    """Default vs optimised panels for new images, using a finished run's best_params.json."""
    sys.path.insert(0, str(HERE))
    from bulk_eval import PARAMS  # noqa: E402
    from param_search import gt_for, illustrate  # noqa: E402
    from image_segmentation.main import CombinedSegmenter  # noqa: E402
    if not images:
        sys.exit("give the images with --illustrate")
    best = json.loads((run_dir / "best_params.json").read_text())["params"]
    seg = CombinedSegmenter()
    default = {k: float(PARAMS[k][1][0](seg)) for k in best}
    dirs = sorted(run_dir.glob("2_param_search*"), key=lambda d: (len(d.name), d.name))
    out = (dirs[-1] if dirs else run_dir) / "illustrate"
    for p in images:
        print(f"illustrating {p}")
        illustrate(Path(p), [("default", default), ("best", best)], out, gt_for(Path(p)))
    print(f"saved to {out}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--illustrate", nargs="*", default=[],
                    help="your captured image + a test-set image (default vs optimised panels)")
    ap.add_argument("--x", default="scale=0.85:1.15:7", help="first searched parameter")
    ap.add_argument("--y", default="gmm_t=0.2:0.8:7", help="second searched parameter")
    ap.add_argument("--metric", choices=list(COLUMN), default="j")
    ap.add_argument("--max-extend", type=int, default=2, help="max grid widenings if best is on an edge")
    ap.add_argument("--methods", nargs="+", default=["combined"],
                    help="methods evaluated in the baseline / final steps (default: combined)")
    ap.add_argument("--dataset", default="dataset/Dataset_25")
    ap.add_argument("--n", type=int, default=0, help="random n images per difficulty (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", action="store_true",
                    help="also evaluate with the hand-picked parameters first (off by default)")
    ap.add_argument("--apply", action="store_true", help="write params.json even after an --n run")
    ap.add_argument("--no-apply", action="store_true", help="do not write image_segmentation/params.json")
    ap.add_argument("--from", dest="from_run", default="",
                    help="existing run folder: only make --illustrate panels with its best_params.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.from_run:                                   # illustrate-only mode
        illustrate_only(Path(a.from_run), a.illustrate)
        return

    out = Path(a.out or f"results/run_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    common = ["--dataset", a.dataset, "--n", a.n, "--seed", a.seed]

    # 1. baseline -----------------------------------------------------------
    if a.baseline:
        run("bulk_eval.py", ["--methods", *a.methods, *common, "--out", out / "1_baseline"],
            f"BASELINE  {' '.join(a.methods)}, hand-picked parameters")

    # 2. parameter search (+ shift the grid while the best is on an edge) ---
    ax_x, ax_y = parse(a.x), parse(a.y)
    history = []
    for k in range(a.max_extend + 1):
        d = out / ("2_param_search" + (f"_ext{k}" if k else ""))
        run("param_search.py", ["--x", fmt(ax_x), "--y", fmt(ax_y), "--metric", a.metric,
                                *common, "--out", d, "--illustrate", *a.illustrate],
            f"STEP 1/2  parameter search (combined method){f' (extension {k})' if k else ''}: {fmt(ax_x)}  x  {fmt(ax_y)}")
        xn, yn, vals, xs, ys = read_grid(d / "grid.csv", a.metric)
        (bx, by), score = max(vals.items(), key=lambda kv: kv[1])
        history.append((d.name, fmt(ax_x), fmt(ax_y), bx, by, score))
        new_x, new_y = extend(ax_x, bx, xs), extend(ax_y, by, ys)
        if not (new_x or new_y) or k == a.max_extend:
            break
        print(f"\nbest ({xn}={bx:g}, {yn}={by:g}) is on the grid edge -> widening the grid")
        ax_x, ax_y = new_x or ax_x, new_y or ax_y
    best = {xn: bx, yn: by}
    print(f"\noptimised: {xn}={bx:g}, {yn}={by:g} ({a.metric} = {score:.4f})")

    # 3. final data collection with the optimised parameters ---------------
    run("bulk_eval.py", ["--methods", *a.methods, *common, "--out", out / "3_final",
                         "--set", *[f"{k}={v:g}" for k, v in best.items()]],
        f"STEP 2/2  final evaluation: {' '.join(a.methods)} with {xn}={bx:g}, {yn}={by:g}")

    # apply + report ---------------------------------------------------------
    info = {"metric": a.metric, "score": score, "params": best, "run": str(out)}
    (out / "best_params.json").write_text(json.dumps(info, indent=2) + "\n")
    lib_file = HERE.parent / "image_segmentation" / "params.json"
    if (a.n == 0 or a.apply) and not a.no_apply:
        lib_file.write_text(json.dumps(info, indent=2) + "\n")
        applied = [f"written to {lib_file.relative_to(HERE.parent)}: segment() and the tracker "
                   "now use these (delete the file to undo)"]
    else:
        applied = [f"NOT applied (--n run or --no-apply). To apply: copy best_params.json to "
                   f"{lib_file.relative_to(HERE.parent)}"]

    lines = [f"metric: {a.metric}  (best = maximum over the grid)", "", "searches:"]
    lines += [f"  {n:24s} {x}  x  {y}  -> best {xn}={bx_:g}, {yn}={by_:g} ({s:.4f})"
              for n, x, y, bx_, by_, s in history]
    lines += ["", f"OPTIMISED: {xn}={bx:g}, {yn}={by:g}"] + [f"  {e}" for e in applied]
    for name in ("1_baseline", "3_final"):
        p = out / name / "summary.txt"
        if p.exists():
            head, rows = summary_rows(p)
            lines += ["", f"{name}: combined", "  " + head] + ["  " + r for r in rows]
    lines += ["", "figures for the report (1d):",
              f"  {history[-1][0]}/heatmap_{a.metric}.png, surface_{a.metric}.png, "
              "heatmaps_all.png, summary.txt, illustrate/",
              "  final results with the optimised parameters: 3_final/",
              "", f"total time {elapsed()}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print(f"\n{'=' * 78}\n{text}\n\nall saved to {out}/")


if __name__ == "__main__":
    main()
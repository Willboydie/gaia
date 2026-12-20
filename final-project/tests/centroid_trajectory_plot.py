from pathlib import Path
import sys
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from centroid_trajectory_height.main import centroid_trajectory

video = PROJECT_ROOT.parent / "photos" / "2b tradjectory.mp4"
output = PROJECT_ROOT / "results" / "centroid_trajectory.png"
output_xy = PROJECT_ROOT / "results" / "centroid_xy_time.png"
times, centroids = centroid_trajectory(video)

detected = np.isfinite(centroids).all(axis=1)
if not detected.any():
    raise ValueError(f"No centroid detected in {video}")

centroids = centroids - centroids[np.flatnonzero(detected)[0]]
window_frames = max(1, round(5 / np.median(np.diff(times))))
if window_frames % 2 == 0:
    window_frames += 1
kernel = np.ones(window_frames)
for axis in range(2):
    values = centroids[:, axis]
    valid = np.isfinite(values)
    count = np.convolve(valid.astype(float), kernel, mode="same")
    total = np.convolve(np.where(valid, values, 0), kernel, mode="same")
    centroids[:, axis] = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)

fig, ax = plt.subplots(figsize=(12, 8))
ax.plot(times, centroids, label=["x", "y"])
ax.set_title("Displacement of Mean Centroid Position vs Time", fontsize=28)
ax.set_xlabel("Time (s)", fontsize=22)
ax.set_ylabel("Position (px)", fontsize=22)
ax.tick_params(labelsize=18)
ax.legend(fontsize=18)
fig.tight_layout()
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output)

fig_xy, ax_xy = plt.subplots(figsize=(12, 8))
segments = np.stack((centroids[:-1], centroids[1:]), axis=1)
valid_segments = np.isfinite(segments).all(axis=(1, 2))
line = LineCollection(segments[valid_segments], cmap="RdBu", linewidth=1.5)
line.set_array(((times[:-1] + times[1:]) / 2)[valid_segments])
ax_xy.add_collection(line)
ax_xy.autoscale()
ax_xy.set_title("Displacement of Mean Centroid Position vs Time", fontsize=28)
ax_xy.set_xlabel("X position (px)", fontsize=22)
ax_xy.set_ylabel("Y position (px)", fontsize=22)
ax_xy.tick_params(labelsize=18)
colorbar = fig_xy.colorbar(line, ax=ax_xy)
colorbar.set_label("Time (s)", fontsize=22)
colorbar.ax.tick_params(labelsize=18)
fig_xy.tight_layout()
fig_xy.savefig(output_xy)
plt.show()

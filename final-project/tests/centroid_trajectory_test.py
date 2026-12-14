from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from task2.main import centroid_trajectory

video = PROJECT_ROOT.parent / "videos" / "tradjectory.mp4"
output = PROJECT_ROOT / "results" / "centroid_trajectory.png"
times, centroids = centroid_trajectory(video)

detected = np.isfinite(centroids).all(axis=1)
if not detected.any():
    raise ValueError(f"No centroid detected in {video}")

centroids = centroids - centroids[np.flatnonzero(detected)[0]]
plt.plot(times, centroids[:, 0], label="x")
plt.plot(times, centroids[:, 1], label="y")
plt.title("Centroid Position vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Centroid Position (px)")
plt.legend()
plt.tight_layout()
output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output)

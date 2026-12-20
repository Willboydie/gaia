from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from centroid_trajectory_height.main import centroid_trajectory, tradjectory_stats

video = Path(__file__).resolve().parents[2] / "videos" / "tradjectory.mp4"
start_time, end_time = 150, 300
trajectory = centroid_trajectory(video)
stats = tradjectory_stats(trajectory, start_time, end_time)

for axis in ("x", "y"):
    print(
        f"{axis}: amplitude={stats[f'{axis}_amplitude_px']:.2f} px, "
        f"frequency={stats[f'{axis}_frequency_hz']:.3f} Hz"
    )

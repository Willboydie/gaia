import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Add source to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Import functions from module
from centroid_trajectory_height.main import fit_ellipse, moments_centroid

# Load mask
mask = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)

# Raise error if mask not found
if mask is None:
    raise FileNotFoundError(sys.argv[1])

# Find centroid
x_moments, y_moments = moments_centroid(mask)
ellipse = fit_ellipse(mask)
x_ellipse, y_ellipse = ellipse[0]

# Plot
# Mask
image = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
# Draw ellipse
cv2.ellipse(image, ellipse, (0, 255, 0), 8)
fig, ax = plt.subplots(figsize=(12, 7.5))
ax.imshow(image)
# Centroid Marker
ax.scatter(x_moments, y_moments, color="red", marker="x", s=250, linewidths=4)
ax.scatter(x_ellipse, y_ellipse, color="blue", marker="x", s=250, linewidths=4)
# Centroid location annotation
label_style = {"transform": ax.transAxes, "va": "top", "ha": "right", "fontsize": 36,
               "bbox": {"facecolor": "white", "alpha": 0.8, "edgecolor": "none"}}
ax.text(0.94, 0.98, f"Moments: ({x_moments:.0f}, {y_moments:.0f})",
        color="red", **label_style)
ax.text(0.94, 0.84, f"Ellipse: ({x_ellipse:.0f}, {y_ellipse:.0f})",
        color="blue", **label_style)
# Title
image_name = Path(sys.argv[1]).name
ax.set_title(f"Mask {image_name}", fontsize=42)
# X and Y labels
ax.set_xlabel(f"{mask.shape[1]} px", fontsize=32)
ax.set_ylabel(f"{mask.shape[0]} px", fontsize=32)
# Remove axes
ax.set_xticks([])
ax.set_yticks([])
# Save plot
fig.tight_layout(pad=0.5)
output_dir = PROJECT_ROOT / "results"
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / f"centroid_plot_{image_name}", bbox_inches="tight", pad_inches=0.05)

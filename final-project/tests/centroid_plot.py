import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Add source to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
plt.imshow(image)
# Centroid Marker
plt.scatter(x_moments, y_moments, color="red", marker="x")
plt.scatter(x_ellipse, y_ellipse, color="blue", marker="x")
# Centroid location annotation
plt.annotate(f"Moments: ({x_moments:.0f}, {y_moments:.0f})",
             (x_moments, y_moments), xytext=(5, -15),
             textcoords="offset points", color="red", fontsize=18)
plt.annotate(f"Ellipse: ({x_ellipse:.0f}, {y_ellipse:.0f})",
             (x_ellipse, y_ellipse), xytext=(5, 15),
             textcoords="offset points", color="blue", fontsize=18)
# Title
image_name = Path(sys.argv[1]).name
plt.title(f"Mask {image_name}", fontsize=18)
# X and Y labels
plt.xlabel(f"{mask.shape[1]} px", fontsize=18)
plt.ylabel(f"{mask.shape[0]} px", fontsize=18)
# Remove axes
axes = plt.gca()
axes.set_xticks([])
axes.set_yticks([])
# Save plot
plt.tight_layout(pad=0.5)
plt.savefig(f"results/centroid_plot_{image_name}", bbox_inches="tight", pad_inches=0.05)

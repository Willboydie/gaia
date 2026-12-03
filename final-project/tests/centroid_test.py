import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Add source to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Import functions from module
from task2.main import mean_centroid

# Load mask
mask = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)

# Raise error if mask not found
if mask is None:
    raise FileNotFoundError(sys.argv[1])

# Find centroid
x, y = mean_centroid(mask)

# Plot
# Mask
plt.imshow(mask, cmap="gray")
# Centroid Marker
plt.scatter(x, y, color="red", marker="x")
# Centroid Location
plt.annotate(f"({x:.0f}, {y:.0f})", (x, y), xytext=(5, 5),
             textcoords="offset points", color="red")
# Title
plt.title(f"Mask {Path(sys.argv[1]).name}")
# X and Y labels
plt.xlabel(f"{mask.shape[1]} px")
plt.ylabel(f"{mask.shape[0]} px")
# Remove axes
axes = plt.gca()
axes.set_xticks([])
axes.set_yticks([])
# Save plot
plt.savefig("results/centroid_plot.png")

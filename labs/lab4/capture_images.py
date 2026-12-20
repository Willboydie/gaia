"""
Live Arducam (USB/UVC) feed for capturing a COLMAP dataset.

Shows the camera feed and saves a full-resolution photo each time you press
SPACE. Photos go straight into the dataset folder, so demo_colmap.py can use
them with option 3.

Controls:
    SPACE  – take a photo
    l      – toggle exposure lock (keeps brightness the same between photos)
    q/ESC  – quit

Usage:
    python capture_images.py                         # saves to example/MyDataset/images
    python capture_images.py --dataset Statue        # saves to example/Statue/images
    python capture_images.py --camera 2 --width 1920 --height 1080

The Arducam is found automatically by name (the laptop's built-in webcam is
skipped). Use --camera to choose a device by hand if detection picks the wrong one.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2


# ---------------------------------------------------------------------------
# Capture settings – edit these
# ---------------------------------------------------------------------------

DATASET_ROOT = Path("example")
DEFAULT_DATASET_NAME = "MyDataset"
CAMERA_NAME_KEYWORDS = ["arducam", "usb camera", "uvc"]         # names that mean the Arducam
WEBCAM_NAME_KEYWORDS = ["integrated", "webcam", "hd camera", "ir camera"]  # built-in laptop cameras

# Ask for a high resolution; the camera falls back to the nearest one it supports
REQUESTED_WIDTH = 2592
REQUESTED_HEIGHT = 1944

MAX_IMAGES = 30            # lab limit: fewer than 30 images
PREVIEW_MAX_WIDTH = 1280   # preview window is scaled down to fit; saved photos are not
JPEG_QUALITY = 95
ROTATE_180 = True          # the Arducam is mounted upside down – flip the feed and saved photos


def find_arducam_index():
    """
    Finds the Arducam's /dev/video index by reading device names (Linux only).

    Returns:
        camera index, or None if no matching camera was found
    """
    # Each camera appears as /sys/class/video4linux/videoN/name
    video_devices = sorted(
        Path("/sys/class/video4linux").glob("video*"),
        key=lambda device: int(device.name.replace("video", "")),
    )
    print("Cameras found:")
    usb_candidates = []
    for device in video_devices:
        device_name = (device / "name").read_text().strip()
        device_index = int(device.name.replace("video", ""))
        print(f"  /dev/video{device_index}: {device_name}")

        # Skip the laptop's built-in webcam
        lower_name = device_name.lower()
        if any(keyword in lower_name for keyword in WEBCAM_NAME_KEYWORDS):
            continue

        # Prefer devices named like the Arducam, otherwise any other camera
        is_named_arducam = any(keyword in lower_name for keyword in CAMERA_NAME_KEYWORDS)
        usb_candidates.append((not is_named_arducam, device_index))

    # Each USB camera usually has two /dev/video entries – the lowest-numbered one is the image stream
    if not usb_candidates:
        return None
    return min(usb_candidates)[1]


def open_camera(camera_index, width, height):
    """
    Opens the camera and requests a resolution.

    Args:
        camera_index: OpenCV camera index (0 is usually the first camera)
        width: requested frame width in pixels
        height: requested frame height in pixels

    Returns:
        opened cv2.VideoCapture
    """
    # Use V4L2 on Linux (more reliable resolution/exposure control)
    camera = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index} – try --camera 1 or 2")

    # MJPG lets USB cameras send high resolutions without dropping to a tiny size
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Report the resolution the camera actually gave us
    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {camera_index} opened at {actual_width}x{actual_height}")
    if (actual_width, actual_height) != (width, height):
        print(f"  (requested {width}x{height} – this is the closest the camera supports)")
    return camera


def set_exposure_lock(camera, locked):
    """
    Locks or unlocks auto exposure so brightness stays constant between photos.

    Args:
        camera: opened cv2.VideoCapture
        locked: True to lock the current exposure, False for auto exposure
    """
    # V4L2 convention: 1 = manual exposure, 3 = auto exposure (not every camera supports this)
    if locked:
        current_exposure = camera.get(cv2.CAP_PROP_EXPOSURE)
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        camera.set(cv2.CAP_PROP_EXPOSURE, current_exposure)
    else:
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)


def draw_overlay(preview_frame, num_saved, exposure_locked, flash_until):
    """
    Draws the status text onto the preview (never onto saved photos).

    Args:
        preview_frame: scaled-down frame shown in the window
        num_saved: number of photos saved so far
        exposure_locked: whether exposure lock is on
        flash_until: time until which to show the "Saved" message
    """
    # Photo counter, red once the lab limit is reached
    counter_colour = (0, 0, 255) if num_saved >= MAX_IMAGES else (0, 255, 0)
    cv2.putText(preview_frame, f"Photos: {num_saved}/{MAX_IMAGES - 1}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, counter_colour, 2)

    # Exposure state and controls
    exposure_text = "Exposure: LOCKED" if exposure_locked else "Exposure: auto"
    cv2.putText(preview_frame, exposure_text, (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(preview_frame, "SPACE photo | l lock exposure | q quit",
                (15, preview_frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Brief confirmation after each photo
    if time.time() < flash_until:
        cv2.putText(preview_frame, "Saved", (preview_frame.shape[1] - 140, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)


def main():
    # Parse command-line options
    parser = argparse.ArgumentParser(description="Arducam live feed and photo capture")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME, help="dataset folder name under example/")
    parser.add_argument("--camera", type=int, default=None, help="device index (default: auto-detect the Arducam)")
    parser.add_argument("--width", type=int, default=REQUESTED_WIDTH)
    parser.add_argument("--height", type=int, default=REQUESTED_HEIGHT)
    args = parser.parse_args()

    # Create the dataset's images folder and count photos already in it
    output_dir = DATASET_ROOT / args.dataset / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    num_saved = len(list(output_dir.glob("*.jpg")))
    print(f"Saving to {output_dir} ({num_saved} photos already there)")

    # Find the Arducam unless a device was given
    camera_index = args.camera
    if camera_index is None:
        camera_index = find_arducam_index()
        if camera_index is None:
            raise RuntimeError("No USB camera found (only the built-in webcam) – is the Arducam plugged in?")
    camera = open_camera(camera_index, args.width, args.height)
    exposure_locked = False
    flash_until = 0.0

    # Live loop: read, preview, handle key presses
    while True:
        frame_ok, frame = camera.read()
        if not frame_ok:
            print("Lost camera feed")
            break

        # Rotate before previewing so the saved photo matches what you see
        if ROTATE_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Scale the preview down to fit the screen
        preview_scale = min(1.0, PREVIEW_MAX_WIDTH / frame.shape[1])
        preview_frame = cv2.resize(frame, None, fx=preview_scale, fy=preview_scale)
        draw_overlay(preview_frame, num_saved, exposure_locked, flash_until)
        cv2.imshow("Arducam capture", preview_frame)

        key = cv2.waitKey(1) & 0xFF

        # SPACE: save the full-resolution frame (no overlay)
        if key == ord(" "):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            image_path = output_dir / f"img_{num_saved:02d}_{timestamp}.jpg"
            cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            num_saved += 1
            flash_until = time.time() + 0.5
            print(f"Saved {image_path}")
            if num_saved >= MAX_IMAGES:
                print(f"Warning: {num_saved} photos – the lab asks for fewer than {MAX_IMAGES}")

        # l: toggle exposure lock
        elif key == ord("l"):
            exposure_locked = not exposure_locked
            set_exposure_lock(camera, exposure_locked)
            print(f"Exposure {'locked' if exposure_locked else 'auto'}")

        # q or ESC: quit
        elif key in (ord("q"), 27):
            break

    camera.release()
    cv2.destroyAllWindows()
    print(f"Done – {num_saved} photos in {output_dir}")


if __name__ == "__main__":
    main()
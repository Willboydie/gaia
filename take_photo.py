#!/usr/bin/env python3
"""Capture from the Arducam OV9782.

Photos are saved at 640x480 to photos/. The camera stays open for the whole
run, so the pause between shots can be short. Video is saved at 1280x800 to
videos/ as an MP4.

Examples:
    python take_photo.py
    python take_photo.py -stereo
    python take_photo.py -shots 4 -interval 100
    python take_photo.py -exposure 10
    python take_photo.py -stereo -exposure 10
    python take_photo.py -video 5
    python take_photo.py -video 5 -fps 60
<<<<<<< HEAD
    python take_photo.py -exposure -6
=======
    python take_photo.py -video 5 -exposure 10
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941
"""

from __future__ import annotations

import argparse
import ctypes
<<<<<<< HEAD
=======
from contextlib import ExitStack, contextmanager
import math
import os
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Generator

CAMERA_NAME = "Arducam OV9782 USB Camera"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 800
PHOTO_WIDTH = 640
PHOTO_HEIGHT = 480
# Drop the first frames so the saved shot is not the one from stream startup.
WARMUP_FRAMES = 8
PHOTOS_DIR = Path(__file__).resolve().parent / "photos"
VIDEOS_DIR = Path(__file__).resolve().parent / "videos"
OPEN_TIMEOUT_S = 8.0
FRAME_TIMEOUT_S = 5.0
MIN_FPS = 15
MAX_FPS = 100
<<<<<<< HEAD
# DirectShow exposure is log2 seconds. Measured range on this Arducam.
EXPOSURE_MIN = -13
EXPOSURE_MAX = -1
=======
V4L2_CID_EXPOSURE_AUTO = 0x009A0901
V4L2_CID_EXPOSURE_ABSOLUTE = 0x009A0902
V4L2_EXPOSURE_MANUAL = 1
V4L2_CTRL_FLAG_DISABLED = 0x0001
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Take photos or record video with the Arducam OV9782.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "-shots",
        dest="shots",
        type=int,
        default=1,
        help="Number of photos to take (default: 1).",
    )
    parser.add_argument(
        "-interval",
        dest="interval_ms",
        type=int,
        default=0,
        help="Pause between photos, in milliseconds (default: 0). Ignored for a single photo.",
    )
    parser.add_argument(
        "-stereo",
        action="store_true",
        help="Capture a left/right photo pair from two cameras (Linux only).",
    )
    parser.add_argument(
        "-video",
        dest="video_s",
        type=float,
        default=None,
        help="Record a video of this many seconds instead of taking photos.",
    )
    parser.add_argument(
        "-fps",
        dest="fps",
        type=int,
        default=30,
        help=f"Video frame rate (default: 30, range {MIN_FPS}-{MAX_FPS}). Used only with -video.",
    )
    parser.add_argument(
        "-exposure",
<<<<<<< HEAD
        dest="exposure",
        type=int,
        default=None,
        help=(
            "Manual exposure in log2 seconds. -6 is 1/64 s. "
            "This camera accepts -13 (1/8192 s) to -1 (1/2 s). "
            "Omit to keep the current setting. The value stays on the camera until changed."
        ),
=======
        dest="exposure_ms",
        type=float,
        default=None,
        help="Manual exposure time in milliseconds (Linux only; used for photos or video).",
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941
    )
    args = parser.parse_args(argv)
    given = set(argv)
    if args.exposure_ms is not None and (
        not math.isfinite(args.exposure_ms) or args.exposure_ms <= 0
    ):
        parser.error("-exposure must be finite and greater than 0 milliseconds")

    if args.video_s is None:
        if "-fps" in given:
            parser.error("-fps is only used with -video")
        if args.shots < 1:
            parser.error("-shots must be at least 1")
        if args.interval_ms < 0:
            parser.error("-interval must be 0 or greater")
    else:
        if "-shots" in given or "-interval" in given or args.stereo:
            parser.error("use -video on its own, without photo options")
        if args.video_s <= 0:
            parser.error("-video must be longer than 0 seconds")
        if not MIN_FPS <= args.fps <= MAX_FPS:
            parser.error(f"-fps must be from {MIN_FPS} to {MAX_FPS} for this camera")
    return args


def ffmpeg_path() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError(
            "ffmpeg is not available. Install it, or run: python -m pip install imageio-ffmpeg"
        )
    return imageio_ffmpeg.get_ffmpeg_exe()


def exposure_text(value: int) -> str:
    """Turn a log2-second exposure into a shutter time, e.g. -6 -> 1/64 s."""
    if value >= 0:
        return f"{1 << value} s"
    return f"1/{1 << -value} s"


def _directshow_video_names() -> list[str]:
    """Friendly names of DirectShow video devices, in the order OpenCV uses."""
    ole32 = ctypes.oledll.ole32
    oleaut32 = ctypes.WinDLL("oleaut32")
    oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]
    oleaut32.SysFreeString.restype = None

    class GUID(ctypes.Structure):
        _fields_ = (
            ("Data1", ctypes.c_ulong),
            ("Data2", ctypes.c_ushort),
            ("Data3", ctypes.c_ushort),
            ("Data4", ctypes.c_ubyte * 8),
        )

    class VARIANT(ctypes.Structure):
        _fields_ = (
            ("vt", ctypes.c_ushort),
            ("r1", ctypes.c_ushort),
            ("r2", ctypes.c_ushort),
            ("r3", ctypes.c_ushort),
            ("data", ctypes.c_ulonglong),
        )

    def make_guid(text: str) -> GUID:
        item = GUID()
        if ole32.CLSIDFromString(text, ctypes.byref(item)) < 0:
            raise RuntimeError(f"Bad GUID {text}.")
        return item

    def release(ptr: ctypes.c_void_p | None) -> None:
        if not ptr:
            return
        vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])(ptr)

    hr = ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
    if hr < 0:
        raise RuntimeError(f"Could not start COM (0x{hr & 0xFFFFFFFF:08X}).")

    dev = enum = bind = None
    try:
        dev = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(make_guid("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")),
            None,
            1,
            ctypes.byref(make_guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")),
            ctypes.byref(dev),
        )
        if hr < 0:
            raise RuntimeError(f"Could not list cameras (0x{hr & 0xFFFFFFFF:08X}).")
        enum = ctypes.c_void_p()
        dev_vt = ctypes.cast(dev, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        hr = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p), ctypes.c_ulong
        )(dev_vt[3])(
            dev,
            ctypes.byref(make_guid("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")),
            ctypes.byref(enum),
            0,
        )
        if hr != 0 or not enum:
            return []
        bind = ctypes.c_void_p()
        if ole32.CreateBindCtx(0, ctypes.byref(bind)) < 0:
            raise RuntimeError("Could not list cameras.")
        enum_vt = ctypes.cast(enum, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        next_moniker = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong)
        )(enum_vt[3])
        names: list[str] = []
        while True:
            moniker = ctypes.c_void_p()
            fetched = ctypes.c_ulong()
            if next_moniker(enum, 1, ctypes.byref(moniker), ctypes.byref(fetched)) != 0:
                break
            bag = ctypes.c_void_p()
            try:
                mon_vt = ctypes.cast(moniker, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
                hr = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(GUID),
                    ctypes.POINTER(ctypes.c_void_p),
                )(mon_vt[9])(
                    moniker,
                    bind,
                    None,
                    ctypes.byref(make_guid("{55272A00-42CB-11CE-8135-00AA004BB851}")),
                    ctypes.byref(bag),
                )
                if hr < 0:
                    continue
                var = VARIANT()
                bag_vt = ctypes.cast(bag, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
                hr = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.POINTER(VARIANT), ctypes.c_void_p
                )(bag_vt[3])(bag, "FriendlyName", ctypes.byref(var), None)
                if hr == 0 and var.vt == 8 and var.data:
                    names.append(ctypes.wstring_at(var.data))
                    oleaut32.SysFreeString(ctypes.c_void_p(var.data))
            finally:
                release(bag)
                release(moniker)
        return names
    finally:
        release(bind)
        release(enum)
        release(dev)
        ole32.CoUninitialize()


def apply_exposure(value: int) -> None:
    """Set manual exposure, then close the camera so ffmpeg can open it.

    ffmpeg's DirectShow input cannot change camera controls. The Arducam keeps
    the manual exposure after this handle is released.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Setting -exposure needs OpenCV. Run: python -m pip install opencv-python"
        ) from exc

    try:
        names = _directshow_video_names()
    except OSError as exc:
        raise RuntimeError(f"Could not list cameras. {exc}") from exc
    try:
        index = names.index(CAMERA_NAME)
    except ValueError:
        raise RuntimeError(f"Could not find {CAMERA_NAME}.") from None

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {CAMERA_NAME} to set exposure.")
    committed = False
    previous = None
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (width, height) != (FRAME_WIDTH, FRAME_HEIGHT):
            raise RuntimeError(
                f"The camera at index {index} is {width}x{height}, not {FRAME_WIDTH}x{FRAME_HEIGHT}."
            )
        previous = cap.get(cv2.CAP_PROP_EXPOSURE)
        _set_manual_exposure(cap, value)
        committed = True
    finally:
        if not committed and previous is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, previous)
        cap.release()


def _set_manual_exposure(cap, value: int) -> None:
    """Hold manual exposure on an already open DirectShow capture."""
    import cv2

    if not EXPOSURE_MIN <= value <= EXPOSURE_MAX:
        raise RuntimeError(
            f"-exposure must be from {EXPOSURE_MIN} ({exposure_text(EXPOSURE_MIN)}) "
            f"to {EXPOSURE_MAX} ({exposure_text(EXPOSURE_MAX)})."
        )
    # 0.25 is the DirectShow code for manual exposure.
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    if not cap.set(cv2.CAP_PROP_EXPOSURE, value):
        raise RuntimeError(f"Could not set exposure to {value}.")
    got = int(cap.get(cv2.CAP_PROP_EXPOSURE))
    if got != value:
        raise RuntimeError(f"Camera kept exposure {got} ({exposure_text(got)}), not {value}.")


def _open_locked_capture(fps: int):
    """Open the Arducam and keep it open so a manual exposure cannot be reset."""
    import cv2

    try:
        names = _directshow_video_names()
    except OSError as exc:
        raise RuntimeError(f"Could not list cameras. {exc}") from exc
    try:
        index = names.index(CAMERA_NAME)
    except ValueError:
        raise RuntimeError(f"Could not find {CAMERA_NAME}.") from None

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {CAMERA_NAME}.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (width, height) != (FRAME_WIDTH, FRAME_HEIGHT):
        cap.release()
        raise RuntimeError(
            f"The camera at index {index} is {width}x{height}, not {FRAME_WIDTH}x{FRAME_HEIGHT}."
        )
    return cap


def choose_fps(interval_ms: int) -> int:
    """Pick a capture rate that can deliver a new frame within the pause."""
    if interval_ms <= 0:
        return 30
    needed = int(1000 / interval_ms) + 1
    return max(30, min(100, needed))


def linux_camera_device() -> Path:
    devices = Path("/sys/class/video4linux")
    candidates: list[tuple[int, str, Path]] = []
    for node in devices.glob("video*"):
        device = Path("/dev") / node.name
        if not device.exists():
            continue
        try:
            name = (node / "name").read_text(encoding="utf-8").strip()
            index = int((node / "index").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if name.partition(":")[0].strip() == CAMERA_NAME:
            candidates.append((index, node.name, device))

    if not candidates:
        raise RuntimeError(f"Could not find {CAMERA_NAME} in /sys/class/video4linux.")
    return min(candidates)[2]


def linux_camera_devices() -> list[Path]:
    """Find exactly two matching cameras, grouped by their physical USB device."""
    devices = Path("/sys/class/video4linux")
    candidates: dict[Path, tuple[int, str, Path]] = {}
    for node in devices.glob("video*"):
        device = Path("/dev") / node.name
        if not device.exists():
            continue
        try:
            name = (node / "name").read_text(encoding="utf-8").strip()
            index = int((node / "index").read_text(encoding="utf-8").strip())
            sysfs_device = (node / "device").resolve(strict=True)
        except (OSError, ValueError):
            continue
        if name.partition(":")[0].strip() != CAMERA_NAME:
            continue

        group = sysfs_device
        for ancestor in (sysfs_device, *sysfs_device.parents):
            if (ancestor / "idVendor").is_file() and (ancestor / "idProduct").is_file():
                group = ancestor
                break

        candidate = (index, node.name, device)
        if group not in candidates or candidate[:2] < candidates[group][:2]:
            candidates[group] = candidate

    if len(candidates) != 2:
        raise RuntimeError(
            f"Stereo capture needs exactly two {CAMERA_NAME} cameras; "
            f"found {len(candidates)}."
        )
    return [candidate[2] for candidate in sorted(candidates.values(), key=lambda item: item[1])]


class _V4L2QueryControl(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("name", ctypes.c_char * 32),
        ("minimum", ctypes.c_int32),
        ("maximum", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("default_value", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _V4L2Control(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("value", ctypes.c_int32)]


def _v4l2_ioctl_request(number: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("V") << 8) | number


def _read_v4l2_control(fd: int, control_id: int) -> int:
    import fcntl

    control = _V4L2Control(id=control_id)
    fcntl.ioctl(
        fd,
        _v4l2_ioctl_request(27, ctypes.sizeof(control)),
        control,
        True,
    )
    return control.value


def _write_v4l2_control(fd: int, control_id: int, value: int) -> None:
    import fcntl

    control = _V4L2Control(id=control_id, value=value)
    fcntl.ioctl(
        fd,
        _v4l2_ioctl_request(28, ctypes.sizeof(control)),
        control,
        True,
    )


@contextmanager
def manual_camera_exposure(
    device: Path, exposure_ms: float
) -> Generator[None, None, None]:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Manual camera exposure is only supported on Linux.")

    import fcntl

    try:
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    except OSError as exc:
        raise RuntimeError(f"Could not open {device} to set exposure: {exc}") from exc

    try:
        query = _V4L2QueryControl(id=V4L2_CID_EXPOSURE_ABSOLUTE)
        try:
            fcntl.ioctl(
                fd,
                _v4l2_ioctl_request(36, ctypes.sizeof(query)),
                query,
                True,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not query exposure controls on {device}: {exc}") from exc
        if query.flags & V4L2_CTRL_FLAG_DISABLED:
            raise RuntimeError(f"Manual exposure is not available on {device}.")

        exposure_units = round(exposure_ms * 10)
        if abs(exposure_ms * 10 - exposure_units) > 1e-6:
            raise RuntimeError("Exposure must be specified in 0.1 ms increments.")
        if not query.minimum <= exposure_units <= query.maximum:
            minimum_ms = query.minimum / 10
            maximum_ms = query.maximum / 10
            raise RuntimeError(
                f"Exposure must be between {minimum_ms:g} and {maximum_ms:g} ms "
                f"for this camera."
            )
        if query.step <= 0 or (exposure_units - query.minimum) % query.step:
            raise RuntimeError(
                f"Exposure must use {query.step / 10:g} ms increments for this camera."
            )

        try:
            previous_auto = _read_v4l2_control(fd, V4L2_CID_EXPOSURE_AUTO)
            previous_exposure = _read_v4l2_control(fd, V4L2_CID_EXPOSURE_ABSOLUTE)
        except OSError as exc:
            raise RuntimeError(f"Could not read the current exposure settings: {exc}") from exc

        try:
            _write_v4l2_control(fd, V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL)
            _write_v4l2_control(fd, V4L2_CID_EXPOSURE_ABSOLUTE, exposure_units)
        except OSError as exc:
            restore_errors = []
            for control_id, value in (
                (V4L2_CID_EXPOSURE_ABSOLUTE, previous_exposure),
                (V4L2_CID_EXPOSURE_AUTO, previous_auto),
            ):
                try:
                    _write_v4l2_control(fd, control_id, value)
                except OSError as restore_exc:
                    restore_errors.append(str(restore_exc))
            detail = (
                f" Camera settings could not be fully restored: {'; '.join(restore_errors)}"
                if restore_errors
                else ""
            )
            raise RuntimeError(f"Could not set manual exposure: {exc}.{detail}") from exc

        print(f"Using manual exposure: {exposure_units / 10:g} ms.", flush=True)
        try:
            yield
        finally:
            restore_errors = []
            for control_id, value in (
                (V4L2_CID_EXPOSURE_ABSOLUTE, previous_exposure),
                (V4L2_CID_EXPOSURE_AUTO, previous_auto),
            ):
                try:
                    _write_v4l2_control(fd, control_id, value)
                except OSError as exc:
                    restore_errors.append(str(exc))
            if restore_errors:
                raise RuntimeError(
                    f"Could not restore the camera's previous exposure settings: "
                    f"{'; '.join(restore_errors)}"
                )
    finally:
        os.close(fd)


def camera_input_args(
    fps: int, device: Path | None, width: int, height: int
) -> list[str]:
    """Build ffmpeg input options for the named camera on this platform."""
    if sys.platform == "win32":
        return [
            "-f",
            "dshow",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-vcodec",
            "mjpeg",
            "-i",
            f"video={CAMERA_NAME}",
        ]

    if sys.platform.startswith("linux"):
        device = device or linux_camera_device()
        return [
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            str(device),
        ]

    raise RuntimeError(f"Camera capture is not supported on {sys.platform}.")


class CameraStream:
    """Read MJPEG frames from the Arducam and keep only the newest one."""

    def __init__(self, ffmpeg: str, fps: int, device: Path | None = None) -> None:
        self.proc = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtbufsize",
                "100M",
                *camera_input_args(fps, device, PHOTO_WIDTH, PHOTO_HEIGHT),
                "-c:v",
                "copy",
                "-f",
                "image2pipe",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._lock = threading.Lock()
        self._latest: bytes | None = None
        self._frame_id = 0
        self._stderr = bytearray()
        self._closed = False
        self._reader = threading.Thread(target=self._read_stdout, name="camera-stdout", daemon=True)
        self._err_reader = threading.Thread(target=self._read_stderr, name="camera-stderr", daemon=True)
        self._reader.start()
        self._err_reader.start()

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        data = self.proc.stderr.read()
        with self._lock:
            self._stderr.extend(data)

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        buf = bytearray()
        while True:
            chunk = self.proc.stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start < 0:
                    if len(buf) > 1:
                        del buf[:-1]
                    break
                if start:
                    del buf[:start]
                end = buf.find(b"\xff\xd9", 2)
                if end < 0:
                    break
                frame = bytes(buf[: end + 2])
                del buf[: end + 2]
                with self._lock:
                    self._latest = frame
                    self._frame_id += 1

    def latest(self) -> tuple[int, bytes | None]:
        with self._lock:
            return self._frame_id, self._latest

    def error_text(self) -> str:
        self._err_reader.join(timeout=1.0)
        with self._lock:
            return self._stderr.decode("utf-8", errors="replace").strip()

    def wait_for_frame(self, previous_id: int, ready_at: float) -> tuple[int, bytes]:
        while time.perf_counter() < ready_at:
            if self.proc.poll() is not None:
                break
            time.sleep(0.001)

        deadline = max(ready_at, time.perf_counter()) + FRAME_TIMEOUT_S
        while time.perf_counter() < deadline:
            frame_id, frame = self.latest()
            if frame is not None and frame_id != previous_id:
                return frame_id, frame
            if self.proc.poll() is not None:
                break
            time.sleep(0.001)

        detail = self.error_text()
        message = "Camera closed before a photo was ready."
        if detail:
            message = f"{message} {detail}"
        raise RuntimeError(message)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        if self.proc.stderr is not None:
            self.proc.stderr.close()


<<<<<<< HEAD
def _finish_recording(proc: subprocess.Popen[bytes], path: Path) -> int:
    try:
        _, err = proc.communicate()
    except KeyboardInterrupt:
        _stop_ffmpeg(proc)
        if path.exists() and path.stat().st_size > 0:
            print(f"Recording stopped. Saved {path}", flush=True)
            return 0
        print("Recording stopped before a video was saved.", file=sys.stderr)
        return 1
    if proc.returncode != 0 or not path.exists() or path.stat().st_size == 0:
        detail = err.decode("utf-8", errors="replace").strip()
        message = f"Could not record video from {CAMERA_NAME}."
        if detail:
            message = f"{message} {detail}"
        print(message, file=sys.stderr)
        return 1
    print(f"Saved {path}", flush=True)
    return 0


def _record_locked_video(ffmpeg: str, seconds: float, fps: int, exposure: int, path: Path) -> int:
    """Record while the exposure capture stays open.

    Closing the camera and letting ffmpeg open it again turns auto-exposure
    back on, so a clip fades to the same brightness whatever -exposure was.
    """
    cap = _open_locked_capture(fps)
    try:
        _set_manual_exposure(cap, exposure)
        print(
            f"Exposure set to {exposure} ({exposure_text(exposure)}).",
            flush=True,
        )
        print(f"Recording {seconds:g} s at {fps} fps with {CAMERA_NAME}.", flush=True)
        for _ in range(WARMUP_FRAMES):
            ok, _frame = cap.read()
            if not ok:
                raise RuntimeError("Camera closed before the recording started.")
        proc = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-video_size",
                f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
                "-framerate",
                str(fps),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-fps_mode",
                "cfr",
                "-an",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        frame_count = max(1, int(round(seconds * fps)))
        period = 1.0 / fps
        start = time.perf_counter()
        written = 0
        assert proc.stdin is not None
        try:
            while written < frame_count:
                target = start + written * period
                delay = target - time.perf_counter()
                if delay > 0.002:
                    time.sleep(delay)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera closed during the recording.")
                if frame.shape != (FRAME_HEIGHT, FRAME_WIDTH, 3):
                    raise RuntimeError(
                        f"Camera frame is {frame.shape[1]}x{frame.shape[0]}, "
                        f"not {FRAME_WIDTH}x{FRAME_HEIGHT}."
                    )
                now = time.perf_counter()
                due = min(frame_count, int((now - start) / period) + 1)
                due = max(due, written + 1)
                blob = frame.tobytes()
                while written < due:
                    proc.stdin.write(blob)
                    written += 1
        except BrokenPipeError:
            pass
        except KeyboardInterrupt:
            pass
        finally:
            proc.stdin.close()
        return _finish_recording(proc, path)
    finally:
        cap.release()


def record_video(ffmpeg: str, seconds: float, fps: int, exposure: int | None = None) -> int:
=======
def record_video(
    ffmpeg: str, seconds: float, fps: int, exposure_ms: float | None = None
) -> int:
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941
    """Record the camera stream straight to an MP4 for the requested duration."""
    try:
        device = linux_camera_device() if sys.platform.startswith("linux") else None
        input_args = camera_input_args(fps, device, FRAME_WIDTH, FRAME_HEIGHT)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    if exposure_ms is not None:
        try:
            if device is None:
                raise RuntimeError("Manual camera exposure is only supported on Linux.")
            with manual_camera_exposure(device, exposure_ms):
                return _record_video(ffmpeg, seconds, fps, input_args)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
    return _record_video(ffmpeg, seconds, fps, input_args)


def _record_video(ffmpeg: str, seconds: float, fps: int, input_args: list[str]) -> int:
    """Run ffmpeg with an already resolved camera input."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = VIDEOS_DIR / f"arducam_{stamp}.mp4"
    if exposure is not None:
        return _record_locked_video(ffmpeg, seconds, fps, exposure, path)
    print(f"Recording {seconds:g} s at {fps} fps with {CAMERA_NAME}.", flush=True)
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtbufsize",
            "100M",
            *input_args,
            "-vf",
            f"trim=start_frame={WARMUP_FRAMES},setpts=PTS-STARTPTS,format=yuv420p",
            "-t",
            f"{seconds:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-fps_mode",
            "cfr",
            "-an",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return _finish_recording(proc, path)


def _stop_ffmpeg(proc: subprocess.Popen[bytes]) -> None:
    try:
        if proc.stdin is not None:
            proc.stdin.write(b"q\n")
            proc.stdin.flush()
            proc.stdin.close()
    except (BrokenPipeError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def save_photo(frame: bytes, index: int, total: int, gap_ms: int | None) -> Path:
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = PHOTOS_DIR / f"arducam_{stamp}_{index:02d}.jpg"
    path.write_bytes(frame)
    if gap_ms is None:
        print(f"Saved {path} ({index}/{total})", flush=True)
    else:
        print(f"Saved {path} ({index}/{total}, {gap_ms} ms after the previous)", flush=True)
    return path


def save_stereo_photo(
    left_frame: bytes, right_frame: bytes, index: int, total: int
) -> tuple[Path, Path]:
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    left_path = PHOTOS_DIR / f"arducam_{stamp}_{index:02d}_left.jpg"
    right_path = PHOTOS_DIR / f"arducam_{stamp}_{index:02d}_right.jpg"
    left_path.write_bytes(left_frame)
    right_path.write_bytes(right_frame)
    print(f"Saved stereo pair {index}/{total}: {left_path} and {right_path}", flush=True)
    return left_path, right_path


def take_photos(
    ffmpeg: str,
    shots: int,
    interval_ms: int,
    stereo: bool = False,
    exposure_ms: float | None = None,
) -> int:
    if stereo and not sys.platform.startswith("linux"):
        print("Stereo photo capture is currently supported only on Linux.", file=sys.stderr)
        return 1

    devices: list[Path] = []
    single_device: Path | None = None
    if stereo:
        try:
            devices = linux_camera_devices()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        if exposure_ms is not None:
            if not sys.platform.startswith("linux"):
                print("Manual photo exposure is only supported on Linux.", file=sys.stderr)
                return 1
            try:
                single_device = linux_camera_device()
            except RuntimeError as exc:
                print(exc, file=sys.stderr)
                return 1

    if stereo:
        print(f"Taking {shots} stereo photo pair(s) with {CAMERA_NAME}.", flush=True)
    elif shots == 1:
        print(f"Taking 1 photo with {CAMERA_NAME}.", flush=True)
    else:
        print(
            f"Taking {shots} photos with {CAMERA_NAME}, "
            f"{interval_ms} ms between each.",
            flush=True,
        )

    streams: list[CameraStream] = []
    try:
        with ExitStack() as exposure_stack:
            if exposure_ms is not None:
                exposure_devices = devices if stereo else [single_device]
                for device in exposure_devices:
                    if device is None:
                        raise RuntimeError("Could not identify the camera for manual exposure.")
                    exposure_stack.enter_context(manual_camera_exposure(device, exposure_ms))

            try:
                if stereo:
                    for device in devices:
                        streams.append(CameraStream(ffmpeg, choose_fps(interval_ms), device))
                else:
                    streams.append(
                        CameraStream(ffmpeg, choose_fps(interval_ms), single_device)
                    )

                warmup_deadline = time.perf_counter() + OPEN_TIMEOUT_S
                while True:
                    frame_ids = [stream.latest()[0] for stream in streams]
                    if all(frame_id >= WARMUP_FRAMES for frame_id in frame_ids):
                        break
                    if any(stream.proc.poll() is not None for stream in streams) or (
                        time.perf_counter() > warmup_deadline
                    ):
                        details = [stream.error_text() for stream in streams]
                        detail = " ".join(error for error in details if error)
                        message = f"Could not open {CAMERA_NAME}."
                        if detail:
                            message = f"{message} {detail}"
                        raise RuntimeError(message)
                    time.sleep(0.01)

                previous_ids = frame_ids
                ready_at = time.perf_counter()
                taken_at: float | None = None
                for index in range(1, shots + 1):
                    frames: list[bytes] = []
                    for stream_index, stream in enumerate(streams):
                        previous_ids[stream_index], frame = stream.wait_for_frame(
                            previous_ids[stream_index], ready_at
                        )
                        frames.append(frame)
                    now = time.perf_counter()
                    gap_ms = None if taken_at is None else round((now - taken_at) * 1000)
                    if stereo:
                        save_stereo_photo(frames[0], frames[1], index, shots)
                    else:
                        save_photo(frames[0], index, shots, gap_ms)
                    taken_at = now
                    ready_at = now + (interval_ms / 1000.0)
            finally:
                for stream in streams:
                    stream.close()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        ffmpeg = ffmpeg_path()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.video_s is not None:
<<<<<<< HEAD
        try:
            return record_video(ffmpeg, args.video_s, args.fps, args.exposure)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
    try:
        if args.exposure is not None:
            apply_exposure(args.exposure)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.exposure is not None:
        print(
            f"Exposure set to {args.exposure} ({exposure_text(args.exposure)}).",
            flush=True,
        )
    return take_photos(ffmpeg, args.shots, args.interval_ms)
=======
        return record_video(ffmpeg, args.video_s, args.fps, args.exposure_ms)
    return take_photos(
        ffmpeg, args.shots, args.interval_ms, args.stereo, args.exposure_ms
    )
>>>>>>> 336467dcaa7eeb6650ae3f9938f8d808e194a941


if __name__ == "__main__":
    raise SystemExit(main())

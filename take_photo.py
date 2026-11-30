#!/usr/bin/env python3
"""Take photos with the Arducam OV9782 and save them to photos/.

The camera stays open for the whole run, so the pause between shots can be
short. Each photo is written automatically as a JPEG.

Examples:
    python take_photo.py
    python take_photo.py -shots 4 -interval 100
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

CAMERA_NAME = "Arducam OV9782 USB Camera"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 800
# Drop the first frames so the saved shot is not the one from stream startup.
WARMUP_FRAMES = 8
PHOTOS_DIR = Path(__file__).resolve().parent / "photos"
OPEN_TIMEOUT_S = 8.0
FRAME_TIMEOUT_S = 5.0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Take photos with the Arducam OV9782 and save them to photos/.",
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
    args = parser.parse_args(argv)
    if args.shots < 1:
        parser.error("-shots must be at least 1")
    if args.interval_ms < 0:
        parser.error("-interval must be 0 or greater")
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


def choose_fps(interval_ms: int) -> int:
    """Pick a capture rate that can deliver a new frame within the pause."""
    if interval_ms <= 0:
        return 30
    needed = int(1000 / interval_ms) + 1
    return max(30, min(100, needed))


class CameraStream:
    """Read MJPEG frames from the Arducam and keep only the newest one."""

    def __init__(self, ffmpeg: str, fps: int) -> None:
        self.proc = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-rtbufsize",
                "100M",
                "-f",
                "dshow",
                "-video_size",
                f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
                "-framerate",
                str(fps),
                "-vcodec",
                "mjpeg",
                "-i",
                f"video={CAMERA_NAME}",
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.shots == 1:
        print(f"Taking 1 photo with {CAMERA_NAME}.", flush=True)
    else:
        print(
            f"Taking {args.shots} photos with {CAMERA_NAME}, "
            f"{args.interval_ms} ms between each.",
            flush=True,
        )

    try:
        stream = CameraStream(ffmpeg_path(), choose_fps(args.interval_ms))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        warmup_deadline = time.perf_counter() + OPEN_TIMEOUT_S
        while True:
            frame_id, _frame = stream.latest()
            if frame_id >= WARMUP_FRAMES:
                break
            if stream.proc.poll() is not None or time.perf_counter() > warmup_deadline:
                detail = stream.error_text()
                message = f"Could not open {CAMERA_NAME}."
                if detail:
                    message = f"{message} {detail}"
                raise RuntimeError(message)
            time.sleep(0.01)

        previous_id = 0
        ready_at = time.perf_counter()
        taken_at: float | None = None
        for index in range(1, args.shots + 1):
            previous_id, frame = stream.wait_for_frame(previous_id, ready_at)
            now = time.perf_counter()
            gap_ms = None if taken_at is None else round((now - taken_at) * 1000)
            save_photo(frame, index, args.shots, gap_ms)
            taken_at = now
            ready_at = now + (args.interval_ms / 1000.0)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Capture from the Arducam OV9782.

Photos are saved to photos/. The camera stays open for the whole run, so the
pause between shots can be short. Video is saved to videos/ as an MP4.

Examples:
    python take_photo.py
    python take_photo.py -shots 4 -interval 100
    python take_photo.py -video 5
    python take_photo.py -video 5 -fps 60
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
VIDEOS_DIR = Path(__file__).resolve().parent / "videos"
OPEN_TIMEOUT_S = 8.0
FRAME_TIMEOUT_S = 5.0
MIN_FPS = 15
MAX_FPS = 100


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
    args = parser.parse_args(argv)
    given = set(argv)
    if args.video_s is None:
        if "-fps" in given:
            parser.error("-fps is only used with -video")
        if args.shots < 1:
            parser.error("-shots must be at least 1")
        if args.interval_ms < 0:
            parser.error("-interval must be 0 or greater")
    else:
        if "-shots" in given or "-interval" in given:
            parser.error("use -video on its own, without -shots or -interval")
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


def record_video(ffmpeg: str, seconds: float, fps: int) -> int:
    """Record the camera stream straight to an MP4 for the requested duration."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = VIDEOS_DIR / f"arducam_{stamp}.mp4"
    print(f"Recording {seconds:g} s at {fps} fps with {CAMERA_NAME}.", flush=True)
    proc = subprocess.Popen(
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


def take_photos(ffmpeg: str, shots: int, interval_ms: int) -> int:
    if shots == 1:
        print(f"Taking 1 photo with {CAMERA_NAME}.", flush=True)
    else:
        print(
            f"Taking {shots} photos with {CAMERA_NAME}, "
            f"{interval_ms} ms between each.",
            flush=True,
        )

    try:
        stream = CameraStream(ffmpeg, choose_fps(interval_ms))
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
        for index in range(1, shots + 1):
            previous_id, frame = stream.wait_for_frame(previous_id, ready_at)
            now = time.perf_counter()
            gap_ms = None if taken_at is None else round((now - taken_at) * 1000)
            save_photo(frame, index, shots, gap_ms)
            taken_at = now
            ready_at = now + (interval_ms / 1000.0)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        stream.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        ffmpeg = ffmpeg_path()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.video_s is not None:
        return record_video(ffmpeg, args.video_s, args.fps)
    return take_photos(ffmpeg, args.shots, args.interval_ms)


if __name__ == "__main__":
    raise SystemExit(main())

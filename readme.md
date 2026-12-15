# take_photo.py

Capture stills or a short video from the Arducam OV9782 on Windows. The camera stays open for the whole run, so the gap between photos can be short.

Photos are JPEGs in `photos/`. Video is H.264 MP4 in `videos/`. Frames are 1280×800. The first 8 frames of each open are dropped so a shot is not the one from stream startup.

This script uses DirectShow and only runs on Windows.

## Setup

1. Plug in the camera. Windows must list it as **Arducam OV9782 USB Camera**. That name is fixed in the script.
2. Use Python 3.10 or newer.
3. Install ffmpeg one of these ways:

```powershell
python -m pip install -r requirements.txt
```

That installs `imageio-ffmpeg`, which ships an ffmpeg binary. If `ffmpeg` is already on your PATH, the script uses that and you can skip the pip install.

Check the camera name if a capture fails to open:

```powershell
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
```

The `video=` line must be `Arducam OV9782 USB Camera`.

## Usage

From this directory:

```powershell
python take_photo.py
python take_photo.py -shots 4 -interval 100
python take_photo.py -video 5
python take_photo.py -video 5 -fps 60
python take_photo.py -exposure -6
python take_photo.py -video 5 -exposure -8
```

| Option | Default | Meaning |
|---|---|---|
| `-shots` | 1 | Number of photos. Must be at least 1. |
| `-interval` | 0 | Pause between photos, in milliseconds. Ignored for a single photo. |
| `-video` | none | Record this many seconds instead of taking photos. |
| `-fps` | 30 | Video frame rate, from 15 to 100. Only with `-video`. |
| `-exposure` | unchanged | Manual exposure in log2 seconds. Works with photos or video. |

`-exposure` needs OpenCV (`opencv-python` in `requirements.txt`). The shutter time is `2` to the power of the value. This camera accepts **-13** through **-1**.

| Value | Shutter |
|---|---|
| `-13` | 1/8192 s |
| `-10` | 1/1024 s |
| `-8` | 1/256 s |
| `-6` | 1/64 s |
| `-4` | 1/16 s |
| `-2` | 1/4 s |
| `-1` | 1/2 s |

The camera keeps that exposure after the script exits. Omit `-exposure` to leave the current setting alone.

A video is recorded from the same open camera that was given the exposure. Auto-exposure would otherwise pull a clip back to one brightness within the first second, which is why a still can show the change while a video does not.

Photo options and `-video` cannot be combined. `-fps` without `-video` is an error.

With `-interval 0` and more than one photo, each save waits for the next new frame at 30 fps. A short interval raises the capture rate (up to 100 fps) so a new frame can arrive inside the pause.

Press Ctrl+C during a recording to stop early. If ffmpeg has already written data, that partial MP4 is kept.

## Output

- `photos/arducam_YYYYMMDD_HHMMSS_mmm_NN.jpg`
- `videos/arducam_YYYYMMDD_HHMMSS_mmm.mp4`

`NN` is the photo index in that run. Video is constant-frame-rate H.264 (`yuv420p`, CRF 18, no audio).

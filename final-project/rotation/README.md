# Task 3, Step 2: comparing ways to track points on the globe

Before we can estimate the rotation we need **pairs of pixels that show the same spot on the globe** in two frames. `compare_trackers.py` runs six methods on the same 10 frames of one video and draws the results, so you can see which method keeps hold of the surface and which ones lose it.

This README explains how to run it, what every image and plot shows, and how a match is judged a success or a failure.

---

## Contents

1. [How to run it](#1-how-to-run-it)
2. [The test clip](#2-the-test-clip)
3. [The methods](#3-the-methods)
4. [How a match is judged a success or a failure](#4-how-a-match-is-judged-a-success-or-a-failure)
5. [The output files, one by one](#5-the-output-files-one-by-one)
6. [Results from the first run](#6-results-from-the-first-run)
7. [Limitations](#7-limitations)
8. [Results across all three videos](#8-results-across-all-three-videos)

---

## 1. How to run it

From `final-project/`, using a Python that has OpenCV and matplotlib (the default Python on this machine has no OpenCV, so these runs used `C:\Users\Admin\vla-envs\modern`):

```powershell
C:\Users\Admin\vla-envs\modern\Scripts\python.exe -m rotation.compare_trackers ..\videos\arducam_20261130_152127_422.mp4 --start 20 --gap 2
```

| Option | Default | Meaning |
|---|---|---|
| `--start` | 20 | Time of the first shown frame, in seconds |
| `--gap` | 2 | Time between shown frames, in seconds |
| `--n` | 10 | Number of shown frames |
| `--f` | 800 | **Assumed** focal length in pixels, used until we have a calibration |
| `--calib` | none | `.npz` file with `K` (and optionally `dist`); replaces `--f` |
| `--only` | all | Run a subset, e.g. `--only klt_steps,dis` |
| `--out` | `rotation/out` | Output folder; each run writes to `<video>_s<start>_g<gap>/` |

A run takes about a minute. Most of that time is the globe segmentation on the 10 shown frames.

---

## 2. The test clip

- **Video:** `arducam_20261130_152127_422.mp4`, 1280 × 800 at 30 fps, camera looking up at the globe.
- **Shown frames:** 10 frames, 2 s apart, starting at 20 s (video frames 600, 660, …, 1140). That covers 18 s.
- **How fast the globe moves:** about 3.3 px/s at the centre of the disc, roughly **0.1 px per video frame**. Over the 18 s a point near the centre moves about 60 px. The 2 s spacing was chosen so this motion is easy to see in the images.
- **The globe in frame 1:** projected centre (683.5, 447.4) px, apparent radius 267 px, distance 3.15 globe radii (with the assumed f).

---

## 3. The methods

Every method starts from **the same frame and the same region**: the inner 70 % of the disc, where the sphere model is reliable (see the Step 1 explainer). Each is capped at 300 points so the counts are comparable. Each method runs the way it would be used for real.

| Key | Name in the images | How it pairs points |
|---|---|---|
| `klt` | KLT, every frame | Shi–Tomasi corners in frame 1, then pyramidal Lucas–Kanade from each video frame to the next, through **all 541 frames** at 30 fps. Points are only read off at the 10 shown frames. |
| `klt_steps` | KLT, 2 s steps | The same tracker, given **only the 10 shown frames**, so each step jumps 2 s (about 7 px at the centre). This is what using a keyframe 2 s back looks like. |
| `orb` | ORB matching | Finds ORB features (fast binary descriptors) in frame 1 and in each shown frame, then matches **frame 1 directly to frame k**. No memory between frames. |
| `sift` | SIFT matching | The same, with SIFT (slower float descriptors that tolerate more change in appearance). |
| `dis` | DIS dense flow | Dense optical flow (OpenCV's DIS, "medium" preset) between consecutive shown frames. A 22 px grid of points in the inner disc is moved along the flow, frame after frame. |
| `direct` | Direct sphere fit | **No point pairs at all.** Frame 1's pixels are lifted onto the sphere, and the rotation R is chosen so that frame k's brightness, seen through R, matches frame 1 best. To draw it like the others, a 22 px grid is carried by the fitted R. |

AKAZE was planned but is missing from the OpenCV 5.1 build used here.

### Settings

| Setting | Value | Used by |
|---|---|---|
| Shi–Tomasi | up to 300 corners, quality 0.005, at least 10 px apart, 7 px block | `klt`, `klt_steps` |
| Lucas–Kanade | 21 × 21 window, 3 pyramid levels, up to 30 iterations or 0.01 px | `klt`, `klt_steps` |
| ORB | 4000 features, FAST threshold 5, 15 px patch | `orb` |
| SIFT | contrast threshold 0.02 | `sift` |
| Frame-1 features | the 300 strongest inside the inner disc | `orb`, `sift` |
| Frame-k features | anywhere on the globe, shrunk by 7 px from its edge | `orb`, `sift` |
| Grid spacing | 22 px, which gives 226 points on this clip | `dis`, `direct` |
| Direct fit | every 3rd pixel of the inner disc; blur σ = 4, 2, then 1 px; up to 12 Levenberg–Marquardt steps per level; starts from the previous frame's answer | `direct` |

---

## 4. How a match is judged a success or a failure

**We have no ground truth.** Nobody knows where each point really is in frame k. So no single test is enough. Five checks are layered: the first three are each method's own filters, and the last two are independent checks applied to every method the same way.

### Check 1: the method's own filter (decides whether a point stays "alive")

| Method     | Filter                     | A point is dropped when…                                                                                                                                                                                                |
| ---------- | -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| KLT (both) | **Forward–backward check** | You track the point from frame A to frame B, then back from B to A. If it doesn't come back to within **0.5 px** of where it started, the track is ambiguous and is dropped. LK's own "not found" status also drops it. |
| DIS        | Forward–backward check     | Flow is computed both ways. If following it forward then back misses by more than **1.0 px**, the point is dropped.                                                                                                     |
| ORB, SIFT  | **Ratio test**             | The best match must be clearly better than the second best: distance below **0.8 ×** the runner-up. On look-alike speckle, many points fail this because several candidates look equally good.                          |
| ORB, SIFT  | **Mutual check**           | Frame-1 point a must pick b in frame k, *and* b must pick a back. One-sided matches are dropped.                                                                                                                        |
| Direct     | none                       | It has no individual points to drop. Only points that turn to face away from the camera are hidden.                                                                                                                     |

### Check 2: still on the globe

In every shown frame, the globe is segmented again with the Task 1 code. A tracked point that lands **off the globe mask** is dropped, whatever the method. This catches points that ran onto the background.

### Check 3: one rigid rotation (RANSAC), which gives the red ✕

This is the geometric test, and it comes straight from the rotation plan:

1. Lift every point to a **unit vector from the globe centre**, in frame 1 (**p**) and in frame k (**q**). Each frame uses its own sphere fit, as in Step 1.
2. **RANSAC:** 400 times, pick 2 random pairs (the smallest number that fixes a rotation), fit a rotation with Kabsch, and count how many other pairs agree with it.
3. A pair **agrees** (is an inlier) if R·**p** lands within **3 px, measured at the disc centre**, of **q**. As an angle that's 3 / 267 rad ≈ 0.64°.
4. Refit on all inliers, weighting each by w = −n·d (head-on points count more than ones near the edge), and recount. Do this twice.
5. Pairs that still don't agree are **outliers**: drawn as a **red ✕** and counted in "inl %".

**What RANSAC catches:** a point that jumped to a wrong but similar-looking spot. It moves in a direction that no single rotation of the sphere can explain, so it stands out.

**What RANSAC cannot catch:** errors that **all points share**. If every track lags behind the surface by the same few percent, the lagging points still fit a rotation, just a slightly smaller one, and RANSAC calls them all inliers. That is exactly what happens to KLT fed every frame (section 6). It also can't judge the direct method, whose grid comes from a rotation and so passes by construction.

### Check 4: does the texture still match (NCC)?

This check catches the shared errors that RANSAC misses.

For each live point we cut a **21 × 21 px patch** at its frame-1 position in frame 1, and a patch at its tracked position in frame k. We compare them with **normalised cross-correlation (NCC)**:

- **1** means the same pattern.
- **0** means unrelated.
- NCC ignores overall brightness and contrast, so a change in exposure doesn't count against a point.

The globe's texture is a fine speckle that becomes unrelated after a shift of just 2–3 px, so NCC is a sensitive test of whether a point is still on the same spot. The plotted value is the **mean NCC over all live points**.

To show what "unrelated" scores, the summary plot includes a **no-motion baseline**: the NCC you get by assuming nothing moved, i.e. comparing each point's frame-1 patch with the patch at the **same pixel** in frame k. It sits at about 0, so any method scoring well above it really is following the texture.

**What NCC cannot catch:**
- **Normal appearance change.** NCC falls slowly for every method, because the surface turns and foreshortens and the lighting changes a little. Compare methods with each other **at the same time**, not against 1.
- **Sliding along a line.** A point that slides along a crack, or sits on a plain patch, can keep a fairly high NCC while slipping.

### Check 5: do the methods agree on the rotation rate?

The RANSAC rotation from frame 1 to frame k has an angle θ. The rate is ω = θ / (time since frame 1). Methods that really follow the surface should all give the **same ω**. A method that gives a consistently different ω has a shared error. This check doesn't depend on the NCC patch size.

### What these mean together

| What you see | Most likely meaning |
|---|---|
| Few red ✕, high NCC, ω agrees with the others | **Works** |
| Many red ✕, but the inliers have high NCC | Matching makes jumps, but RANSAC removes them. Usable, but wasteful |
| Few red ✕, but NCC falling faster than other methods, and ω off | **Drift:** every point lags together. RANSAC can't see it; NCC and ω can |
| Few points still alive | The filters reject most matches. Too few points, or points in only one area, leave the axis poorly fixed |

---

## 5. The output files, one by one

Everything is in `out/<video>_s<start>_g<gap>/`.

### `tracks_<method>.jpg`: the main picture for each method

![tracks](out/arducam_20261130_152127_422_s20_g2/tracks_klt_steps.jpg)

- **Layout:** the 10 shown frames, two rows of five, all cropped to the same box around the globe. The image is darkened slightly so the marks stand out.
- **Title bar:** method name, one-line description, then the last frame's results and the time per frame (see "Time per frame" below).
- **Panel header:**
  - Line 1: frame number and time since frame 1.
  - Line 2: `alive` (points still tracked / points at the start), `inl` (RANSAC inliers as a share of the points still tracked), and `NCC` (mean texture match).
- **Dots:** where each point is in this frame.
- **Lines behind the dots:** the trail of where the point has been since frame 1. For ORB and SIFT, each frame is matched to frame 1 separately, so the trail only goes through positions that passed RANSAC in their own frame.
- **Colour:** set by the point's **starting angle around the disc centre**, from green through cyan and blue to violet (chosen to contrast with the orange globe). Neighbouring points get similar colours. Under a clean rotation they move together, so the picture shows smooth colour bands moving in parallel. A point heading somewhere odd stands out.
- **Red ✕ (and red trail):** a RANSAC outlier in **this** frame (Check 3).
- **Points that disappear between panels:** dropped by Check 1 or 2.

**What good looks like:**
- Smooth parallel arcs that get longer from left to right.
- Arcs that curve slightly, following the sphere.
- Arcs that are shorter towards the top, nearer the rotation axis.
- Few red ✕.

**What failure looks like:**
- Long lines across the disc.
- Clusters of red ✕.
- Points that disappear in large numbers.

### `patches_<method>.jpg`: the clearest test of whether a point stays on its spot

![patches](out/arducam_20261130_152127_422_s20_g2/patches_klt.jpg)

- **Rows:** up to 8 points. Each row shows the **33 × 33 px area around that point in each of the 10 frames**, enlarged 3×. The blue crosshair marks the tracked position.
- **Which points are shown:**
  - up to 2 that are RANSAC outliers in the last frame, if there are any;
  - the remaining rows go to points that are tracked to the end and fit the rotation, spread over the whole set (6 when 2 outliers are shown, otherwise up to 8);
  - lost points fill any rows that are left.
- **Left label:** colour dot (red for outliers), track number, and its state in the last frame: `kept`, `outlier` or `lost`. A grey "lost" tile means the point was no longer tracked in that frame.
- **Red border:** the point was a RANSAC outlier in that frame.
- **Contrast:** the globe is very bright and washes out in greyscale, so each row is contrast-stretched. Black and white are set from the 2nd and 98th percentiles of that row's frame-1 patch, and the **same stretch is used across the whole row**, so the tiles can be compared fairly.

**How to read it:** follow one row left to right.
- If the **same mark stays under the crosshair**, the track is good.
- If the **pattern slides away from the crosshair**, the track is drifting. In `patches_klt.jpg`, track 8 drifts off its dark mark and is flagged by frame 8.
- If the **pattern changes completely**, the point jumped to a different spot.
- A slow, even change in the pattern across the row is normal foreshortening.

### `overview.jpg`: all methods together

![overview](out/arducam_20261130_152127_422_s20_g2/overview.jpg)

The last frame (frame 10) of every method's tracks image, side by side, with the full trails. Use it for the first comparison, then open the method's own `tracks_` and `patches_` images for the detail.

### `summary.png`: the numbers over time

![summary](out/arducam_20261130_152127_422_s20_g2/summary.png)

Four plots against **time since frame 1**, one line per method:

1. **Points still tracked:** points alive (passing Checks 1 and 2) as a share of the starting points.
   - The two grid methods never lose points, because they have no per-point filter that can fail. That makes a flat line at 1 expected for them, not a sign of quality.
2. **RANSAC inliers (one rigid rotation):** inliers as a share of the points alive in that frame (Check 3).
   - High is good, but it can't detect drift.
   - The direct method is at 1 by construction.
3. **Appearance match (21 × 21 NCC vs frame 1):** mean NCC over the live points (Check 4).
   - The dashed black line is the no-motion baseline.
   - Every method slopes down slowly as the surface turns; **a steeper slope than the others means drift**.
4. **Rotation rate from the fit:** ω in °/s from the RANSAC rotation (Check 5).
   - The early points are noisy: after 2 s the globe has turned only about 1.4°, so small errors in the sphere fit and point positions matter more.
   - The values settle as the rotation grows.
   - Lines that sit together agree on the rate; a line that sits apart has a shared error.
   - The rate depends on the assumed focal length.

### `metrics.json`

All the numbers behind the plots, for each method and shown frame:
- `alive`, `total`
- `inliers`, `inlier_ratio`
- `median_res_px`: median RANSAC residual of the inliers, in pixels at the disc centre
- `omega_deg_s`
- `ncc`, `ncc_zero_motion`
- `ms_per_frame`, per method

It also stores the video, the frame numbers, K (and whether f was assumed), and the frame-1 sphere fit.

### Time per frame

Time per frame (in the title bars and `metrics.json`) is measured on a laptop CPU in Python. It covers only the matching method, not segmentation or drawing.

- **KLT, every frame:** per video frame.
- **All the others:** per shown frame. For ORB and SIFT that includes detecting features in frame k.
- **Direct sphere fit:** written for clarity, not speed; it could be made much faster.

---

## 6. Results from the first run

Clip: 18 s from 20 s in `arducam_20261130_152127_422.mp4`, assumed f = 800 px. Values are for the last frame (frame 10, t = +18 s).

| Method | Points alive | RANSAC inliers | NCC | ω (°/s) | Time per frame |
|---|---|---|---|---|---|
| KLT, every frame | 300 / 300 | 98 % | **0.27** | **0.663** | 16 ms |
| KLT, 2 s steps | 300 / 300 | 99 % | 0.76 | 0.703 | 16 ms |
| ORB matching | 56 / 300 | 71 % | 0.60 | 0.701 | 143 ms |
| SIFT matching | 138 / 300 | 92 % | 0.77 | 0.701 | 248 ms |
| DIS dense flow | 226 / 226 | 100 % | 0.72 | 0.703 | 163 ms |
| Direct sphere fit | 226 / 226 | 100 % | 0.67 | 0.703 | 1100 ms |

**What this shows:**

- **KLT fed every frame drifts, and RANSAC alone would miss it.**
  - Its RANSAC score is excellent (98 %).
  - But its NCC falls far faster than every other method, and its ω is about 6 % below the others.
  - Every track lags behind the surface by the same fraction, so the lagging points still fit one (smaller) rotation.
  - The patch strips show the texture sliding away from the crosshair.
  - **A likely cause, not yet tested:** at about 0.1 px of motion per frame, the video compression tends to copy slowly moving blocks unchanged from the previous frame. The tracker then sees "no motion" more often than it should.
  - **The same tracker with 2 s steps doesn't drift.** This supports comparing against a keyframe 1–2 s back (Step 3 of the plan) rather than the previous frame.
- **ORB and SIFT are confused by the look-alike speckle.**
  - Most points fail the ratio or mutual check: ORB keeps under 20 %, SIFT about 45 %.
  - Of those that pass, ORB still has many RANSAC outliers. SIFT's inliers are accurate (NCC 0.77).
  - Because every frame is matched separately, points have no identity over time.
  - Their real use is **re-finding points after a gap**, e.g. the "one period later" check in 3c.
- **DIS and the direct sphere fit both give smooth, complete fields.**
  - DIS is a strong second method.
  - The direct fit agrees on ω but is slowest. It has no per-point information, so it can't reject an occluding object or a highlight the way RANSAC can.
- **All methods that don't drift agree on ω** ≈ 0.70 °/s, a period of about 8.6 minutes **with the assumed focal length**. That cross-agreement (Check 5) is good evidence they are following the real surface.

**Recommendation:**
- **Main tracker:** KLT with a forward–backward check, measured against a keyframe 1–2 s back.
- **Second method for the report:** DIS flow.
- **Re-finding points after a gap:** SIFT.

Section 8 repeats the three methods that survived this clip on 15 windows from all three videos.

---

## 7. Limitations

- **Focal length is assumed (800 px) until the camera is calibrated.** It affects the lifting to the sphere, so it changes the RANSAC test, ω and the direct fit. It doesn't affect where the image-space trackers put their points. Rerun with `--calib` once a calibration exists.
- **No ground truth.** Success is inferred from the five checks above. A synthetic clip with a known rotation (the globe renderer from the Step 1 explainer could produce one) would allow true error measurement.
- **The first published numbers were one 18 s clip.** Section 8 repeats KLT at 2 s steps, DIS, and the direct fit on 15 windows. Focal length is still assumed, and there is still no ground truth.
- **The sphere is fitted again in every shown frame.** Jitter in the segmentation shifts all unit vectors in a frame together. That adds a little error to ω and to the RANSAC residuals, the same for every method.
- **The RANSAC threshold (3 px) and the forward–backward limits (0.5 px KLT, 1.0 px DIS) are hand-picked.** Stricter values drop more points; looser ones let more errors through.
- **The NCC patch size (21 px) matters.** Smaller patches are more sensitive to drift but noisier. NCC can't see a point sliding along a line.

---

## 8. Results across all three videos

The first run was one window of one video. This section is five 20 s windows from each of the three videos, 15 episodes in all. Each window is 11 frames at 2 s (t = 0, 2, …, 20 s), with the same assumed f = 800 px. Only the three methods kept after section 6 are run: KLT at 2 s steps, DIS, and the direct sphere fit.

From `final-project/`:

```powershell
C:\Users\Admin\vla-envs\modern\Scripts\python.exe -m rotation.run_episodes
```

Each episode is written to `out/episodes/<video>_s<start>_g2/` with the same `tracks_`, `patches_`, `overview.jpg`, `summary.png`, and `metrics.json` as section 5. The track sheets use three rows of four, with the last cell empty. `out/episodes/summary.json` holds the last-frame numbers, and the plot below is `out/episodes/comparison.png`.

![comparison](out/episodes/comparison.png)

Values are the last frame (t = +20 s). ω is in °/s. The no-motion NCC baseline sits between about −0.01 and 0.03 on every episode.

| Video | Start | KLT alive | KLT inliers | KLT NCC | KLT ω | DIS ω | Direct NCC | Direct ω |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `150843_814` | 20 | 300/300 | 93% | 0.72 | 0.721 | 0.719 | −0.01 | 0.105 |
| | 55 | 300/300 | 58% | 0.73 | 0.761 | 0.766 | 0.02 | 0.274 |
| | 90 | 300/300 | 81% | 0.72 | 0.801 | 0.803 | −0.01 | 0.501 |
| | 125 | 300/300 | 85% | 0.69 | 0.841 | 0.842 | 0.01 | 0.257 |
| | 160 | 300/300 | 99% | 0.76 | 0.678 | 0.678 | 0.00 | 0.358 |
| `152127_422` | 20 | 300/300 | 99% | 0.73 | 0.704 | 0.704 | 0.63 | 0.704 |
| | 55 | 300/300 | 100% | 0.74 | 0.649 | 0.648 | 0.66 | 0.649 |
| | 90 | 300/300 | 100% | 0.76 | 0.597 | 0.597 | 0.71 | 0.598 |
| | 125 | 300/300 | 100% | 0.76 | 0.598 | 0.600 | 0.69 | 0.598 |
| | 160 | 300/300 | 100% | 0.76 | 0.677 | 0.677 | 0.66 | 0.677 |
| `153313_389` | 2 | 300/300 | 99% | 0.50 | 0.880 | 0.883 | 0.43 | 0.881 |
| | 27 | 300/300 | 100% | 0.54 | 0.789 | 0.789 | 0.47 | 0.788 |
| | 52 | 300/300 | 100% | 0.60 | 0.703 | 0.703 | 0.53 | 0.702 |
| | 77 | 299/300 | 100% | 0.58 | 0.698 | 0.697 | 0.51 | 0.697 |
| | 102 | 300/300 | 100% | 0.58 | 0.710 | 0.711 | 0.51 | 0.709 |

The apparent radius in frame 1 is about 385 px on `150843_814`, 267 px on `152127_422` (the same as section 2), and 237 px on `153313_389`. DIS keeps every grid point (177–300, depending on the disc). Its inlier share follows KLT’s, including 55% on `150843_814` at 55 s. Its NCC is 0.02–0.07 below KLT on every episode.

**What this shows:**

- **KLT at 2 s steps holds on all 15 windows.** It keeps essentially every point. Its NCC stays with DIS, far above the no-motion baseline, and its ω matches DIS on every window. The largest gap is 0.005 °/s (`150843_814` at 55 s), under 1% of the rate. That is the opposite of the full-rate KLT drift in section 6, where NCC fell to 0.27 and ω sat 6% low while RANSAC still said 98%.
- **The rate is not steady.** Inside one video it moves by about 0.2 °/s across the recording: 0.68–0.84 on `150843_814`, 0.60–0.70 on `152127_422`, 0.70–0.88 on `153313_389`. The 8.6 minute period in section 6 is the rate of one window. Both trackers follow the same changes, which is what Check 5 is for. The window of `152127_422` from 20 s repeats the first run: ω is 0.704 at +20 s, against 0.703 at +18 s in section 6.
- **NCC is lower on `153313_389` (0.50–0.60) for every method together**, and lowest on the window with the highest rate (0.88 °/s). That is the shared, slow loss of match as the surface turns, not one method slipping.
- **The direct sphere fit agrees on `152127_422` and `153313_389`, and misses the texture on all five windows of `150843_814`.** There the globe is much closer. Direct NCC sits on the no-motion baseline and its ω (0.11–0.50 °/s) is far below the other two, while the fit also runs at 3–6 s per frame instead of about 0.3–1.4 s. DIS still agrees with KLT on that video, so the second method does not depend on the brightness fit.
- **On the close video the single-rotation test is less forgiving.** Inlier residuals are about 0.8–1.7 px instead of about 0.5–0.7 px, and the 55 s window keeps only 55–58% of points for both KLT and DIS. The kept points still match the texture and the two ω values still agree, so the dropped points are a shared geometric disagreement, not KLT drift.

**Recommendation, unchanged:** KLT at 2 s steps is the main tracker. DIS is the second method. The direct fit is a useful check when the globe is at the distance of the first clip, and it is not safe to trust on the close view in `150843_814`.

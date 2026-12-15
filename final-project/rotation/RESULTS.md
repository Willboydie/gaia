# First full rotation of `arducam_20261203_132427_818`

Ground truth is one turn: **360° in 464.766 s** (13,944 frames at 30.000 fps, indices 0…13943). The constant rate is **0.775 °/s**. Focal length is assumed to be 800 px.

The implied period is `360 × 464.766 / measured_angle`. A positive period error means the measured turn is short of 360°. A negative period error means the measured turn runs long.

KLT uses up to 300 Shi–Tomasi corners, a 21×21 Lucas–Kanade window, and a 0.5 px forward–backward gate. Points live on the inner 70% of the globe disc. A lookback sample is one optical-flow step from a reference 2 s earlier (60 frames), or from frame 0 during the first 2 s. The reported angle is the rotation at frame 60, plus the later per-frame rates. Overlapping 2 s angles are not summed.

## KLT step length

Sixteen slices of about 29 s, globe from the combined segmenter. NCC is the correspondence from the start of each slice to its end.

| Step | Angle | Error | Implied period | Period error | Mean NCC |
|---|---:|---:|---:|---:|---:|
| Every frame | 336.29° | −23.71° | 497.54 s | +7.05% | 0.123 |
| 0.25 s | 350.24° | −9.76° | 477.72 s | +2.79% | 0.500 |
| 0.5 s | 352.01° | −7.99° | 475.31 s | +2.27% | 0.540 |
| 1 s | 353.05° | −6.95° | 473.92 s | +1.97% | 0.554 |
| 2 s | 354.81° | −5.19° | 471.57 s | +1.46% | 0.564 |
| 4 s | 352.32° | −7.68° | 474.89 s | +2.18% | 0.595 |

The 2 s step is the closest of these six to 360°. Per-slice numbers are in `out/period/arducam_20261203_132427_818_klt_compare.json`.

![Interval error and NCC](out/period/arducam_20261203_132427_818_klt_error_ncc.png)

![Period error by interval](out/period/arducam_20261203_132427_818_klt_interval_error.png)

## Every frame, 2 s steps, and 2 s lookback

Same turn, globe from the AOTracker ellipse (`tracker.update` in `tests/tracker_test.py`). These degree totals are on a different centre estimate from the table above.

NCC is still slice start to slice end for the two restarted trackers. Lookback has no identity from the start of a slice, because points are recycled, so its NCC is the mean of the 2 s pairs inside the slice.

| Method | Angle | Error | Implied period | Period error | Mean NCC |
|---|---:|---:|---:|---:|---:|
| KLT every frame | 333.03° | −26.97° | 502.40 s | +8.10% | 0.123 |
| KLT every 2 s | 351.29° | −8.71° | 476.29 s | +2.48% | 0.565 |
| KLT every frame, 2 s lookback | 372.31° | +12.31° | 449.39 s | −3.31% | 0.935 |

![Three-way comparison](out/period/arducam_20261203_132427_818_three_way.png)

## 2 s lookback

### Sphere-fit centre, one scheduled replacement per frame

Wall time 784.6 s (56.3 ms/frame). Cumulative angle **372.01°** (+12.01°, implied 449.76 s, −3.23%). The 2 s step has median 1.62° (range 0.35° to 3.28° after the window is full).

![Angular change vs frame](out/lookback/arducam_20261203_132427_818_w2s_angle.png)

![Cumulative angle against a constant 360° turn](out/lookback/arducam_20261203_132427_818_w2s_cumulative.png)

The cumulative estimate finishes about 12° ahead of the constant-speed line. It is about 10° behind that line near frame 6707.

The FFT of the demeaned 2 s angular change (13,884 samples, Hann window) is a difference over a 2 s gap. A wobble that completes a whole number of cycles inside that window cancels, so the amplitude spectrum dips every 0.5 Hz, with peaks halfway between those dips (0.25 Hz, 0.75 Hz, …). Labeled low-frequency peaks on the figure are 463 s (0.27°), 231 s (0.26°), 25.7 s (0.13°), 13.2 s (0.15°), and 8.7 s (0.11°). About 56% of the power is below 0.05 Hz, 39% is between 0.05 Hz and 0.5 Hz, and 5% is above 0.5 Hz. The median amplitude above 1 Hz is about 0.001°.

![FFT of the 2 s angular change](out/lookback/arducam_20261203_132427_818_w2s_fft.png)

The first 300 frames of this run are in `out/lookback/arducam_20261203_132427_818_w2s_points_f300.mp4` (10 fps). Red is the one point scheduled to retire, green is a new corner, grey is every other live point. Frames can still gain several green points, because a forward–backward failure or a point leaving the inner disc frees extra slots, and those deaths were drawn grey.

Scheduled replacement was removed after that video. Later runs retire a point only when tracking fails or it leaves the inner 70% disc, and they refill that slot on the inner disc.

### AOTracker centre, full Kabsch

Centre is the ellipse from `AOTracker.update`. No scheduled retirement. Wall time 39.3 min. A stall about 50–60 s into the clip inflated the Kabsch average; the first 50 s ran near 82 ms/frame. The angle is still the Kabsch result.

| Section | Mean | Share |
|---|---:|---:|
| Segmentation and centre | 11.47 ms | 6.8% |
| Disc from the ellipse | 0.35 ms | 0.2% |
| KLT, 2 s lookback | 17.45 ms | 10.4% |
| Kabsch | 135.84 ms | 80.7% |
| Replace lost points | 3.15 ms | 1.9% |
| **Total** | **168.27 ms** | |

Accuracy: **369.02°** (+9.02°, implied 453.40 s, −2.44%). Mean rate 0.789 °/s against 0.775 °/s.

### Saved vector pairs, prediction only

The same tracker-centre lookback, with the lifted pairs stored (`pair0`, `pair1` in `arducam_20261203_132427_818_w2s_pairs.npz`). No RANSAC: one Kabsch updates the rotation, and the previous rotation advanced by ω Δt is only scored.

Wall time 6.6 min, 28.0 ms/frame.

| Section | Mean | Share |
|---|---:|---:|
| Segmentation and centre | 9.49 ms | 33.9% |
| Disc from the ellipse | 0.25 ms | 0.9% |
| KLT, 2 s lookback | 13.78 ms | 49.2% |
| Kabsch | 1.06 ms | 3.8% |
| Replace lost points | 3.41 ms | 12.2% |
| **Total** | **27.99 ms** | |

Accuracy: **369.39°** (+9.39°, implied 452.95 s, −2.54%).

Agreement with the advanced rotation, at a 3 px gate: median **100%**, mean **99.56%**, minimum 0%, on 13,942 frames. 254 frames are below 99.5%, 103 below 90%, 69 below 50%, and 5 are at 0%.

![Agreement with the rotation advanced by ω Δt](out/lookback/arducam_20261203_132427_818_w2s_pairs_agree.png)

### Centre estimate: Task 2 against the cone fit

`full_rotation.mp4` is this recording, renamed. Every run: right-camera calibration, 2 s lookback, plain Kabsch, rotation vector projected on the running mean axis. Only the sphere centre changes (`--centre`).

| Centre | Projected angle | Error | Implied period error | Rate RMS | Plain Kabsch angle |
|---|---:|---:|---:|---:|---:|
| Cone fit (`_globe_fast`, now the default) | 360.40° | +0.40° | −0.11% | 0.1212 °/s | 375.89° |
| `task2.fit_ellipse` | 356.83° | −3.17° | +0.89% | 0.1153 °/s | 370.95° |
| `task2.moments_centroid` | 356.06° | −3.94° | +1.11% | 0.1154 °/s | 370.21° |

Moments and `fitEllipse` find the centre of the outline. Under perspective, that sits outward of the sphere's projected centre. The cone fit treats the rays through the outline as a cone around the ray to the sphere's centre, so it recovers the 3D centre directly. On 120 frames of the first minute, the 2D centres sit 4.8 px (max 5.9 px) from the cone-fit centre, almost all of it pointing away from the principal point. The 2D centres agree with each other to 0.004 px.

The cone fit takes the total turn from about −3.5° to +0.4°. The per-frame rate RMS is about 5% higher. The first 10 s alone had shown the opposite (0.091 against 0.126 °/s for the tracker centre), so a short clip is not enough to compare noise.

The cone run took 16.3 min (68.6 ms/frame), with 2.3 ms/frame for the cone fit and disc. Segmentation and KLT also ran at about twice their usual time, so the machine was loaded; re-time before quoting speed.

## Pipeline on the saved pairs

For each frame the previous rotation is advanced by ω Δt. If the share of pairs inside the pixel gate is at least the agreement level, that rotation is kept. Otherwise up to 50 two-point Kabsch samples run, and the search stops when agreement reaches the same level. A frame that never reaches it is logged, and the best sample is still used. On every accepted frame the rate is the angle of that rotation divided by the 2 s lookback, so keeping the stepped rotation inflates the integrated turn.

### Pixel gate, keep at 80%, stop RANSAC above 85%

| Gate | Angle | Error | Implied period | Period error | Kept | RANSAC | Never reached 85% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 px | 375.69° | +15.69° | 445.36 s | −4.18% | 8,835 | 5,107 | 746 |
| 2 px | 395.31° | +35.31° | 423.25 s | −8.93% | 12,636 | 1,306 | 61 |
| 3 px | 419.45° | +59.45° | 398.89 s | −14.17% | 13,194 | 748 | 61 |

At about 274 px radius, 1 px is 0.21° and 3 px is 0.63°. The looser gate keeps the stepped rotation more often and finishes further past 360°.

All three gates miss the opening frames. After the 2 s window starts, the 2 px and 3 px gates miss only frames 60–62. The 1 px gate misses 688 further frames in 62 bursts. The longest are 10842–10891 (50 frames), 11349–11397 (49), 7193–7238 (46), 3249–3288 (40), and 7373–7411 (39).

### Agreement level, gate fixed at 2 px

The same percentage accepts the stepped rotation and stops RANSAC.

| Agreement | Angle | Error | Implied period | Period error | Kept | RANSAC | Never reached |
|---|---:|---:|---:|---:|---:|---:|---:|
| 75% | 396.46° | +36.46° | 422.02 s | −9.20% | 12,697 | 1,245 | 61 |
| 85% | 393.69° | +33.69° | 425.00 s | −8.56% | 12,541 | 1,401 | 61 |
| 95% | 389.95° | +29.95° | 429.07 s | −7.68% | 12,098 | 1,844 | 61 |

95% is the closest of the three, still 30° long. It sends about 600 more frames to RANSAC than 75%. The 61 frames that never reach the level are the same at every setting: the opening, and frames 60–62. After that, 50 samples clear 95%.

The rate error for the 95% run, from the first full 2 s window to the end of the turn, sits above the constant 0.775 °/s for most of the rotation. It wanders from about −0.6 °/s to +0.8 °/s, with a short spike just after the window starts. That positive bias is the +29.95°.

![95% rate minus the mean ground-truth rate](out/lookback/arducam_20261203_132427_818_w2s_pairs_pipeline_agree95_omega_error.png)

## Second full rotation: `orange_floor6_full`

Level 6, right camera, 600 s at 1280×800. The frame-0 face returns after **425.37 s** (NCC 0.661, against 0.283 for `full_rotation`), so the mean rate is **0.846 °/s**. Run with right-camera calibration, cone-fit centre, 2 s lookback and 12,762 frames.

| Method | Angle | Error | Implied period | Period error |
|---|---:|---:|---:|---:|
| Projection on the running axis | 363.10° | +3.10° | 421.74 s | −0.85% |
| Plain Kabsch | 365.44° | +5.44° | 419.04 s | −1.49% |

The spin rate is not constant. The 2 s rate runs from 0.39 to 1.28 °/s, and the time for a full turn depends on the start frame, from 395 s to 435 s. The rate RMS against the constant rate (0.240 °/s) is therefore mostly real variation, not pipeline error.

The whole 600 s was also run, and 30 start frames between 0 and 160 s were each timed by their own similarity return. Over those turns the projection reads **+3.37° ± 0.35°** (+0.94%, range +2.80° to +4.14°), and plain Kabsch reads +5.13° on average. The turns overlap, so they are not independent, but the error is a steady bias rather than random drift. Its cause has not been found. These turns use the rate centred on each 2 s window, which gives +3.32° for the frame-0 turn instead of +3.10°.

![Rate, cumulative angle and multi-turn error](out/lookback/orange_floor6_full_accuracy.png)

The file holds about 10.7 real images per second, padded to 30 fps with repeated frames.

## Two synced views: level 0 and level 6

`3f v2 level 0 black` (taken to be the left camera) and `3f v2 level 6 orange` (right camera), each with its own calibration, cone-fit centre and 2 s lookback. The clips are taken to start at the same instant, and the 66.3 s they share is compared.

| | Level 0 | Level 6 | Level 0 − level 6 |
|---|---:|---:|---:|
| Mean rate | 0.910 °/s | 0.921 °/s | −0.011 °/s (−1.2%) |
| Angle turned | 60.36° | 61.15° | −0.79° |

| | RMS difference | Correlation |
|---|---:|---:|
| Per frame | 0.030 °/s | 0.72 |
| 10 s mean | 0.013 °/s | 0.97 |

The off-axis wobble confirms the sync (next section). The wobble seen by the two cameras lines up best at +0.03 s (R² 0.84), and offsets within about ±0.6 s fit almost as well. The short-term rate wobble had weakly suggested 2.3 s (correlation 0.40), which this rules out.

The level 0 clip also repeats about 64% of its frames. That probably explains its wider per-frame noise band.

![Level 0 against level 6](out/lookback/3f_v2_level0_vs_level6.png)

## Kabsch deviation against centre sway

Both synced pairs, each video tracked on its own: calibrated camera, cone-fit centre, 2 s lookback. Floor 2 and floor 6 were re-run for this, because their earlier runs used the tracker centre. The deviation is the angle between each frame's Kabsch rotation vector and the running spin axis. Pixels are those of the 1920×1080 edits.

| Video | Centre sway, peak to peak (x, y) | Median deviation | 95% of frames below |
|---|---:|---:|---:|
| Floor 2 | 16.2, 10.8 px | 12.9° | 24.3° |
| Floor 6 | 5.9, 1.7 px | 12.1° | 20.8° |
| Level 0 (black) | 7.6, 5.9 px | 4.4° | 8.3° |
| Level 6 (orange) | 6.2, 1.5 px | 4.9° | 10.3° |

![Floor 2 and floor 6 tracks](out/lookback/floor2_floor6_centre_axis.png)

![Level 0 and level 6 tracks](out/lookback/3f_v2_level0_level6_centre_axis.png)

The deviation follows how far the centre moves during the 2 s lookback, not where the centre is. It is largest as the globe swings through the middle and smallest at the ends of the swing.

R² below is the share of the off-axis rotation (both components) explained by a linear fit to the 2 s centre movement, from 10 s onwards. The chance level is the 95th percentile of the same fit after time-shifting the lower camera's sway by at least 5 s. The last column correlates the deviation angle with the size of the lower camera's 2 s movement.

| Deviation in | R², own sway | R², lower camera's sway | Chance level | Correlation with movement size |
|---|---:|---:|---:|---:|
| Floor 2 | 0.91 | same camera | 0.59 | 0.80 |
| Floor 6 | 0.44 | 0.95 | 0.62 | 0.84 |
| Level 0 | 0.72 | same camera | 0.59 | 0.51 |
| Level 6 | 0.53 | 0.91 | 0.67 | 0.84 |

The wobble is a real motion of the globe, not an error in the centre fit. The lower camera's sway predicts the upper camera's deviation, and the two cameras share no centre estimate. Both also measure off-axis rotation of similar size (upper/lower ratio 0.83 for floors 2 and 6, 1.09 for levels 0 and 6). The upper cameras see the globe side-on and miss its swing along their viewing direction, so their own sway explains less.

This supports projecting on the spin axis: the projection removes the tipping from the spin rate, while the plain Kabsch angle includes it.

Each clip covers only about three swings of roughly 22–25 s, so the chance level is high. Level 0 is the weakest case, and its repeated frames add noise.

![Off-axis rotation against sway](out/lookback/synced_pairs_sway_correlation.png)

## Spin rate against centre sway

The spin rate oscillates at the sway period (about 25 s), in step with the sway velocity. The oscillation is 2–8% of the mean rate. It does not cause the slow changes in rate over minutes.

The rate here is the Kabsch rotation vector projected on the mean axis of the clip. On the long recordings, the running axis gives the same coherence to within 0.01. Sway velocity is the centre movement over the same 2 s window. Sizes are peak values, taken as √2 times the standard deviation.

### Long recordings

Coherence is taken at 25 s, over 75 s blocks with 50% overlap, against sideways and depth sway together. Depth sway comes from the change in the globe's radius. The chance level is the 95th percentile with the phase of each block randomised. The size and share are for the 15–35 s band.

| Recording | Coherence | Chance level | Size of oscillation | Share of all rate variance |
|---|---:|---:|---:|---:|
| `full_rotation` (465 s) | 0.96 | 0.48 | ±0.060 °/s (±8%) | 12% |
| `orange_floor6_full` (600 s) | 0.60 (p ≈ 0.001) | 0.40 | ±0.015 °/s (±2%) | 0.2% |

With sideways sway alone, `orange_floor6_full` shows no link (coherence 0.08). That view is side-on, so swing along the viewing direction only shows in the radius.

### Synced pairs

The rates are low-passed at 5 s and a quartic trend is removed. The sway is the lower camera's. Chance levels come from time shifts of at least 5 s.

| Pair | Rate correlation between cameras | Chance level | R² of their mean rate on sway | Chance level | Size of oscillation |
|---|---:|---:|---:|---:|---:|
| Floor 2 / floor 6 | 0.85 | 0.28 | 0.93 | 0.64 | ±0.028 °/s (±4.5%) |
| Level 0 / level 6 | 0.69 | 0.37 | 0.82 | 0.60 | ±0.018 °/s (±2%) |

Both cameras of a pair see the same oscillation, and the difference between them does not follow the sway beyond chance (R² 0.35 against 0.44, and 0.26 against 0.31). It is therefore not one camera's centre-fit error.

The likely cause is the tipping described in the previous section. If the tipping is not exactly at right angles to the spin axis, part of it counts as spin; about 11° would be enough in `full_rotation`. This cannot be separated from the globe really speeding up and slowing down.

The oscillation averages out over whole swings, so it barely affects the full-turn angle. It does affect the rate quoted at a single moment.

The synced clips cover only about three swings, and their R² depends on the trend removed. With a quadratic or cubic trend it is 0.65 to 0.77, against chance levels of 0.54 to 0.68.

![Spin rate at the sway period against sway velocity](out/lookback/spin_rate_vs_sway.png)

## Slow oscillation of the spin rate

The spin rate drifts over minutes on every recording day, between about 0.44 and 1.21 °/s. The drift is irregular, with no single fixed period.

Nine recordings were measured, counting each synced pair once (the mean of its two cameras). Every run uses the cone-fit centre and a 2 s lookback, and the rate is the Kabsch rotation vector projected on the mean axis of the clip. `full_rotation` and `orange_floor6_full` were run over their whole 600 s. The 7 and 9 December clips are taken to be the left camera. A 40 s low-pass removes the 25 s sway, and the ranges below are after that filter.

| Recording | Length | Mean (°/s) | Slow range (°/s) | Total swing, % of mean |
|---|---:|---:|---:|---:|
| `full_rotation` | 600 s | 0.78 | 0.51–0.92 | 53% |
| `orange_floor6_full` | 600 s | 0.78 | 0.44–1.21 | 99% |
| `arducam_20261130_150843` | 200 s | 0.79 | 0.63–0.88 | 31% |
| `arducam_20261130_152127` | 200 s | 0.67 | 0.59–0.74 | 22% |
| `arducam_20261207_191524` | 80 s | 0.88 | 0.61–1.07 | 52% |
| `arducam_20261209_142611` | 80 s | 0.90 | 0.82–0.94 | 14% |
| `arducam_20261209_143122` | 80 s | 1.01 | 0.84–1.12 | 28% |
| Floor 2 / floor 6 | 69 s | 0.63 | 0.53–0.84 | 49% |
| Level 0 / level 6 | 66 s | 0.92 | 0.84–0.96 | 14% |

![Slow oscillation in every recording](out/lookback/slow_oscillation.png)

### Timing

In the two long recordings, neighbouring peaks (or neighbouring dips) are 121 to 269 s apart, with a median of 156 s. Turning points count when their prominence is at least 0.03 °/s. These bumps ride on a slower swing of very roughly 6 to 13 minutes.

The fitted period depends on the model, so none of these is a measured period:

| Model | `full_rotation` | R² | `orange_floor6_full` | R² |
|---|---:|---:|---:|---:|
| One sine | 482 s | 0.44 | 582 s | 0.78 |
| One sine and a linear trend | 365 s | 0.54 | 730 s | 0.81 |
| Two sines | 503 s and 236 s | 0.63 | 564 s and 171 s | 0.89 |
| Two sines and a linear trend | 348 s and 197 s | 0.79 | 765 s and 162 s | 0.94 |

The rate changes by up to 0.44 °/s per minute in `full_rotation` and 0.65 °/s per minute in `orange_floor6_full`. The fastest change is in `arducam_20261207_191524`, which falls from 1.07 to 0.61 °/s in about a minute.

### Is it real?

- Both cameras of each synced pair see the same slow change: correlation 0.999 for floors 2 and 6 and 0.990 for levels 0 and 6, with RMS differences of 0.009 and 0.013 °/s.
- It is not tied to the globe's surface, so it is not a texture effect. About a quarter of the globe passes the camera twice in each long recording. The same side passes at rates up to 0.18 °/s apart in `full_rotation` and 0.58 °/s apart in `orange_floor6_full`.

The cause is not known.

### Limits

- The long recordings cover only one or two of the slower swings. Pinning down a period would need a continuous recording of about an hour.
- The shorter clips catch part of a swing, so their ranges are minimums. The small change in `arducam_20261209_142611` could be leftover sway.
- A short clip does not give the long-run mean rate. Clip means run from 0.63 to 1.01 °/s, while both 600 s recordings average 0.78 °/s.

## Lighting and image quality

The tracking copes with most moderate changes in lighting and image quality, with rate errors under 3%. The weak point is finding the globe in the first frames: a bad start that did not correct itself made the rate read 10 to 22% low, and nothing in the output flags it.

### Image properties of the two full rotations

Sampled every 5 s over the 600 s of each recording. Brightness is on a 0 to 255 scale, and "globe" means the inner 70% of the disc unless stated.

| | `full_rotation` | `orange_floor6_full` |
|---|---:|---:|
| Globe brightness | 184 | 81 |
| Background brightness | 85 | 25 |
| Whole globe with a colour channel at 250 or more | 22% | 0% |
| Background at 16 or less | 4% | 48% |
| Noise on the globe (grey levels) | 2.1 | 5.3 |
| Surface texture divided by noise | 7.9 | 2.2 |
| Brightness slope across the inner globe, averaged over one turn | 4% | 13% |
| Range of globe brightness after the first 10 s | 12% | 5% |

`full_rotation` is bright and partly overexposed. `orange_floor6_full` is dark and noisy but steadier.

`full_rotation` also darkens suddenly at about 451 s and 549 s, probably from automatic exposure. Tracked points fell from about 290 to 194 and 148, and recovered within about 3 s with no obvious jump in the rate.

### Degraded footage

The same 45 s of each recording (from 200 s) was degraded and run again. The error is the RMS difference of the 1 s averaged rate from the undegraded run, as a percentage of the mean rate. Lost frames are left out of the error.

| Change | `full_rotation` | `orange_floor6_full` |
|---|---:|---:|
| Brightness × 0.5 | 1.2% | 0.8% |
| Brightness × 0.25 | 3.7% | 96.5% (65% of frames lost) |
| Brightness × 0.1 | 12.8% | no usable rate (100% of frames lost) |
| Brightness × 1.5 | 1.8% | 0.6% |
| Brightness × 2.5 | 3.5% | 0.5% |
| Added noise, σ 5 | 2.4% | 0.6% |
| Added noise, σ 15 | 1.4% | 0.7% |
| Added noise, σ 30 | 10.4% | no usable rate (89% of frames lost) |
| Blur, σ 1.5 px | 2.1% | 0.6% |
| Blur, σ 3 px | 1.6% | 0.8% |
| Blur, σ 6 px | 4.2% | 3.0% |
| One side 50% darker | 2.2% | 0.6% |
| One side 80% darker | 1.6% | 1.4% |
| Brightness cycling by 30% over 10 s | 2.2% | 0.9% |
| Brightness cycling by 60% over 10 s | 2.1% (62% of frames lost) | 0.7% (63% of frames lost) |
| Lights halve over 1 s | 0.5% (6% of frames lost) | 0.5% (6% of frames lost) |
| 10 images per second | 0.3% | 0.8% |
| 5 images per second | 0.5% | 0.9% |
| 2 images per second | 1.0% | 1.2% |
| JPEG quality 10 | 2.4% | 0.9% |
| Brightness × 0.44, noise σ 5 and 10 images per second | 30.6% | 2.0% |

![Lighting and robustness of both full rotations](out/lookback/lighting_robustness.png)

- **Darkness:** tracking works with the globe at a brightness of about 40 and breaks down at about 20.
- **Overexposure:** at × 2.5, `full_rotation` keeps only about 12 of its 300 points, so it is close to failing despite the small error.
- **Changing light:** this matters more than uneven light. The tracker compares images 2 s apart, so it drops points when the brightness changes a lot in between.
- **Last row:** the large `full_rotation` error comes from a bad start. The globe centre was about 20 px out for almost the whole run.

### Starting detection

The globe detection was started fresh at 24 times in each recording and compared with the full run after 2 s. A start counts as bad when the centre is more than 5 px out or the radius more than 2% out.

| Footage | `full_rotation` | `orange_floor6_full` |
|---|---:|---:|
| As recorded | 2 of 24 | 1 of 24 |
| Brightness × 0.5 | 1 of 24 | 0 of 24 |
| Brightness × 0.25 | 7 of 24 | 10 of 24 |
| Added noise, σ 5 | 2 of 24 | 0 of 24 |
| Added noise, σ 15 | 1 of 24 | 0 of 24 |
| Brightness × 0.44 and noise σ 5 | 2 of 24 | 0 of 24 |

The pipeline was then run on the original footage from the three bad starts. All three still tracked about 290 of 300 points.

| Start | Length | Rate from 3 s on | Rate from 5 s on |
|---|---:|---:|---:|
| `full_rotation`, 60 s | 60 s | −5.9% | −0.2% |
| `full_rotation`, 565 s | 35 s | −10.4% | −9.7% |
| `orange_floor6_full`, 590 s | 10 s | −20.6% | −22.0% |

Rates are against the full run. The first start corrected itself: the centre came back to about 3 px within 3 s. Its rate was badly wrong, even negative, until about 5 s, because the 2 s lookback still used the early centres, and then matched the full run. The other two stayed about 17 to 34 px out until the clip ended, with the radius 5 to 9% too large, and their rates stayed low.

The other results in this file are not affected. The fitted circle was checked in all 11 runs behind them, and each one sits on the globe.

### Limits

- Errors are relative to the undegraded run, not to the true rate, and come from one 45 s section of each recording.
- Darkening recorded video only approximates filming in low light.
- The pipeline has not been changed to catch a bad start.

## Files

| Result | Path |
|---|---|
| Interval comparison | `out/period/arducam_20261203_132427_818_klt_compare.json` |
| Three-way comparison | `out/period/arducam_20261203_132427_818_three_way.json` |
| Lookback series (scheduled retirement) | `out/lookback/arducam_20261203_132427_818_w2s.npz` |
| Tracker-centre lookback | `out/lookback/arducam_20261203_132427_818_w2s_tracker.json` |
| Pairs and prediction agreement | `out/lookback/arducam_20261203_132427_818_w2s_pairs.npz` |
| Pixel-gate pipeline | `out/lookback/arducam_20261203_132427_818_w2s_pairs_pipeline.json` |
| Agreement-level pipeline | `out/lookback/arducam_20261203_132427_818_w2s_pairs_pipeline_agree.json` |
| Point animation, first 300 frames | `out/lookback/arducam_20261203_132427_818_w2s_points_f300.mp4` |
| Cone-fit centre lookback | `out/lookback/full_rotation_w2s_calibrated_cone.json` |
| Task 2 centres, lookback | `out/lookback/full_rotation_w2s_calibrated_moments.json`, `out/lookback/full_rotation_w2s_calibrated_ellipse.json` |
| Second full rotation, similarity period | `out/period/orange_floor6_full_similarity.npz` |
| Second full rotation, lookback | `out/lookback/orange_floor6_full_w2s_calibrated_cone.json` |
| Second full rotation, 30 turns | `out/lookback/orange_floor6_full_accuracy.json` |
| Level 0 against level 6 | `out/lookback/3f_v2_level0_vs_level6.json` |
| Centre and axis deviation, summary | `out/lookback/synced_pairs_centre_axis.json` |
| Centre and axis deviation, per frame | `out/lookback/*_centre_axis.csv` |
| Deviation against sway | `out/lookback/synced_pairs_sway_correlation.json` |
| Spin rate against sway | `out/lookback/spin_rate_vs_sway.json` |
| Slow oscillation, summary | `out/lookback/slow_oscillation.json` |
| Slow oscillation, rate each second | `out/lookback/slow_oscillation.csv` |
| Lighting and robustness | `out/lookback/lighting_robustness.json` |

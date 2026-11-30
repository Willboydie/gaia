# Task 3 — Rotation Estimation Plan (Sphere-Model Point Tracking)

## Summary

Estimate the AO's angular velocity and rotation axis every frame. We track many surface points, lift them onto a 3D sphere model, and solve in closed form for the rotation that best maps past point directions onto current ones.

> **In plain terms:** put every tracked dot back onto the 3D ball, then find the single spin that best carries the old dots onto the new ones.

The method is built for **3e** (real-time, past frames only, a result every frame). The brief allows reusing it for 3b–3d, and it also feeds 3f.

---

## Why track positions, not patch deformation

The original idea was to infer rotation from how pixel patches deform over time. With a known sphere model, a patch's deformation is fully determined by its position on the sphere, so deformation carries no extra information. It is also a much weaker signal:

- Patch displacement rate ≈ R_px · ω · cos λ · cos φ
- Patch width change rate ≈ w · ω · tan φ
- Ratio of the two ≈ w / R_px. For a 20 px patch on a 400 px globe, deformation is **~20–50× smaller** than displacement.

Here λ is latitude, φ is longitude from the meridian facing the camera, and w is patch width.

Deformation only becomes large near the silhouette edge, which is where the image is least reliable. Conclusion: **use the sphere model to remove deformation, and measure displacement.** An affine-aware tracker can still be used to keep tracks alive as patches foreshorten.

Per-frame motion at the disc centre is 2π · R_px / (T · fps) pixels. With R_px = 400 and 30 fps, that is about 1.4 px at T = 60 s and about 0.3 px at T = 300 s. This is why we compare against keyframes rather than the previous frame (see Step 3).

---

## Pipeline

### Inputs (reused from earlier tasks)
- **Camera intrinsics K** from calibration
- **Per-frame AO mask** (Task 1), giving the disc centre and apparent radius (Task 2)

### Step 1 — Pixel → unit vector on the sphere
Work in the camera frame with the camera at the origin, and set the sphere radius R = 1. Scale cancels out of angular velocity.

1. **Ray through pixel:** **d** = normalise(K⁻¹ [u, v, 1]ᵀ)
2. **Sphere centre:** **C** = D · **ĉ**
   - **ĉ** is the ray through the projected sphere centre.
   - D = 1 / sin α, where α is the half-angle the silhouette spans.
   - Caveat: under perspective, the mask centroid is only approximately the projected centre. That's fine near the image centre. To be rigorous, fit an ellipse to the silhouette and use the axis of its cone.
3. **Near-side intersection:** t = (**d**·**C**) − √((**d**·**C**)² − |**C**|² + 1), giving **X** = t**d**
4. **Unit direction from the centre:** **n** = **X** − **C**

Recompute **C** every frame. This automatically removes the sideways translation caused by swing.

> **In plain terms:** shoot a line from the camera through the pixel, find where it first hits the ball, and record which way that spot faces from the ball's centre.

### Step 2 — Track and pair
- Detect well-textured points (e.g. Shi–Tomasi) inside the inner ~70% of the disc radius. Enforce a **spread across latitudes**, because points at a single latitude leave the axis poorly constrained.
- Track them with KLT (pyramidal Lucas–Kanade) to get pairs (**p**ᵢ, **q**ᵢ): a past direction and a current direction.

### Step 3 — Keyframe baseline
- Compare the current frame against a **keyframe ~1–2 s in the past**, not the previous frame, to get a usable signal-to-noise ratio. Past frames are allowed under 3e.
- Refresh the keyframe when too many tracks are lost or approach the silhouette edge.

### Step 4 — Solve for the rotation (Kabsch / Wahba)
Minimise Σ wᵢ |**q**ᵢ − **R** **p**ᵢ|². There is no translation term because all vectors are measured from the sphere centre.

1. H = Σ wᵢ **p**ᵢ **q**ᵢᵀ (a 3×3 matrix)
2. SVD: H = U Σ Vᵀ
3. **R** = V · diag(1, 1, det(V Uᵀ)) · Uᵀ. The det term rules out reflections.

Wrap the solve in **RANSAC**. The minimal sample is 2 point pairs. Fit, count inliers, then refit on all inliers. This rejects specular highlights, static reflections and bad tracks.

**Weights wᵢ:** downweight points near the silhouette edge, e.g. by the cosine of the angle between the surface normal and the viewing ray.

> **In plain terms:** line up the two clouds of arrows as well as possible using a pure spin. The SVD gives that spin in one shot, with no iteration.

### Step 5 — Extract outputs
- **Angle:** θ = arccos((tr **R** − 1) / 2)
- **Axis:** normalise (R₃₂ − R₂₃, R₁₃ − R₃₁, R₂₁ − R₁₂)
- **Angular velocity:** ω = θ / Δt, using the true timestamp gap
- **Period:** T = 2π / ω
- **Smoothing:** use a past-only filter (moving average or Kalman) for 3e

### Step 6 — Separate spin from swing
- **R** includes the small tilt from swinging.
- Project the rotation vector θ·**axis** onto the long-run mean axis to get the **spin** component.
- The residual is the **swing wobble**. Plot it over time and cross-reference with the centre trajectory from Task 2b.
- Note that the axis is in **camera coordinates**. Comparing it with true vertical needs the camera's orientation relative to gravity (extrinsics or an IMU). The speed |ω| does not.

---

## Mapping to subtasks

| Subtask | How it's met |
|---|---|
| **3a** Methodology | This pipeline, with justification from the deformation-vs-displacement analysis |
| **3b** Manual estimate | Timestamp landmark returns by eye, as a reference for the automatic result |
| **3c** Automatic (full video) | Run the pipeline. **Cross-check:** match frames ~one period apart, which directly tests "returns to original position" and catches drift from integrating ω |
| **3d** Faster than frame rate | Print `FPS: x / Processing time: y` per frame with visualisation off. KLT on ~100–200 points at reduced resolution plus a 3×3 SVD should be well under 33 ms |
| **3e** Real-time, per frame | Native design: past-only keyframes, an ω estimate every frame |
| **3f** Two views | **Side view:** full sphere-model pipeline. **Bottom view:** looking up at the pole, the spin is nearly an in-plane 2D rotation, so a 2D rotation fit (or log-polar phase correlation) is enough. Compare **\|ω\|**, which should match across views; axis directions differ per camera frame. Synchronise via a shared visual or audio event (e.g. a flash or clap) and report the residual offset |

---

## Alternative / fallback: lat–lon unwrap + phase correlation

If we assume the axis is vertical:

1. Resample the visible cap into a latitude–longitude map each frame using the sphere model.
2. Rotation then becomes a **pure horizontal shift**, measured with FFT phase correlation to sub-pixel accuracy.

**Pros:** very fast, robust, and a clean embodiment of "use the model to remove deformation."
**Cons:** doesn't model axis tilt or swing.

This is useful as a second method for comparison in the report.

---

## Risks and failure cases to demonstrate

| Risk | Effect | Mitigation |
|---|---|---|
| **Fixed lighting / specular highlights** | Shading doesn't rotate with the surface, so static features vote for ω = 0 | Mask highlights; use texture features; RANSAC; high-pass filter (alternative method) |
| **Silhouette edge** | Back-projection error grows without bound as rays graze the sphere | Restrict to inner ~70% of the radius; downweight near the edge |
| **Poles / clustered points** | Little motion near the pole; axis poorly constrained | Enforce spatial and latitude spread |
| **Sub-pixel per-frame motion** | Noisy ω | Keyframe baseline of 1–2 s; temporal filtering |
| **Swing** | Centre shift and slight tilt | Per-frame centre; spin/swing decomposition |
| **Textureless or changed AO** | Too few trackable features | Generic features rather than Gaia-specific templates; show this as a failure case |
| **Motion blur / exposure changes** | Lost tracks | Global-shutter camera, short exposure, consistent lighting |

---

## Dependencies and data to capture

- Camera calibration (intrinsics, and extrinsics if reporting the axis relative to gravity)
- Side-view and bottom-view videos recorded at the same time, with a sync event
- Long enough recordings to cover **several full rotations**, for manual reference and period cross-checking
- Per-frame timestamps (use real timestamps, not assumed fps)

## Report notes

- Cite Kabsch (1976) / Wahba's problem, Lucas–Kanade / Shi–Tomasi, and RANSAC.
- Per the brief, cite any LLM assistance used in developing the method.

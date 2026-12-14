from enum import Enum, auto
from types import SimpleNamespace
import cv2
import numpy as np
from .main import make_segmenter
from .preprocessing import Preprocessor, PreprocessData
from .ransac import EdgeMap, Ellipse, RansacSegmenter

# enums ==========
class FitMethod(Enum):
    PROFILE = auto()
    RANSAC = auto()


class MotionModel(Enum):
    SHIFT = auto()
    SIMILARITY = auto()
    ELLIPSE = auto()


class TrackerMode(Enum):
    NONE = auto()
    WAITING = auto()
    DETECT = auto()
    DETECT_NOT_FOUND = auto()
    DETECT_LOST = auto()
    DETECT_SUPPORT = auto()
    DETECT_JUMP = auto()
    TRACK = auto()

# tracker ==============
class AOTracker:
    def __init__(self,
                 detector=None,
                 max_side=480,
                 method=FitMethod.PROFILE,
                 model=MotionModel.SIMILARITY,
                 n_rays=120,
                 band=(0.9, 1.1),
                 iters=60,
                 roi_margin=1.3,
                 min_support=0.5,
                 alpha=0.8,
                 shape_alpha=0.01,
                 shape_tol=0.02,
                 max_jump=0.15,
                 search=1.0,
                 min_shift=0.05,
                 min_match=0.5,
                 redetect_every=0,
                 retry_every=15,
                 seed=0
                 ):
        """
        Args:
            detector: the detector to be used for initial segmentation and when the AO is lost
            max_side: downsampling (length of longest side of the frame)

            method: how the outline is re-fitted each frame
                - FitMethod.PROFILE: default mode
                - FitMethod.RANSAC: older version for comparisons and testing
            model: what the tracker can change each frame
                - MotionModel.SHIFT: centre only
                - MotionModel.SIMILARITY: centre and size, keeping shape
                - MotionModel.ELLIPSE: all params (centre, axes, angle)

            n_rays: number of normals placed around the outline
            band: (min, max) the range in which edges are searched for as a ratio relative to the previous size of the ellipse

            iters: RANSAC iterations per frame (only used when method=FitMethod.RANSAC)
            roi_margin: region of interest - the part of the image around the ellipse which is actually processed (window size as a multiple of the ellipse)

            min_support: fraction of the normals which must find a good edge (otherwise AO is treated as lost)
            max_jump: a centre more than max_jump x the radius from the previous prediction is classed as erroneous, and a full detection runs

            alpha: each frame, the centre moves alpha x the distance to the new fit (1=no smoothing, 0.1=high smoothing)
            shape_alpha: same as alpha but for the shape of the ellipse rather than position
            shape_tol: how large a sustained size change has to be before the tracker starts ignoring shape_alpha, slowly ramping until it meets this value

            search: the AO's centre patch from the last frame is searched up to search x the radius away
            min_shift: predicted moves smaller than min_shift x radius are ignored
            min_match: a match score lower than this means the AO cannot be found and a full re-detection runs

            redetect_every: forces a full redetection every N frames (0=no regular redetects)
            retry_every: when nothing is found, the redetection will occur every retry_every frames

            seed: seed for the rngs

        """
        self.detector = detector or make_segmenter(seed)
        self.pre = Preprocessor(max_side=max_side)

        self.max_side = max_side
        self.roi_margin = roi_margin

        # data validation
        if not isinstance(method, FitMethod):
            raise ValueError(f"method must be a FitMethod, got {method!r}")
        if not isinstance(model, MotionModel):
            raise ValueError(f"model must be a MotionModel, got {model!r}")
        self.method = method
        self.model = model

        self.n_rays = n_rays
        self.clahe = cv2.createCLAHE(self.pre.clip, (self.pre.tiles, self.pre.tiles))
        self.ransac = RansacSegmenter(iters=iters, seed=seed)
        self.band = band
        self.min_support = min_support
        self.alpha = alpha
        self.shape_alpha = shape_alpha
        self.max_jump = max_jump
        self.shape_tol = shape_tol
        self._resize = 0.0              # running average of recent size changes (see _smooth)
        self.search = search
        self.min_shift = min_shift
        self.min_match = min_match
        self._tmpl = None               # last frame's centre patch (see _store_template)

        self.redetect_every = redetect_every
        self.retry_every = retry_every
        self.seed = seed

        self.ellipse = None             # current ellipse, at working resolution
        self.n = 0                      # frames seen
        self.mode = TrackerMode.NONE    # what the last update did
        self.support = None             # edge support of the last fit (None if no fit ran)

    def update(self, frame):
        """
        Process one frame
        Returns:
            (mask, ellipse): uint8 0/255 mask at frame size, and the ellipse in frame pixels (or None)
        """
        self.support = None

        # downsampling factor
        scale = min(1.0, self.max_side / max(frame.shape[:2]))

        # flags for redetection
        ao_is_lost = self.ellipse is None
        time_to_retry = self.n % self.retry_every == 0
        time_for_scheduled_redetect = bool(self.redetect_every) and self.n % self.redetect_every == 0

        # skip this frame if the AO is lost and this isn't a redetection frame
        if ao_is_lost and not time_to_retry: self.mode = TrackerMode.WAITING

        # redetect if this is a redetection frame
        elif ao_is_lost or time_for_scheduled_redetect:
            # redetect
            preprocessed = self.pre(frame)
            self._detect(preprocessed)

            # update flag if ellipse is found
            if self.ellipse is not None: self.mode = TrackerMode.DETECT

            # update flag if ellipse is not found
            else: self.mode = TrackerMode.DETECT_NOT_FOUND

        # otherwise, run tracking algorithm
        else:
            # predict the motion
            predicted = self._predict(frame, scale)

            # redetect if prediction failed
            if predicted is None:
                self._detect(self.pre(frame))
                self.mode = TrackerMode.DETECT_LOST

            # if prediction succeeded
            else:
                # save prediction
                self.ellipse = predicted

                # cut out the region of interest, and update the ellipse coords to match
                roi, (offset_x, offset_y) = self._prep_roi(frame, scale)
                local_ellipse = self._shift(self.ellipse, -offset_x, -offset_y)

                # run default tracking if method is profile
                if self.method == FitMethod.PROFILE: fitted_local, support = self._profile_fit(roi, local_ellipse)

                # run RANSAC if method is ransac
                elif self.method == FitMethod.RANSAC:
                    fixed_rng = np.random.default_rng(self.seed)
                    fitted_local = self.ransac._refine_band(roi, local_ellipse, self.band, fixed_rng)
                    support = EdgeMap(roi).support(fitted_local)

                # fail if there is an method yet to be implemented
                else:
                    raise ValueError(f"unhandled fit method: {self.method!r}")

                # trust the candidate if enough of the edges match
                if support >= self.min_support:
                    # back to image coordinate space
                    fitted = self._shift(fitted_local, offset_x, offset_y)

                    # run position and shape smoothing
                    smoothed = self._smooth(self.ellipse, fitted)

                # no result if candidate cannot be trusted
                else: smoothed = None

                self.support = support

                # save candidate if it's trustworthy
                if smoothed is not None:
                    self.ellipse = smoothed
                    self.mode = TrackerMode.TRACK

                # otherwise, redetect
                else:
                    self._detect(self.pre(frame))
                    if support < self.min_support:
                        self.mode = TrackerMode.DETECT_SUPPORT
                    else:
                        self.mode = TrackerMode.DETECT_JUMP

        # prepare for the next iteration
        self.n += 1
        self._store_template(frame, scale)
        return self._outputs(frame, scale)

    def reset(self):
        """
        Resets all fields
        """
        self.ellipse = None
        self.n = 0
        self.mode = TrackerMode.NONE
        self.support = None
        self._tmpl = None
        self._resize = 0.0

    def _detect(self, data:PreprocessData):
        """
        Runs detector
        """
        self.detector.segment(data)
        self.ellipse = self.detector.last_ellipse
        self._resize = 0.0

    # smoothing ==============
    @staticmethod
    def _canon(ell):
        """
        Same ellipse, written with w <= h and angle in [0, 180) so that two ellipses can be averaged
        """
        (cx, cy), (w, h), angle = ell

        # make w the shorter axis (swapping the axes rotates the description by 90 degrees)
        if w > h: w, h, angle = h, w, angle + 90
        return cx, cy, w, h, angle % 180

    def _smooth(self, prev, new):
        """
        Exponential moving average of the ellipse: centre with alpha, size / shape / angle with shape_alpha
        (ramping up towards 1 when the size changes steadily). Returns None if the centre jumps too far
        """
        # write both ellipses the same way
        prev_x, prev_y, prev_w, prev_h, prev_angle = self._canon(prev)
        new_x, new_y, new_w, new_h, new_angle = self._canon(new)

        # fail if the centre moved implausibly far
        mean_radius = (prev_w + prev_h) / 4
        centre_move = np.hypot(new_x - prev_x, new_y - prev_y)
        if centre_move > self.max_jump * mean_radius: return None

        # shortest angle difference, in [-90, 90)
        angle_change = (new_angle - prev_angle + 90) % 180 - 90

        # running average of the relative size change (a real change persists, noise averages out)
        size_residual = (new_w + new_h) / max(prev_w + prev_h, 1e-6) - 1
        self._resize = 0.5 * self._resize + 0.5 * size_residual

        # ramp from 0 (no sustained change) to 1 (sustained change >= shape_tol)
        if self.shape_tol > 0: ramp = min(1.0, abs(self._resize) / self.shape_tol)
        else: ramp = 0.0

        # blend rates: shape follows slowly unless it is steadily changing
        centre_rate = self.alpha
        shape_rate = self.shape_alpha + (1 - self.shape_alpha) * ramp

        # move each parameter part of the way towards the new fit
        smoothed_x = prev_x + centre_rate * (new_x - prev_x)
        smoothed_y = prev_y + centre_rate * (new_y - prev_y)
        smoothed_w = prev_w + shape_rate * (new_w - prev_w)
        smoothed_h = prev_h + shape_rate * (new_h - prev_h)
        smoothed_angle = (prev_angle + shape_rate * angle_change) % 180
        return ((smoothed_x, smoothed_y), (smoothed_w, smoothed_h), smoothed_angle)

    # fitting ==============
    def _profile_fit(self, roi, ell):
        """
        Edge-profile tracking (RAPiD-style). Searches along the normals of ell for the strongest brightness
        change (sub-pixel), then robustly fits the motion model to those points
        Returns:
            (fitted ellipse, support = fraction of normals with a good edge)
        """
        # rename for clarity
        (cx, cy), (w, h), angle_deg = ell
        semi_a = w / 2
        semi_b = h / 2
        theta = np.deg2rad(angle_deg)
        mean_radius = (semi_a + semi_b) / 2

        # points evenly spaced around the outline
        t = np.linspace(0, 2 * np.pi, self.n_rays, endpoint=False)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        outline_x = cx + semi_a * np.cos(t) * cos_theta - semi_b * np.sin(t) * sin_theta
        outline_y = cy + semi_a * np.cos(t) * sin_theta + semi_b * np.sin(t) * cos_theta

        # outward unit normals (gradient of x^2/a^2 + y^2/b^2, then rotated by theta)
        normal_x_unrot = np.cos(t) / semi_a
        normal_y_unrot = np.sin(t) / semi_b
        normal_x = normal_x_unrot * cos_theta - normal_y_unrot * sin_theta
        normal_y = normal_x_unrot * sin_theta + normal_y_unrot * cos_theta
        normal_length = np.hypot(normal_x, normal_y)
        normal_x = normal_x / normal_length
        normal_y = normal_y / normal_length

        # sample each normal over +- band of the radius (at least 3 px), in 0.5 px steps
        reach = max(3.0, (self.band[1] - 1) * mean_radius)
        steps = np.arange(-reach, reach + 0.25, 0.5)
        sample_x = (outline_x[:, None] + steps[None] * normal_x[:, None]).astype(np.float32)
        sample_y = (outline_y[:, None] + steps[None] * normal_y[:, None]).astype(np.float32)

        # brightness profile along each normal (one row per normal), and whether each sample is usable
        profiles = cv2.remap(roi.smooth, sample_x, sample_y, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        in_interior = cv2.remap(roi.interior.astype(np.uint8), sample_x, sample_y, cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # edge strength along each normal (ignores polarity)
        edge_strength = np.abs(np.gradient(profiles, axis=1)) * (in_interior > 0)

        # strongest edge on each normal
        rows = np.arange(len(edge_strength))
        peak_index = edge_strength.argmax(1)
        peak = edge_strength[rows, peak_index]

        # parabolic sub-pixel refinement of each peak
        index_before = np.clip(peak_index - 1, 0, edge_strength.shape[1] - 1)
        index_after = np.clip(peak_index + 1, 0, edge_strength.shape[1] - 1)
        value_before = edge_strength[rows, index_before]
        value_after = edge_strength[rows, index_after]
        curvature = value_before - 2 * peak + value_after
        curvature_is_usable = np.abs(curvature) > 1e-6
        safe_curvature = np.where(curvature_is_usable, curvature, 1.0)    # avoid divide-by-zero
        frac = np.where(curvature_is_usable, 0.5 * (value_before - value_after) / safe_curvature, 0.0)

        # signed distance (px) from the old outline to the edge
        offset = steps[peak_index] + np.clip(frac, -1, 1) * 0.5

        # adaptive threshold: 30% of the median peak, at least 2
        if (peak > 0).any(): min_peak = max(2.0, 0.3 * np.median(peak[peak > 0]))
        else: min_peak = 2.0

        # a normal is good if its edge is strong, not at the end of the search, and on a usable pixel
        strong = peak > min_peak
        within_range = np.abs(offset) < reach - 0.5
        on_interior = in_interior[rows, peak_index] > 0
        good = strong & within_range & on_interior
        support = good.mean()

        # fail safely if there are too few good normals to fit
        if good.sum() < 10: return ell, support

        # full ellipse model: fit a fresh ellipse to the edge points
        if self.model == MotionModel.ELLIPSE:
            edge_points = np.column_stack([outline_x + offset * normal_x,
                                           outline_y + offset * normal_y])[good].astype(np.float32)
            return cv2.fitEllipse(edge_points), support

        # linearised model: offset_i ~ n_i . (dx, dy) + ds * (how far scale moves point i along n_i)
        radial = (outline_x - cx) * normal_x + (outline_y - cy) * normal_y
        if self.model == MotionModel.SHIFT: design = np.column_stack([normal_x, normal_y])
        else: design = np.column_stack([normal_x, normal_y, radial])
        design = design[good]
        target = offset[good]

        # robust least squares (IRLS, Huber weights): down-weight normals that disagree
        weights = np.ones(len(target))
        for _ in range(4):
            solution, *_ = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)
            residual = np.abs(target - design @ solution)
            tau = 1.5 * max(np.median(residual), 0.3)
            weights = np.where(residual <= tau, 1.0, tau / residual)

        # apply the motion (scale is 0 for the shift model)
        dx = solution[0]
        dy = solution[1]
        if len(solution) > 2: ds = solution[2]
        else: ds = 0.0
        fitted = ((cx + dx, cy + dy), (w * (1 + ds), h * (1 + ds)), angle_deg)
        return fitted, support

    def _prep_roi(self, frame, scale):
        """
        Tracking-only preprocessing of a window around the current ellipse:
        grey -> CLAHE -> blur -> Canny + Sobel (no white balance / colour)
        Returns:
            (data-like object in window coords, window offset at working scale)
        """
        frame_h, frame_w = frame.shape[:2]
        (cx, cy), (w, h), _ = self.ellipse

        # square window of roi_margin x the ellipse, in frame pixels, clamped to the frame
        half = self.roi_margin * max(w, h) / 2 / scale
        x0 = int(max(0, cx / scale - half))
        x1 = int(min(frame_w, cx / scale + half))
        y0 = int(max(0, cy / scale - half))
        y1 = int(min(frame_h, cy / scale + half))

        # crop, then downscale to working resolution
        crop = frame[y0:y1, x0:x1]
        if crop.ndim == 2: crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        if scale < 1: crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # contrast-enhanced, blurred greyscale and its edges
        grey = self.clahe.apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        blurred = cv2.GaussianBlur(grey, (5, 5), 1.5)
        edges = cv2.Canny(blurred, *self.pre.canny)

        # ignore edges at black padding
        border = self.pre.border
        valid = (crop.max(axis=2) > self.pre.pad_thresh).astype(np.uint8)
        interior = cv2.erode(valid, np.ones((2 * border + 1, 2 * border + 1), np.uint8))

        # ...and at the real frame border (erode doesn't do this, and the window's own edges aren't real edges)
        crop_h, crop_w = interior.shape
        if y0 == 0: interior[:border] = 0
        if y1 == frame_h: interior[crop_h - border:] = 0
        if x0 == 0: interior[:, :border] = 0
        if x1 == frame_w: interior[:, crop_w - border:] = 0
        interior = interior.astype(bool)
        edges[~interior] = 0

        # data-like object with the attributes EdgeMap / RansacSegmenter expect
        smooth = blurred.astype(np.float32)
        roi = SimpleNamespace(
            edges=edges,
            interior=interior,
            L=grey,
            smooth=smooth,
            gx=cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
            gy=cv2.Sobel(smooth, cv2.CV_32F, 0, 1),
        )
        window_offset = (x0 * scale, y0 * scale)
        return roi, window_offset

    # motion prediction ==============
    def _patch_geometry(self, scale):
        """
        Size of the AO's centre patch used for motion prediction
        Returns:
            (half width of the patch, AO radius, downscale for matching), all in frame pixels
        """
        (_, _), (w, h), _ = self.ellipse
        radius = min(w, h) / 2 / scale
        half = 0.6 * radius
        coarse = min(1.0, 24.0 / max(half, 1.0))     # match on a patch about 48 px across
        return half, radius, coarse

    @staticmethod
    def _grey(frame, x0, y0, x1, y1, coarse):
        """
        Greyscale crop of the frame, downscaled by coarse
        """
        # skip pixels cheaply first, then resize properly to the exact size
        step = max(1, int(0.5 / coarse))
        crop = frame[y0:y1:step, x0:x1:step]
        target_w = max(1, round((x1 - x0) * coarse))
        target_h = max(1, round((y1 - y0) * coarse))
        crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

        if crop.ndim == 3: return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return crop

    def _store_template(self, frame, scale):
        """
        Saves the AO's centre patch from this frame, to find it again in the next one
        """
        self._tmpl = None

        # nothing to store if the AO is lost or prediction is off
        if self.ellipse is None or not self.search: return

        # patch around the centre, in frame pixels
        frame_h, frame_w = frame.shape[:2]
        (cx, cy), _, _ = self.ellipse
        half, _, coarse = self._patch_geometry(scale)
        x0 = int(round(cx / scale - half))
        y0 = int(round(cy / scale - half))
        x1 = int(round(cx / scale + half))
        y1 = int(round(cy / scale + half))

        # skip patches that are cut off or too small to match reliably
        patch_leaves_frame = x0 < 0 or y0 < 0 or x1 > frame_w or y1 > frame_h
        patch_too_small = x1 - x0 < 8
        if patch_leaves_frame or patch_too_small: return

        self._tmpl = (self._grey(frame, x0, y0, x1, y1, coarse), coarse)

    @staticmethod
    def _parabola_offset(value_before, value_peak, value_after):
        """
        Sub-pixel offset of a peak from its two neighbours (vertex of the fitted parabola)
        """
        curvature = value_before - 2 * value_peak + value_after
        if abs(curvature) > 1e-6: return 0.5 * (value_before - value_after) / curvature
        return 0.0

    def _predict(self, frame, scale):
        """
        Predicts where the ellipse has moved by template-matching last frame's centre patch
        Returns:
            the shifted ellipse, the unchanged ellipse (no template / tiny move), or None if the AO can't be found
        """
        # no prediction without a template
        if self._tmpl is None: return self.ellipse
        template, coarse = self._tmpl

        # search window: the patch plus search x the radius in every direction
        frame_h, frame_w = frame.shape[:2]
        (cx, cy), _, _ = self.ellipse
        half, radius, _ = self._patch_geometry(scale)
        reach = half + self.search * radius
        x0 = int(max(0, cx / scale - reach))
        y0 = int(max(0, cy / scale - reach))
        x1 = int(min(frame_w, cx / scale + reach))
        y1 = int(min(frame_h, cy / scale + reach))
        window = self._grey(frame, x0, y0, x1, y1, coarse)

        # no prediction if the window is cut down too far by the frame edge
        if window.shape[0] <= template.shape[0] or window.shape[1] <= template.shape[1]: return self.ellipse

        # best match, failing if it is too weak
        match = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, best_score, _, (best_x, best_y) = cv2.minMaxLoc(match)
        if best_score < self.min_match: return None

        # sub-pixel refinement of the match position
        if 0 < best_x < match.shape[1] - 1:
            best_x += self._parabola_offset(match[best_y, best_x - 1], match[best_y, best_x],
                                            match[best_y, best_x + 1])
        if 0 < best_y < match.shape[0] - 1:
            column = int(best_x)
            best_y += self._parabola_offset(match[best_y - 1, column], match[best_y, column],
                                            match[best_y + 1, column])

        # new centre in frame pixels, then the move at working scale
        new_cx_frame = x0 + (best_x + template.shape[1] / 2) / coarse
        new_cy_frame = y0 + (best_y + template.shape[0] / 2) / coarse
        dx = (new_cx_frame - cx / scale) * scale
        dy = (new_cy_frame - cy / scale) * scale

        # ignore tiny moves (they're mostly matching noise)
        if np.hypot(dx, dy) < self.min_shift * radius * scale: return self.ellipse
        return self._shift(self.ellipse, dx, dy)

    # helpers ==============
    @staticmethod
    def _shift(ell, dx, dy):
        """
        Translates an ellipse
        """
        (cx, cy), size, angle = ell
        return ((cx + dx, cy + dy), size, angle)

    def _outputs(self, frame, scale):
        """
        Mask and ellipse at frame size
        """
        frame_h, frame_w = frame.shape[:2]

        # empty mask if nothing is tracked
        if self.ellipse is None: return np.zeros((frame_h, frame_w), np.uint8), None

        # back to frame pixels
        ellipse_frame = Ellipse.scale(self.ellipse, 1 / scale)
        mask = Ellipse.fill(ellipse_frame, (frame_h, frame_w)).astype(np.uint8) * 255
        return mask, ellipse_frame
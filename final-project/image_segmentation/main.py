import json
from pathlib import Path
import cv2
import numpy as np
from .colour import AdaptiveGMM, ColourCues, GMMSegmenter
from .grabcut import GrabCutRefiner
from .parallel import run_jobs
from .preprocessing import preprocess, PreprocessData
from .ransac import EdgeMap, Ellipse, RansacSegmenter


class CombinedSegmenter:
    def __init__(self,
                 # segmenters
                 ransac:RansacSegmenter=None,
                 colour:ColourCues=None,
                 adaptive:AdaptiveGMM=None,
                 grabcut:GrabCutRefiner=None,

                 # used for swapping in and out methods
                 use_blue_prior=True,
                 use_clusters=True,
                 adapt_iters=1,
                 use_grabcut=True,


                 w_colour=1.0,
                 w_distinct=1.0,
                 w_edge=1.0,
                 contain_frac=0.95,
                 scale=1.0,
                 seed=0):
        """
        Args:
            use_blue_prior: use the earth blue and cloud maps to generate candidates
            use_clusters: generate candidates using k-means colour clusters
            adapt_iters: max number of adaptrive GMM loops
            use_gradcut: refine the boundary with GrabCut

            w_colour: selection weighting for colour contrast
            w_distinct: selection weight for colour distinctness
            w_edge: selection weight for how much an outline lies on an edge
            scale: the final ellipse is grown (>1) / shrunk (<1) about its centre before
        """
        self.ransac = ransac or RansacSegmenter(seed=seed)
        self.colour = colour or ColourCues(seed=seed)
        self.adaptive = adaptive or AdaptiveGMM(seed=seed)
        self.grabcut = grabcut or GrabCutRefiner(seed=seed)
        self.use_blue_prior = use_blue_prior
        self.use_clusters = use_clusters
        self.adapt_iters = adapt_iters
        self.use_grabcut = use_grabcut
        self.w_colour = w_colour
        self.w_distinct = w_distinct
        self.w_edge = w_edge
        self.contain_frac = contain_frac
        self.seed = seed
        self.scale = scale
        self.last_ellipse = None

    def segment(self, data, threaded:bool = True) -> np.ndarray:
        # setup
        rng = np.random.default_rng(self.seed)  # rng setup
        shape = data.L.shape                    # rename for clarity
        emap = EdgeMap(data)                    # used to score edge results
        self.last_ellipse = None

        # generate evidence maps
        maps = []   # used for storing evidence maps

        # add hand-crafted blues to the evidence map
        if self.use_blue_prior:
            blue = self.colour.blue(data)
            maps += [blue, self.colour.cloud(data, blue)]

        # add k-means regions to the maps
        region_maps = maps + (self.colour.clusters(data) if self.use_clusters else [])

        # multithread RANSAC
        self.ransac.hough(data)
        jobs = [lambda r: self.ransac.candidates(data, r)]
        jobs += [lambda r, m=m: self.colour.candidates(m, data, self.ransac, r) for m in region_maps]
        cands = run_jobs(jobs, rng, threaded)
        cands = [e for e in cands if self.ransac.plausible(e, shape)]

        # fail safely if no candidates were found
        if not cands:
            return np.zeros(shape, np.uint8)

        # select the best candidate and refine
        best_ellipse = self.select(cands, maps, data, emap)
        refined_ellipse = self.ransac.refine(data, best_ellipse, rng)

        # iteratively improve the candidates based on the results of the GMM model (although, by default, only 1 pass is completed)
        for _ in range(self.adapt_iters):
            # fit GMMs to the best candidate
            p = self.adaptive.probability(data, refined_ellipse, rng, threaded)

            # fail safely if no model was fitted
            if p is None: break

            # multithread RANSAC again to find new candidates based on the new colour models
            jobs = [lambda r: self.colour.candidates(p, data, self.ransac, r, thresh=self.adaptive.t)]
            cands = [refined_ellipse] + self.ransac.hough(data) + run_jobs(jobs, rng, threaded)
            cands = [e for e in cands if self.ransac.plausible(e, shape)]
            new = self.select(cands, maps + [p], data, emap)

            # refine if the new best ellipse has changed based on this new info
            if new is not refined_ellipse: new = self.ransac.refine(data, new, rng)

            # break early if the new ellipse overlaps almost completely with the new ellipse ( > 0.97 IoU)
            stable = Ellipse.iou(Ellipse.fill(new, shape), Ellipse.fill(refined_ellipse, shape)) > 0.97
            refined_ellipse = new
            if stable: break

        # format and return the result
        self.last_ellipse = refined_ellipse
        final_mask = self.finish(data, refined_ellipse)
        return final_mask

    def finish(self, data:PreprocessData, ell) -> np.ndarray:
        """
        Produces a mask from the final candidate's ellipse
        Args:
            data: the preprocessing data
            ell: an ellipse stored in opencv's rotated-rectangle format (a tuple containing the centre of the rectangle, the w and h of the rectangle, and the angle rotated by in degrees)
        """
        (c, (w, h), a) = ell

        # scale ellipse based on scaling parameter
        ell = (c, (w * self.scale, h * self.scale), a)

        # apply grabcut
        mask = (self.grabcut.refine(data, ell) if self.use_grabcut
                else Ellipse.fill(ell, data.L.shape) & data.valid)
        return mask.astype(np.uint8) * 255

    def select(self, cands, maps, data, emap):
        """
        Takes a list of candidate ellipses and returns the best one
        """
        shape = data.L.shape
        regions = [self._regions(e, data) for e in cands]

        # score each ellipse
        scores = []
        for e, (inside, ring) in zip(cands, regions):
            # find colour contrasts
            colour = max([self._contrast(m, inside, ring) for m in maps] or [0.0])

            # score based on colour contrast, how distinct a colour is, and whether an edge surrounds it    
            scores.append(self.w_colour * max(colour, 0.0)
                          + self.w_distinct * self._distinct(data, inside, ring)
                          + self.w_edge * emap.support(e))
            
        # prevent part of the globe beating the whole globe
        # downscale further (resolution can be less as only a rough containment guess is needed)
        downscale = 0.25
        step = int(1 / downscale)                          
        small_shape = (int(shape[0] * downscale) + 1,
                       int(shape[1] * downscale) + 1)

        # padding mask for the downsampled image
        valid_small = data.valid[::step, ::step]
        missing_rows = small_shape[0] - valid_small.shape[0]
        missing_cols = small_shape[1] - valid_small.shape[1]
        valid_small = np.pad(valid_small, ((0, missing_rows), (0, missing_cols)))   # pad with False

        # convert each ellipse into a mask
        candidate_masks = []
        for ellipse in cands:
            small_ellipse = Ellipse.scale(ellipse, downscale)               # downscale the ellipse (since the image has also been downscaled)
            mask = Ellipse.fill(small_ellipse, small_shape) & valid_small   # generate mask from ellipse
            candidate_masks.append(mask.ravel())                            # save the mask
        candidate_areas = [mask.sum() for mask in candidate_masks]          # count number of pixels in mask

        # compare for each ellipse
        final_scores = list(scores)                         # copy array so that original isnt changed
        for i, mask_i in enumerate(candidate_masks):        # check each possible "child"...
            for j, mask_j in enumerate(candidate_masks):    # ...against all possible "parents"
                
                if i == j: continue # don't compare against itself

                # cheap checks first
                SCALE_THRESHOLD = 1.2
                OVERLAP_THRESHOLD = 0.9
                j_is_bigger = candidate_areas[j] > SCALE_THRESHOLD * candidate_areas[i] # the parent should be at least SCALE_THRESHOLD bigger than the child
                j_scores_similar = scores[j] >= self.contain_frac * scores[i]           # the parent should contain at least contain_frac of the child

                # expensive check last: is i (almost) entirely inside j
                if not (j_is_bigger and j_scores_similar): continue             # skip expensive check if the cheap checks failed
                overlap = np.count_nonzero(mask_i & mask_j)                     # count number of pixels which overlap
                i_inside_j = overlap >= OVERLAP_THRESHOLD * candidate_areas[i]  # represent count as percentage
                
                # if so, make it so that i can never win
                if i_inside_j:
                    final_scores[i] = -np.inf
                    break   # finding the same child candidate twice would have no further effect, so move to the next child candidate

        # return the best candidate
        best_index = int(np.argmax(final_scores))
        return cands[best_index]

    @staticmethod
    def _regions(ell, data):
        """
        Finds the indices within the ellipse, as well as a small ring outside it for the contrast
        and distinctness checks
        """
        # rename for ease-of-use
        image_height, image_width = data.L.shape
        (centre_x, centre_y), (axis_w, axis_h), angle = ell

        # crop image to just the region around the ellipse
        longest_semi_axis = max(axis_w, axis_h) / 2
        half_width = 1.3 * longest_semi_axis + 2
        x0 = int(max(0, centre_x - half_width))
        x1 = int(min(image_width, centre_x + half_width))
        y0 = int(max(0, centre_y - half_width))
        y1 = int(min(image_height, centre_y + half_width))

        # return empty arrays if ellipse is outside the image
        if x1 <= x0 or y1 <= y0: return np.empty(0, int), np.empty(0, int)

        # express the ellipse relative to the crop's top-left corner
        local_ellipse = ((centre_x - x0, centre_y - y0), (axis_w, axis_h), angle)
        crop_shape = (y1 - y0, x1 - x0)
        valid_crop = data.valid[y0:y1, x0:x1]

        # get the inner mask and the ringe just outside the ellipse
        inner_mask = Ellipse.fill(local_ellipse, crop_shape, 0.9) & valid_crop
        ring_mask = Ellipse.ring(local_ellipse, crop_shape, 1.1, 1.3) & valid_crop

        # convert back to image coords
        inner_indices = CombinedSegmenter._crop_to_img_coords(inner_mask, y0, x0, image_width)
        ring_indices = CombinedSegmenter._crop_to_img_coords(ring_mask, y0, x0, image_width)
        return inner_indices, ring_indices

    @staticmethod
    def _crop_to_img_coords(crop_mask, y0, x0, image_width):
        """
        Positions of the True pixels in a crop, as flat indices into the full image
        """
        rows, cols = np.nonzero(crop_mask)                   # positions within the crop
        rows, cols = rows + y0, cols + x0                    # shift back to full-image coordinates
        return rows * image_width + cols                     # convert
    
    @staticmethod
    def _contrast(prob, inside, ring) -> float:
        """
        How much more AO-like the evidence map is inside the ellipse than just outside it.
        Args:
            prob:   HxW evidence map
            inside: flat pixel indices of the inner disc
            ring:   flat pixel indices of the ring around it
        """
        # fail if the ellipse is entirely off the image
        if len(inside) == 0: return 0.0

        # lay the map out as one long row so the flat indices can pick pixels directly
        prob_flat = prob.ravel()

        mean_inside = prob_flat[inside].mean()

        # if the ellipse lies off the image, treat the surroundings as 0
        mean_ring = prob_flat[ring].mean() if len(ring) > 0 else 0.0

        # return the score as the difference between the two
        score = float(mean_inside - mean_ring)
        return score

    def _distinct(self, data, inside, ring, bins=(4, 8, 8)) -> float:
        """
        Hellinger distance between the inside and outside of the region 0 = identical colour mix, 1 = no colours in common.
        Args:
            bins: histogram bins for (L, a, b); must match the bins used to build data._q
        """
        # too few pixels for a meaningful histogram
        if len(inside) < 20 or len(ring) < 20: return 0.0

        # run distinctness with dummy params to generate the q attribute (a bit janky but oh well)
        if not hasattr(data, "_q"): self.colour.distinctness(data, ((0, 0), (1, 1), 0))

        # generate histogram
        bin_index_flat = data._q.ravel()            # one colour-bin index per pixel, flattened
        n_bins = int(np.prod(bins))                 # 4 * 8 * 8 = 256 colour bins

        # count how many pixels fall in each colour bin, inside vs in the ring
        hist_inside = np.bincount(bin_index_flat[inside], minlength=n_bins).astype(np.float64)
        hist_ring = np.bincount(bin_index_flat[ring], minlength=n_bins).astype(np.float64)

        # normalise the counts into probability distributions (each sums to 1)
        dist_inside = hist_inside / hist_inside.sum()
        dist_ring = hist_ring / hist_ring.sum()

        # bhattacharyya coefficient giving the overlap between the two distributions (1 = identical, 0 = no overlap)
        overlap = np.sqrt(dist_inside * dist_ring).sum()

        # turn the overlap into a hellinger distance (0 = same, 1 = completely different)
        hellinger = float(np.sqrt(max(0.0, 1.0 - overlap)))
        return hellinger

# ==========================
# stuff for running and tuning with tests 

# name: (attribute path on CombinedSegmenter, stage, description). "final" parameters
# only affect the last stage (cheap to sweep); "full" ones change the whole search.
PARAMS = {
    "scale":        ("scale", "final", "final ellipse grown/shrunk (ROC knob)"),
    "gmm_t":        ("adaptive.t", "full", "adaptive GMM: P(AO) threshold for colour candidates"),
    "band":         ("grabcut.band", "final", "GrabCut freedom: band = (1-w, 1+w) x ellipse"),
    "min_iou":      ("grabcut.min_iou", "final", "GrabCut kept only if IoU with ellipse >= this"),
    "window":       ("grabcut.window", "final", "GrabCut context window x ellipse size"),
    "w_colour":     ("w_colour", "full", "selection weight: colour contrast"),
    "w_distinct":   ("w_distinct", "full", "selection weight: colour distinctness"),
    "w_edge":       ("w_edge", "full", "selection weight: edge support"),
    "contain_frac": ("contain_frac", "full", "drop a candidate inside a larger one scoring >= this x"),
    "fg_scale":     ("adaptive.fg_scale", "full", "adaptive GMM: AO colours from inside this x ellipse"),
    "bg_scale":     ("adaptive.bg_scale", "full", "adaptive GMM: background from outside this x ellipse"),
    "ransac_tol":   ("ransac.tol", "full", "RANSAC inlier tolerance (x radius)"),
    "radial_cos":   ("ransac.radial_cos", "full", "RANSAC: min |cos| gradient vs radial"),
}


def _owner(seg, name):
    *path, attr = PARAMS[name][0].split(".")
    for p in path:
        seg = getattr(seg, p)
    return seg, attr


def get_param(seg, name) -> float:
    obj, attr = _owner(seg, name)
    v = getattr(obj, attr)
    return round((v[1] - v[0]) / 2, 4) if name == "band" else float(v)   # band as half-width w


def set_param(seg, name, value) -> None:
    obj, attr = _owner(seg, name)
    old = getattr(obj, attr)
    setattr(obj, attr, (1 - value, 1 + value) if name == "band" else type(old)(value))


# Tuned parameters: tests/report_tests.py writes them here after a full run. If the
# file exists, segment() and the tracker use them; CombinedSegmenter() itself keeps
# the hand-picked defaults (so evaluations can still compare the two). Delete the
# file to go back to the hand-picked values.
PARAMS_FILE = Path(__file__).with_name("params.json")


def make_segmenter(seed: int = 0, params_file=PARAMS_FILE) -> CombinedSegmenter:
    """CombinedSegmenter with the tuned parameters from params_file, if it exists."""
    seg = CombinedSegmenter(seed=seed)
    if params_file and Path(params_file).exists():
        for k, v in json.loads(Path(params_file).read_text())["params"].items():
            set_param(seg, k, v)
    return seg


# ---------------------------------------------------------------- public API
SEGMENTER = make_segmenter()             # <- swap here


def segment(img: np.ndarray, seed: int = 0, return_ellipse: bool = False,
            colour_prior=None, threaded: bool = True):
    """img: HxWx3 BGR uint8 (or HxW grey).
    Returns HxW uint8 mask (255 = AO, 0 = background), same size as img.
    If return_ellipse: returns (mask, ellipse) where ellipse is
    ((cx, cy), (w, h), angle) in img pixels, or None if not found.
    colour_prior: accepted and ignored.
    threaded: multi-thread independent stages (identical output, faster on multi-core)."""
    H, W = img.shape[:2]
    data = preprocess(img)
    mask = SEGMENTER.segment(data, threaded=threaded)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if not return_ellipse:
        return mask
    ell = getattr(SEGMENTER, "last_ellipse", None)       # methods that fit one
    ell = Ellipse.scale(ell, 1 / data.scale) if ell is not None else Ellipse.of_mask(mask)
    return mask, ell

def set_colour_prior(p) -> None:   # stub: other tools call it behind optional flags
    pass
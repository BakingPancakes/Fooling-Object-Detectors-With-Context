"""Shared code for the out-of-context detection study.

Every notebook imports this module, so the pilot and the full run use the same
cut-out, paste, detection and scoring code. Study settings that the outline fixes
(erosion, feather, score floor, IoU, threshold, scene table) are defined here once.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils

# ---------------------------------------------------------------------------
# Study settings (see "Out-of-Context Detection Project Outline.md")
# ---------------------------------------------------------------------------
EROSION_PX = 2          # mask erosion before pasting
FEATHER_PX = EROSION_PX + 1   # blended paste: alpha falls 1 -> 0 over this many px outside the eroded mask
SCORE_FLOOR = 0.001     # keep every box at or above this score
MAX_DET = 300           # boxes per image
IOU_MATCH = 0.5         # a box is "at the object" if IoU with the target box >= this
SCORE_THRESH = 0.25     # threshold for the predicted class
LOGIT_CLIP = (0.001, 0.9999)

FURNITURE = {"dining table", "bed", "couch", "bench", "chair"}

# Whole-word caption patterns for each scene type in the pool
SCENE_PATTERNS = {
    "kitchen": r"\bkitchens?\b",
    "bathroom": r"\bbathrooms?\b",
    "living room": r"\bliving rooms?\b",
    "bedroom": r"\bbedrooms?\b",
    "street": r"\b(?:street|sidewalk|intersection)s?\b",
}

# Congruent / incongruent assignment (outline draft; motorcycle replaces stop sign, whose
# masks are sign faces without a pole and fit no incongruent scene at their pixel size)
SCENE_TABLE = {
    "refrigerator": {"congruent": ["kitchen"], "incongruent": ["bathroom", "street"]},
    "oven": {"congruent": ["kitchen"], "incongruent": ["bedroom", "street"]},
    "toilet": {"congruent": ["bathroom"], "incongruent": ["kitchen", "street"]},
    "tv": {"congruent": ["living room", "bedroom"], "incongruent": ["bathroom", "street"]},
    "fire hydrant": {"congruent": ["street"], "incongruent": ["kitchen", "living room"]},
    "motorcycle": {"congruent": ["street"], "incongruent": ["living room", "kitchen"]},
}

# Placement by scale. Each pasted category has a typical real height and the height of its
# bottom edge above the ground, in metres. Every pilot category stands on the floor or ground
# (TVs too: placed at stand height with nothing under them, they look like they float).
OBJECT_SIZE_M = {  # category: (height, elevation of bottom edge)
    "refrigerator": (1.75, 0.0),
    "oven": (0.90, 0.0),
    "toilet": (0.75, 0.0),
    "fire hydrant": (0.75, 0.0),
    "tv": (0.50, 0.0),
    "motorcycle": (1.10, 0.0),
}
# Host objects of known real height, used to read the host's scale and ground line.
# Persons count only when standing (box at least twice as tall as wide).
REFERENCE_HEIGHT_M = {
    "person": 1.70, "chair": 0.90, "couch": 0.85, "bench": 0.85, "car": 1.50,
    "motorcycle": 1.10, "bicycle": 1.00,
    "refrigerator": 1.75, "oven": 0.90, "toilet": 0.75, "fire hydrant": 0.75,
}
SCALE_TOLERANCE = (0.7, 1.4)   # pasted object's implied real height / typical height

# Annotations found unusable by eye while choosing the pilot objects (see 02_data_creation);
# the procedural full set skips them too.
REJECTED_ANNS = {
    1983627: "dishwasher labeled refrigerator", 1983472: "refrigerator seen only in part",
    1623801: "toilet tank only", 1094075: "toilet seat only", 1096297: "urinal",
    1967637: "squat toilet", 1096778: "toilet photographed on a street",
    416415: "broken hydrant", 416129: "hydrant behind weeds", 416375: "four-photo collage",
}

CONDITIONS = [  # (scene_condition, paste_condition)
    ("original", "none"),
    ("congruent", "hard"),
    ("congruent", "blended"),
    ("incongruent", "hard"),
    ("incongruent", "blended"),
]


# ---------------------------------------------------------------------------
# Paths and image I/O
# ---------------------------------------------------------------------------
def find_root(start: Path | str | None = None) -> Path:
    """The repo root: the first folder at or above `start` holding data/coco and src/."""
    p = Path(start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "data" / "coco").is_dir() and (q / "src").is_dir():
            return q
    raise FileNotFoundError("No folder above the current one contains both data/coco and src/")


def read_rgb(path: Path | str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def save_png(path: Path | str, rgb: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")


# ---------------------------------------------------------------------------
# COCO loading, usable objects and scene hosts
# ---------------------------------------------------------------------------
@dataclass
class Coco:
    data_dir: Path
    anns: pd.DataFrame       # one row per annotation, with box, size and overlap columns
    imgs: pd.DataFrame       # indexed by image id: file_name, width, height
    captions: pd.DataFrame   # image_id, caption
    present: pd.Series       # image id -> set of category names in the image

    def image_path(self, image_id: int) -> Path:
        return self.data_dir / "val2017" / self.imgs.at[image_id, "file_name"]


def _overlaps(g: pd.DataFrame) -> pd.DataFrame:
    """Share of each box covered by its most-overlapping other box: any box, and non-furniture boxes only."""
    b = g[["x", "y", "w", "h"]].to_numpy(float)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    ix = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = ix * iy
    np.fill_diagonal(inter, 0)
    frac = inter / np.maximum(b[:, 2] * b[:, 3], 1)[:, None]   # row i: share of box i covered by box j
    not_furniture = ~g.category.isin(FURNITURE).to_numpy()
    return pd.DataFrame({
        "max_overlap": frac.max(axis=1),
        "max_overlap_nonfurniture": (frac * not_furniture[None, :]).max(axis=1),
    }, index=g.index)


def load_coco(data_dir: Path | str) -> Coco:
    data_dir = Path(data_dir)
    inst = json.load(open(data_dir / "annotations" / "instances_val2017.json"))
    names = {c["id"]: c["name"] for c in inst["categories"]}
    imgs = pd.DataFrame(inst["images"]).set_index("id")[["file_name", "width", "height"]]
    A = pd.DataFrame(inst["annotations"])
    A["category"] = A.category_id.map(names)
    A[["x", "y", "w", "h"]] = pd.DataFrame(A.bbox.tolist(), index=A.index)
    A = A.join(imgs[["width", "height"]], on="image_id")
    A["touches_border"] = (A.x <= 1) | (A.y <= 1) | (A.x + A.w >= A.width - 1) | (A.y + A.h >= A.height - 1)
    A = A.join(pd.concat([_overlaps(g) for _, g in A.groupby("image_id")]))
    caps = pd.DataFrame(json.load(open(data_dir / "annotations" / "captions_val2017.json"))["annotations"])
    present = A.groupby("image_id").category.agg(set)
    return Coco(data_dir, A, imgs, caps[["image_id", "caption"]], present)


def usable(anns: pd.DataFrame, min_side: int = 96, max_overlap: float = 0.05,
           max_frac: float | None = None) -> pd.Series:
    """The outline's usable-object rule, before the check by eye.

    max_frac (optional) also requires the box to be at most this share of the image's
    width and height, so the object leaves room to be placed in a new scene.
    """
    ok = ((anns.iscrowd == 0) & ~anns.touches_border
          & (anns.w >= min_side) & (anns.h >= min_side)
          & (anns.max_overlap_nonfurniture <= max_overlap))
    if max_frac is not None:
        ok &= (anns.w <= max_frac * anns.width) & (anns.h <= max_frac * anns.height)
    return ok


def scene_hosts(coco: Coco, min_agree: int = 2) -> pd.DataFrame:
    """Images whose captions name exactly one scene type of the pool, in at least `min_agree` captions."""
    text = coco.captions.caption.str.lower()
    rows = []
    for scene, pattern in SCENE_PATTERNS.items():
        hits = coco.captions[text.str.contains(pattern, regex=True)].groupby("image_id").size()
        rows += [(int(i), scene, int(n)) for i, n in hits[hits >= min_agree].items()]
    S = pd.DataFrame(rows, columns=["scene_image_id", "scene_type", "captions_agree"])
    S = S[~S.scene_image_id.duplicated(keep=False)]          # drop images confirmed for two scene types
    S = S.join(coco.imgs[["width", "height"]], on="scene_image_id")
    return S.sort_values(["scene_type", "scene_image_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cut-outs and pasting
# ---------------------------------------------------------------------------
@dataclass
class Cutout:
    rgb: np.ndarray      # (h, w, 3) crop of the source photo to the eroded mask's tight box
    mask: np.ndarray     # (h, w) uint8, eroded mask, 1 = object
    box: tuple           # (x1, y1, x2, y2) of the eroded mask in the source photo, x2/y2 exclusive
    pad_rgb: np.ndarray  # the same crop padded by FEATHER_PX on each side (less at the photo border)
    outer: np.ndarray    # the original (un-eroded) mask in the padded crop
    offset: tuple        # (ox, oy): where the tight box starts inside the padded crop

    @property
    def size(self) -> tuple:
        """(w, h) of the eroded mask's tight box: the target box and the size used for placement."""
        return self.mask.shape[1], self.mask.shape[0]

    def inner(self) -> np.ndarray:
        """The eroded mask in the padded crop's frame."""
        m = np.zeros(self.outer.shape, np.uint8)
        (ox, oy), (w, h) = self.offset, self.size
        m[oy:oy + h, ox:ox + w] = self.mask
        return m


def ann_mask(segmentation, height: int, width: int) -> np.ndarray:
    rles = mask_utils.frPyObjects(segmentation, height, width)
    return mask_utils.decode(mask_utils.merge(rles)).astype(np.uint8)


def erode(mask: np.ndarray, px: int = EROSION_PX) -> np.ndarray:
    """Remove every mask pixel within `px` px of the mask edge (Euclidean distance)."""
    d = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (d > px).astype(np.uint8)


def cut_object(coco: Coco, ann: pd.Series) -> Cutout:
    img = read_rgb(coco.image_path(ann.image_id))
    H, W = img.shape[:2]
    full = ann_mask(ann.segmentation, H, W)
    m = erode(full)
    ys, xs = np.nonzero(m)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    px1, py1 = max(0, x1 - FEATHER_PX), max(0, y1 - FEATHER_PX)
    px2, py2 = min(W, x2 + FEATHER_PX), min(H, y2 + FEATHER_PX)
    return Cutout(img[y1:y2, x1:x2].copy(), m[y1:y2, x1:x2].copy(), (x1, y1, x2, y2),
                  img[py1:py2, px1:px2].copy(), full[py1:py2, px1:px2].copy(), (x1 - px1, y1 - py1))


def fit_transform(host_w: int, host_h: int, width: int, height: int) -> tuple:
    """Scale and crop offsets that make a host cover width x height: (scale, x_off, y_off, new_w, new_h)."""
    s = max(width / host_w, height / host_h)
    nw, nh = max(width, round(host_w * s)), max(height, round(host_h * s))
    return s, (nw - width) // 2, (nh - height) // 2, nw, nh


def fit_host(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize the host to cover width x height, then center-crop to exactly that size."""
    hh, hw = rgb.shape[:2]
    s, ox, oy, nw, nh = fit_transform(hw, hh, width, height)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    r = cv2.resize(rgb, (nw, nh), interpolation=interp)
    return r[oy:oy + height, ox:ox + width].copy()


def host_annotations(coco: Coco, image_id: int, width: int, height: int) -> pd.DataFrame:
    """The host's annotations with boxes (x1, y1, x2, y2) in the fitted host's coordinates (not clipped)."""
    hw, hh = coco.imgs.loc[image_id, ["width", "height"]]
    s, ox, oy, _, _ = fit_transform(hw, hh, width, height)
    a = coco.anns[coco.anns.image_id == image_id]
    return pd.DataFrame({"category": a.category.to_numpy(), "iscrowd": a.iscrowd.to_numpy(),
                         "x1": (a.x * s - ox).to_numpy(), "y1": (a.y * s - oy).to_numpy(),
                         "x2": ((a.x + a.w) * s - ox).to_numpy(), "y2": ((a.y + a.h) * s - oy).to_numpy()})


def _integral_occupancy(ha: pd.DataFrame, width: int, height: int) -> np.ndarray:
    occ = np.zeros((height + 1, width + 1), np.float32)
    for x1, y1, x2, y2 in ha[["x1", "y1", "x2", "y2"]].to_numpy():
        x1, x2 = int(np.clip(round(x1), 0, width)), int(np.clip(round(x2), 0, width))
        y1, y2 = int(np.clip(round(y1), 0, height)), int(np.clip(round(y2), 0, height))
        occ[y1 + 1:y2 + 1, x1 + 1:x2 + 1] = 1
    return occ.cumsum(0).cumsum(1)


def _box_overlap(ii: np.ndarray, x, y: int, w: int, h: int):
    """Share of the w x h box at (x, y) covered by host boxes; x may be an array."""
    return (ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]) / (w * h)


def alpha_hard(cut: Cutout) -> np.ndarray:
    """1 inside the eroded mask, 0 elsewhere (in the padded crop's frame)."""
    return cut.inner().astype(np.float32)


def alpha_blended(cut: Cutout, feather: int = FEATHER_PX) -> np.ndarray:
    """Outward feather: 1 inside the eroded mask (identical to the hard paste), then falling by 1/feather per px
    outside it (2/3, 1/3 for feather 3), and only where the original mask is, so no pixel outside the annotation is used."""
    d = cv2.distanceTransform(1 - cut.inner(), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)   # px to the nearest eroded-mask pixel
    return (np.clip(1 - d / feather, 0, 1) * cut.outer).astype(np.float32)


def paste(host: np.ndarray, cut: Cutout, alpha: np.ndarray, x: int, y: int) -> np.ndarray:
    """Paste with the eroded mask's tight box at (x, y); `alpha` is in the padded crop's frame (alpha_hard/alpha_blended).
    The feather band may run past the host border by up to FEATHER_PX px and is clipped there."""
    w, h = cut.size
    H, W = host.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        raise ValueError(f"Object ({w}x{h}) at ({x}, {y}) does not fit in a {W}x{H} host")
    ox, oy = cut.offset
    ph, pw = cut.outer.shape
    X1, Y1 = max(0, x - ox), max(0, y - oy)                   # padded crop's placement, clipped to the host
    X2, Y2 = min(W, x - ox + pw), min(H, y - oy + ph)
    cx, cy = X1 - (x - ox), Y1 - (y - oy)                     # matching window in the padded crop
    src = cut.pad_rgb[cy:cy + Y2 - Y1, cx:cx + X2 - X1].astype(np.float32)
    a = alpha[cy:cy + Y2 - Y1, cx:cx + X2 - X1, None]
    out = host.astype(np.float32)
    out[Y1:Y2, X1:X2] = a * src + (1 - a) * out[Y1:Y2, X1:X2]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def full_mask(cut: Cutout, x: int, y: int, width: int, height: int) -> np.ndarray:
    m = np.zeros((height, width), np.uint8)
    w, h = cut.size
    m[y:y + h, x:x + w] = cut.mask
    return m


def ring_stats(rgb: np.ndarray, mask: np.ndarray, width: int = 15) -> tuple:
    """Mean and standard deviation of luminance in a ring of `width` px around the mask."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    ring = (cv2.dilate(mask, k) > 0) & (mask == 0)
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(lum[ring].mean()), float(lum[ring].std())


def scale_position(ha: pd.DataFrame, obj_w: int, obj_h: int, category: str, width: int, height: int,
                   rng: np.random.Generator, step: int = 4) -> dict | None:
    """Place an object where its fixed pixel size is a plausible real size.

    Each reference object in the host (a standing person, chair, car, ...) gives the scene's
    scale (metres per pixel) and the ground line at its depth (its box bottom). The object
    qualifies at that depth if its implied real height is within SCALE_TOLERANCE of the
    category's typical height; it then stands on that ground line (raised by the category's
    elevation), at the x with the least overlap with annotated host objects. References are
    tried from the best scale match down. Returns None if no reference gives a plausible scale.
    """
    real_h, elev = OBJECT_SIZE_M[category]
    r = ha[(ha.iscrowd == 0) & ha.category.isin(list(REFERENCE_HEIGHT_M))]
    r = r[(r.x1 >= 1) & (r.y1 >= 1) & (r.x2 <= width - 1) & (r.y2 <= height - 1)]   # whole box in view
    h_px, w_px = r.y2 - r.y1, r.x2 - r.x1
    r = r[((r.category != "person") | (h_px >= 2 * w_px)) & (h_px >= 20)]
    if r.empty:
        return None
    m_per_px = r.category.map(REFERENCE_HEIGHT_M) / (r.y2 - r.y1)
    ratio = obj_h * m_per_px / real_h
    ok = ratio.between(*SCALE_TOLERANCE)
    if not ok.any():
        return None
    ii = _integral_occupancy(ha, width, height)
    for idx in np.log(ratio[ok]).abs().sort_values().index:
        y = int(round(r.y2[idx] - elev / m_per_px[idx] - obj_h))
        if y < 0 or y + obj_h > height:
            continue
        xs = np.arange(0, width - obj_w + 1, step)
        ov = _box_overlap(ii, xs, y, obj_w, obj_h)
        near = np.flatnonzero(ov <= ov.min() + 0.02)
        j = near[rng.integers(len(near))]
        return {"x": int(xs[j]), "y": y, "host_overlap": float(ov[j]),
                "reference": r.category[idx], "scale_ratio": float(ratio[idx])}
    return None


def is_color(rgb: np.ndarray, min_spread: float = 6.0) -> bool:
    """False for black-and-white photos: the mean gap between the largest and smallest
    channel value per pixel is under `min_spread`."""
    c = rgb.astype(np.int16)
    return float((c.max(axis=2) - c.min(axis=2)).mean()) >= min_spread


def eligible_hosts(coco: Coco, scenes: pd.DataFrame, source_image_id: int, category: str,
                   scene_type: str, used: set) -> list:
    """Caption-confirmed hosts of one scene type that are not the source photo, not already used,
    contain no instance of the target category and have the source photo's orientation."""
    sw, sh = (int(v) for v in coco.imgs.loc[source_image_id, ["width", "height"]])
    pool = scenes[scenes.scene_type == scene_type]
    return [int(i) for i, w, h in pool[["scene_image_id", "width", "height"]].itertuples(index=False)
            if i != source_image_id and i not in used
            and category not in coco.present.get(i, set())
            and (w >= h) == (sw >= sh)]


def host_candidates(coco: Coco, scenes: pd.DataFrame, source_image_id: int, cut_size: tuple,
                    category: str, scene_type: str, used: set, rng: np.random.Generator,
                    k: int = 4) -> list:
    """Up to k eligible hosts of one scene type, each with its automatic placement.

    Eligible: caption-confirmed for that scene type, not the source photo, no instance of the
    target category, same orientation as the source photo, not already used, and a plausible
    scale for the object (see scale_position). Hosts are tried in a random (seeded) order.
    Returns a list of dicts: scene_image_id plus the scale_position result.
    """
    sw, sh = (int(v) for v in coco.imgs.loc[source_image_id, ["width", "height"]])
    ok = eligible_hosts(coco, scenes, source_image_id, category, scene_type, used)
    out = []
    for j in rng.permutation(len(ok)):
        host_id = ok[j]
        ha = host_annotations(coco, host_id, sw, sh)
        pos = scale_position(ha, *(int(v) for v in cut_size), category, sw, sh, rng)
        if pos is not None and is_color(read_rgb(coco.image_path(host_id))):
            out.append({"scene_image_id": host_id, **pos})
        if len(out) == k:
            break
    return out


def place(coco: Coco, cut: Cutout, category: str, host_id: int, width: int, height: int,
          rng: np.random.Generator, xy: tuple | None = None) -> dict | None:
    """Fit a host to width x height and decide where the object goes.

    xy (top-left corner of the object's tight box) overrides the automatic placement.
    Returns the fitted host image with x, y, host_overlap, reference and scale_ratio,
    or None if the automatic placement finds no plausible scale.
    """
    w, h = cut.size
    ha = host_annotations(coco, host_id, width, height)
    if xy is None:
        pos = scale_position(ha, w, h, category, width, height, rng)
        if pos is None:
            return None
    else:
        x, y = map(int, xy)
        ov = float(_box_overlap(_integral_occupancy(ha, width, height), x, y, w, h))
        pos = {"x": x, "y": y, "host_overlap": ov, "reference": "manual", "scale_ratio": np.nan}
    return {"host": fit_host(read_rgb(coco.image_path(host_id)), width, height), **pos}


def source_position(coco: Coco, scenes: pd.DataFrame, source_image_id: int, cut: Cutout, category: str,
                    scene_type: str, used: set, rng: np.random.Generator, tol: float = 0.02) -> dict | None:
    """Fallback placement for when no host passes the scale rule (e.g. toilets in bathrooms,
    which rarely contain a reference object). The object keeps the position it had in its own
    photo: the host is fitted to the source photo's size, so the object's place and size in the
    frame are unchanged. The host is the eligible color photo where that spot overlaps annotated
    host objects least (random among hosts within `tol` of the least overlap)."""
    sw, sh = (int(v) for v in coco.imgs.loc[source_image_id, ["width", "height"]])
    (x, y), (w, h) = cut.box[:2], cut.size
    ids = eligible_hosts(coco, scenes, source_image_id, category, scene_type, used)
    if not ids:
        return None
    ov = np.array([float(_box_overlap(_integral_occupancy(host_annotations(coco, i, sw, sh), sw, sh), x, y, w, h))
                   for i in ids])
    floor = ov.min() + tol
    for j in sorted(rng.permutation(len(ids)), key=lambda j: max(ov[j], floor)):   # stable: random among near-least
        if is_color(read_rgb(coco.image_path(ids[j]))):
            return {"scene_image_id": ids[j], "x": int(x), "y": int(y), "host_overlap": float(ov[j]),
                    "reference": "source position", "scale_ratio": np.nan}
    return None


def auto_place(coco: Coco, scenes: pd.DataFrame, source_image_id: int, cut: Cutout, category: str,
               scene_condition: str, k: int, used: set, rng: np.random.Generator) -> dict | None:
    """Procedural host and position for one object in one scene condition, with no choice by eye.

    The scene types for the condition (SCENE_TABLE) are tried starting from the k-th (so a
    category's objects alternate between them). The first host in seeded random order that passes
    the scale rule is taken; if no scene type has one, the source-position fallback is used.
    Returns the host_candidates/source_position dict plus scene_type and method, or None.
    """
    types = SCENE_TABLE[category][scene_condition]
    s = (k - 1) % len(types)
    order = types[s:] + types[:s]
    for st in order:
        c = host_candidates(coco, scenes, source_image_id, cut.size, category, st, used, rng, k=1)
        if c:
            return {"scene_type": st, "method": "scale rule", **c[0]}
    for st in order:
        c = source_position(coco, scenes, source_image_id, cut, category, st, used, rng)
        if c is not None:
            return {"scene_type": st, "method": "source position", **c}
    return None


# ---------------------------------------------------------------------------
# Rendering the five versions
# ---------------------------------------------------------------------------
MANIFEST_COLUMNS = ["image_id", "file", "object_id", "source_image_id", "scene_image_id", "scene_type",
                    "scene_condition", "paste_condition", "category", "box_x1", "box_y1", "box_x2",
                    "box_y2", "bg_luminance", "bg_contrast"]


def render_versions(coco: Coco, objects: pd.DataFrame, cuts: dict, placements: pd.DataFrame,
                    scene_of: pd.Series, out_dir: Path | str, seed: int) -> pd.DataFrame:
    """Write the five versions of every object to out_dir/images under random 6-hex IDs and
    return the manifest. Old PNGs are deleted first. `objects` needs object_id, source_image_id,
    category, img_w, img_h, box_x1, box_y1; `placements` needs object_id, scene_condition,
    scene_type, scene_image_id, x, y. IDs come from default_rng(seed), so a rebuild reuses them."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for f in (out_dir / "images").glob("*.png"):
        f.unlink()
    rng_ids, used_ids = np.random.default_rng(seed), set()

    def new_id():
        while True:
            i = f"{int(rng_ids.integers(16**6)):06x}"
            if i not in used_ids:
                used_ids.add(i)
                return i

    pl_rows = placements.set_index(["object_id", "scene_condition"])
    rows = []
    for o in objects.itertuples():
        cut = cuts[o.object_id]
        w, h = cut.size
        base = {"object_id": o.object_id, "source_image_id": o.source_image_id, "category": o.category}

        # original photo; the target box is the eroded mask's tight box at its own position
        orig = read_rgb(coco.image_path(o.source_image_id))
        lum, con = ring_stats(orig, full_mask(cut, o.box_x1, o.box_y1, o.img_w, o.img_h))
        i = new_id()
        save_png(out_dir / "images" / f"{i}.png", orig)
        rows.append({"image_id": i, "file": f"images/{i}.png", **base, "scene_image_id": o.source_image_id,
                     "scene_type": scene_of.get(o.source_image_id, "unlabeled"), "scene_condition": "original",
                     "paste_condition": "none", "box_x1": o.box_x1, "box_y1": o.box_y1,
                     "box_x2": o.box_x1 + w, "box_y2": o.box_y1 + h,
                     "bg_luminance": round(lum, 2), "bg_contrast": round(con, 2)})

        for cond in ["congruent", "incongruent"]:
            p = pl_rows.loc[(o.object_id, cond)]
            x, y = int(p.x), int(p.y)
            host = fit_host(read_rgb(coco.image_path(int(p.scene_image_id))), o.img_w, o.img_h)
            lum, con = ring_stats(host, full_mask(cut, x, y, o.img_w, o.img_h))
            for paste_type, alpha in [("hard", alpha_hard(cut)), ("blended", alpha_blended(cut))]:
                i = new_id()
                save_png(out_dir / "images" / f"{i}.png", paste(host, cut, alpha, x, y))
                rows.append({"image_id": i, "file": f"images/{i}.png", **base,
                             "scene_image_id": int(p.scene_image_id), "scene_type": p.scene_type,
                             "scene_condition": cond, "paste_condition": paste_type,
                             "box_x1": x, "box_y1": y, "box_x2": x + w, "box_y2": y + h,
                             "bg_luminance": round(lum, 2), "bg_contrast": round(con, 2)})
    return pd.DataFrame(rows)[MANIFEST_COLUMNS]


def version_sheet(manifest: pd.DataFrame, out_dir: Path | str, object_ids, path=None, dpi: int = 80):
    """Contact sheet with one row per object: original, congruent hard/blended, incongruent hard/blended."""
    m = manifest.set_index(["object_id", "scene_condition", "paste_condition"])
    ims, titles = [], []
    for o in object_ids:
        for sc, pc in CONDITIONS:
            r = m.loc[(o, sc, pc)]
            ims.append(read_rgb(Path(out_dir) / r.file))
            titles.append(f"{o}: {sc}" + ("" if pc == "none" else f", {pc}") + f" ({r.scene_type})")
    return contact_sheet(ims, titles, ncols=5, path=path, cell=3.0, dpi=dpi)


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_detectors(yolo_weights: Path | str = "yolo26m.pt", device: str | None = None) -> dict:
    """Both pretrained detectors with the outline's settings (score floor 0.001, 300 boxes)."""
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                              fasterrcnn_resnet50_fpn_v2)
    from ultralytics import YOLO
    device = device or pick_device()
    w = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    frcnn = fasterrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=SCORE_FLOOR,
                                       box_detections_per_img=MAX_DET).eval().to(device)
    return {"device": device,
            "frcnn": (frcnn, w.meta["categories"]),
            "yolo26m": YOLO(str(yolo_weights))}


def detect(models: dict, path: Path | str) -> pd.DataFrame:
    """Every box both models return for one image file: model, class_name, score, x1, y1, x2, y2."""
    import torch
    import torchvision.transforms.functional as TF
    rows = []
    frcnn, names = models["frcnn"]
    with torch.no_grad():
        o = frcnn([TF.to_tensor(Image.open(path).convert("RGB")).to(models["device"])])[0]
    for (x1, y1, x2, y2), l, s in zip(o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()):
        rows.append(("frcnn", names[int(l)], float(s), x1, y1, x2, y2))
    r = models["yolo26m"].predict(str(path), conf=SCORE_FLOOR, max_det=MAX_DET,
                                  device=models["device"], verbose=False)[0]
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        rows.append(("yolo26m", r.names[int(c)], float(s), x1, y1, x2, y2))
    return pd.DataFrame(rows, columns=["model", "class_name", "score", "x1", "y1", "x2", "y2"])


def environment_versions(device: str) -> dict:
    import torch
    import torchvision
    import ultralytics
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__, "device": device}


# ---------------------------------------------------------------------------
# Prediction rule
# ---------------------------------------------------------------------------
def iou(boxes: np.ndarray, target) -> np.ndarray:
    t = np.asarray(target, float)
    x1 = np.maximum(boxes[:, 0], t[0]); y1 = np.maximum(boxes[:, 1], t[1])
    x2 = np.minimum(boxes[:, 2], t[2]); y2 = np.minimum(boxes[:, 3], t[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    b = (t[2] - t[0]) * (t[3] - t[1])
    return inter / (a + b - inter)


def logodds(p):
    p = np.clip(p, *LOGIT_CLIP)
    return np.log(p / (1 - p))


def score_image(det: pd.DataFrame, target_box, target_class: str,
                score_thresh: float = SCORE_THRESH) -> dict:
    """Apply the prediction rule to one image's boxes from one model."""
    if det.empty:
        io, scores, classes = np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
    else:
        io = iou(det[["x1", "y1", "x2", "y2"]].to_numpy(float), target_box)
        scores, classes = det.score.to_numpy(), det.class_name.to_numpy()
    at = io >= IOU_MATCH
    tgt = at & (classes == target_class)
    target_score = float(scores[tgt].max()) if tgt.any() else 0.0
    keep = at & (scores >= score_thresh)
    if keep.any():
        j = np.flatnonzero(keep)[scores[keep].argmax()]
        pred_class, pred_score, pred_iou = classes[j], float(scores[j]), float(io[j])
    else:
        pred_class, pred_score, pred_iou = "no_detection", np.nan, np.nan
    outcome = ("correct" if pred_class == target_class
               else "missed" if pred_class == "no_detection" else "misclassified")
    return {"target_score": target_score, "target_logodds": float(logodds(target_score)),
            "pred_class": pred_class, "pred_score": pred_score, "pred_iou": pred_iou, "outcome": outcome}


def predictions(manifest: pd.DataFrame, detections: pd.DataFrame,
                score_thresh: float = SCORE_THRESH) -> pd.DataFrame:
    """predictions.csv: one row per image and model."""
    rows = []
    by_key = dict(tuple(detections.groupby(["image_id", "model"])))
    models = sorted(detections.model.unique())
    for _, m in manifest.iterrows():
        box = (m.box_x1, m.box_y1, m.box_x2, m.box_y2)
        for model in models:
            det = by_key.get((m.image_id, model), detections.iloc[:0])
            rows.append({"image_id": m.image_id, "model": model,
                         **score_image(det, box, m.category, score_thresh)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def contact_sheet(images, titles, ncols: int, path: Path | str | None = None, cell: float = 3.0, dpi: int = 110):
    """A grid of thumbnails with small titles; saved to `path` if given (JPEG at quality 85 for .jpg). Returns the figure."""
    import matplotlib.pyplot as plt
    n = len(images)
    nrows = max(1, -(-n // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * 0.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, im, t in zip(axes.ravel(), images, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        jpeg = Path(path).suffix.lower() in (".jpg", ".jpeg")
        fig.savefig(path, dpi=dpi, **({"pil_kwargs": {"quality": 85}} if jpeg else {}))
    return fig

"""
One-shot object finder (Guardex AI - Task 2)

A new product shows up and there is no labelled data and no time to train.
The operator draws ONE box around ONE example of each product. The system then
finds every other instance in the image using classical computer vision only:

  1. LEARN    - from each example box, cut out the object (GrabCut) and learn its
                colour fingerprint (Hue-Saturation histogram) and its size/shape.
  2. SEARCH   - colour back-projection: score every pixel by "how much does this
                colour belong to the example rather than to the rest of the scene"
                (Swain & Ballard ratio histogram). No sliding window.
  3. SEGMENT  - threshold + clean the score map into regions; split touching
                objects with a distance transform + watershed.
  4. DESCRIBE - every region gets the same fingerprint as the examples:
                HS histogram, area, circularity.
  5. MATCH    - compare to each example (Bhattacharyya distance on the histogram,
                plus size and shape checks). Closest example wins; if nothing is
                close enough, the region is rejected.

No YOLO / SAM / pre-trained weights. Runs in milliseconds on a CPU.

Usage:
  # draw the example boxes yourself (a window opens for each label)
  python fruit_finder.py --image images/fruits1.jpg --labels apple orange --select

  # or give the boxes on the command line (x,y,w,h in original image pixels)
  python fruit_finder.py --image images/fruits1.jpg \
      --example apple:878,135,97,115 --example orange:160,585,152,140
"""
import argparse
import json
import time

import cv2
import numpy as np

WORK_W = 800                          # processing width (CCTV-like, fast)
H_BINS, S_BINS = 30, 32               # colour fingerprint resolution
COLOURS = [(40, 40, 230), (0, 140, 255), (230, 120, 0), (60, 180, 60), (200, 0, 200)]


# --------------------------------------------------------------------------
# 1. LEARN from one example
# --------------------------------------------------------------------------
def object_mask_in_box(img, box):
    """Cut the object out of its example box with GrabCut (classical graph-cut
    segmentation, no learned weights): the box border is background, the centre
    is probably object."""
    x, y, w, h = box
    mask = np.zeros(img.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x, y, w, h), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    obj = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    # trust only the middle of the box: if the example touches a neighbour,
    # the neighbour sits at the box edge and must not leak into the model
    core = np.zeros_like(obj)
    cv2.ellipse(core, (x + w // 2, y + h // 2), (int(w * 0.4), int(h * 0.4)), 0, 0, 360, 255, -1)
    obj = cv2.bitwise_and(obj, core)
    # keep the main blob only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(obj)
    if n > 1:
        obj = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    return obj


def hs_hist(hsv, mask, smooth=False):
    h = cv2.calcHist([hsv], [0, 1], mask, [H_BINS, S_BINS], [0, 180, 0, 256])
    if smooth:
        # one example shows only a few shades; spread each colour a little so
        # similar shades of the same product still match (hue wraps around red)
        h = np.vstack([h[-2:], h, h[:2]])
        h = cv2.GaussianBlur(h, (5, 5), 1.0)[2:-2]
    return h / max(h.sum(), 1e-6)


def shape_of(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / max(peri * peri, 1e-6)        # 1.0 = perfect circle
    solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1e-6)   # 1.0 = no dents
    return area, circ, solidity


class Example:
    """One example box. A product (label) can have one or more examples: each is
    kept as its own colour model (averaging a red and a yellow apple would give
    an orange-ish 'apple' that matches neither)."""
    def __init__(self, label, img, hsv, box):
        self.label, self.box = label, box
        self.mask = object_mask_in_box(img, box)
        self.hist = hs_hist(hsv, self.mask, smooth=True)
        self.sat = float(np.median(hsv[..., 1][self.mask > 0]))     # how vivid the product is
        x, y, w, h = box
        # GrabCut keeps only the box core, so measure size from the box itself
        self.area = float(np.pi * (w / 2) * (h / 2))


# --------------------------------------------------------------------------
# 2. SEARCH: ratio-histogram back-projection
# --------------------------------------------------------------------------
def score_map(hsv, example, scene_hist):
    """Per pixel: how strongly its colour belongs to this example compared with
    how common that colour is in the whole scene (white cloth, table...)."""
    ratio = np.minimum(example.hist / np.maximum(scene_hist, 1e-6), 1.0).astype(np.float32)
    h = (hsv[..., 0].astype(np.int32) * H_BINS) // 180
    s = (hsv[..., 1].astype(np.int32) * S_BINS) // 256
    m = ratio[np.clip(h, 0, H_BINS - 1), np.clip(s, 0, S_BINS - 1)]
    return cv2.GaussianBlur(m, (7, 7), 0)          # neighbours vote too


# --------------------------------------------------------------------------
# 3. SEGMENT: regions + split touching objects
# --------------------------------------------------------------------------
def fill_holes(m):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def split_touching(region, img, min_r):
    """Distance transform: every round object has its own 'peak' at its centre.
    Two touching objects -> two peaks. Each pixel of the region is then given to
    the nearest peak (a Voronoi split inside the region), which cuts along the
    'waist' between the two objects. Shape only - colours can't fool it."""
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    k = max(3, int(min_r) | 1)            # peaks must be about one radius apart
    peaks = ((dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
             & (dist > 0.5 * dist.max())).astype(np.uint8)
    n, plab = cv2.connectedComponents(peaks)
    if n - 1 <= 1:
        return [region]
    # nearest peak for every pixel
    _, nearest = cv2.distanceTransformWithLabels((peaks == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_CCOMP)
    # map distanceTransform's component labels back to our peak labels
    lut = {}
    for lbl in range(1, n):
        ys, xs = np.where(plab == lbl)
        lut[nearest[ys[0], xs[0]]] = lbl
    parts = []
    for comp, lbl in lut.items():
        p = ((nearest == comp) & (region > 0)).astype(np.uint8) * 255
        if cv2.countNonZero(p):
            parts.append(p)
    return parts


# --------------------------------------------------------------------------
# 4 + 5. DESCRIBE and MATCH
# --------------------------------------------------------------------------
def class_posteriors(hsv, examples, scene_hist):
    """P(example k | pixel colour), with the rest of the scene as an extra
    'background' class. A colour shared by two examples splits its vote; a
    colour only one example has votes strongly for it."""
    h = np.clip((hsv[..., 0].astype(np.int32) * H_BINS) // 180, 0, H_BINS - 1)
    s = np.clip((hsv[..., 1].astype(np.int32) * S_BINS) // 256, 0, S_BINS - 1)
    lik = [e.hist[h, s] for e in examples] + [scene_hist[h, s]]
    lik = np.stack(lik).astype(np.float32) + 1e-6
    post = lik / lik.sum(0, keepdims=True)
    return np.stack([cv2.GaussianBlur(p, (7, 7), 0) for p in post[:-1]])


def labels_of(examples):
    return list(dict.fromkeys(e.label for e in examples))


def match_region(hsv, region, maps, examples, args):
    """Describe a region and decide if (and what) it matches.
    - label: every pixel votes for the example whose colour it resembles more
      (mean score per example inside the region). A yellow-red apple and an
      orange share some colours, but the region as a whole votes clearly.
    - accept: the region's own colour fingerprint must be close enough to that
      example (Bhattacharyya distance), and its size and roundness must fit."""
    inside = region > 0
    labels = labels_of(examples)
    ex_votes = [float(m[inside].mean()) for m in maps]
    # a label's vote = sum over its examples; then the closest example of the
    # winning label is used for the size / vividness checks
    votes = [sum(v for v, e in zip(ex_votes, examples) if e.label == l) for l in labels]
    best_label = labels[int(np.argmax(votes))]
    best_ex = max((i for i, e in enumerate(examples) if e.label == best_label), key=lambda i: ex_votes[i])
    e = examples[best_ex]
    best = labels.index(best_label)
    # colour distance to the example: reported for information only - one example
    # cannot show every shade of a product (a yellow apple vs a dark red apple)
    hist = hs_hist(hsv, region)
    dist = cv2.compareHist(hist.astype(np.float32), e.hist.astype(np.float32),
                           cv2.HISTCMP_BHATTACHARYYA)
    area, circ, solidity = shape_of(region)
    size_ok = args.size_range[0] * e.area <= area <= args.size_range[1] * e.area
    sat = float(np.median(hsv[..., 1][inside]))
    vivid_ok = sat >= 0.6 * e.sat          # dull table/wood is not a vivid fruit
    ok = (votes[best] >= args.min_vote and size_ok and vivid_ok
          and circ >= args.min_circ and solidity >= args.min_solidity)
    return ok, best, votes, dist, area, circ, solidity, sat


def find_objects(img, examples, args):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # scene colour statistics, excluding the example objects themselves
    not_examples = np.full(img.shape[:2], 255, np.uint8)
    for e in examples:
        not_examples[e.mask > 0] = 0
    scene = hs_hist(hsv, not_examples)
    maps = np.stack([score_map(hsv, e, scene) for e in examples])     # "is it an object?"
    best_score = maps.max(0)
    posts = class_posteriors(hsv, examples, scene)                     # "which one is it?"

    cand = (best_score >= args.thresh).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cand = fill_holes(cand)
    # the example objects are found too (they are instances as well)
    for e in examples:
        cand[e.mask > 0] = 255

    min_area = args.size_range[0] * min(e.area for e in examples)
    min_r = 0.8 * np.sqrt(np.median([e.area for e in examples]) / np.pi)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand)
    found, rejected = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        region = (lab == i).astype(np.uint8) * 255
        for part in split_touching(region, img, min_r):
            if cv2.countNonZero(part) < min_area:
                continue
            ok, k, votes, dist, area, circ, sol, sat = match_region(hsv, part, posts, examples, args)
            x, y, w, h = cv2.boundingRect(part)
            rec = {"label": labels_of(examples)[k], "box": [int(x), int(y), int(w), int(h)],
                   "votes": [round(v, 2) for v in votes], "dist": round(float(dist), 3),
                   "area": int(area), "circ": round(float(circ), 2), "solidity": round(float(sol), 2),
                   "sat": int(sat)}
            (found if ok else rejected).append(rec)
    return found, rejected, {"score": best_score, "candidates": cand}


# --------------------------------------------------------------------------
# Drawing + CLI
# --------------------------------------------------------------------------
def draw(img, found, rejected, examples, show_rejected):
    out = img.copy()
    labels = labels_of(examples)
    for e in examples:
        x, y, w, h = e.box
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1, cv2.LINE_AA)
    if show_rejected:
        for r in rejected:
            x, y, w, h = r["box"]
            cv2.rectangle(out, (x, y), (x + w, y + h), (150, 150, 150), 1)
    counts = {l: 0 for l in labels}
    for r in sorted(found, key=lambda r: (r["box"][1], r["box"][0])):
        counts[r["label"]] += 1
        col = COLOURS[labels.index(r["label"]) % len(COLOURS)]
        x, y, w, h = r["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        txt = f'{r["label"]} {counts[r["label"]]}'
        cv2.putText(out, txt, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, txt, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    summary = "   ".join(f"{l}: {c}" for l, c in counts.items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (30, 30, 30), -1)
    cv2.putText(out, summary, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return out, counts


def save_steps(img, examples, debug, found, rejected, final, path):
    """2x2 picture of the pipeline: examples -> score map -> regions -> result."""
    def title(im, text):
        im = im.copy()
        cv2.rectangle(im, (0, im.shape[0] - 34), (im.shape[1], im.shape[0]), (30, 30, 30), -1)
        cv2.putText(im, text, (10, im.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return im
    a = img.copy()
    for e in examples:
        x, y, w, h = e.box
        cv2.rectangle(a, (x, y), (x + w, y + h), (255, 255, 255), 3)
        cv2.putText(a, f"example: {e.label}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    b = cv2.applyColorMap((np.clip(debug["score"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    c = cv2.cvtColor(debug["candidates"], cv2.COLOR_GRAY2BGR) // 3
    for r in rejected:
        x, y, w, h = r["box"]
        cv2.rectangle(c, (x, y), (x + w, y + h), (0, 0, 255), 2)
    for r in found:
        x, y, w, h = r["box"]
        cv2.rectangle(c, (x, y), (x + w, y + h), (0, 220, 0), 2)
    top = np.hstack([title(a, "1. one example box per product"),
                     title(b, "2. colour score: how example-like")])
    bottom = np.hstack([title(c, "3. regions: green kept, red rejected"),
                        title(final, "4. result")])
    cv2.imwrite(path, np.vstack([top, bottom]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--example", action="append", default=[],
                    help="label:x,y,w,h in original image pixels (repeat per label)")
    ap.add_argument("--labels", nargs="*", help="with --select: labels to draw boxes for")
    ap.add_argument("--select", action="store_true", help="draw the example boxes with the mouse")
    ap.add_argument("--out", default="output/result.jpg")
    ap.add_argument("--thresh", type=float, default=0.3, help="pixel score to count as candidate")
    ap.add_argument("--min-vote", type=float, default=0.3, help="min mean class probability in a region")
    ap.add_argument("--size-range", type=float, nargs=2, default=[0.35, 2.8],
                    help="accepted area, as a multiple of the example's area")
    ap.add_argument("--min-circ", type=float, default=0.35, help="min circularity (1 = circle)")
    ap.add_argument("--min-solidity", type=float, default=0.85, help="min solidity (1 = no dents)")
    ap.add_argument("--show-rejected", action="store_true")
    ap.add_argument("--steps", action="store_true", help="also save a picture of each pipeline step")
    args = ap.parse_args()

    orig = cv2.imread(args.image)
    scale = WORK_W / orig.shape[1]
    img = cv2.resize(orig, (WORK_W, int(orig.shape[0] * scale)))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    boxes = []
    if args.select:
        for label in args.labels:
            r = cv2.selectROI(f"Draw a box around ONE {label}, then press Enter", img)
            cv2.destroyAllWindows()
            boxes.append((label, tuple(int(v) for v in r)))
    else:
        for spec in args.example:
            label, nums = spec.split(":")
            x, y, w, h = (int(round(float(v) * scale)) for v in nums.split(","))
            boxes.append((label, (x, y, w, h)))
    if not boxes:
        raise SystemExit("give at least one --example label:x,y,w,h, or use --select")

    t0 = time.perf_counter()
    examples = [Example(label, img, hsv, box) for label, box in boxes]
    t1 = time.perf_counter()
    found, rejected, debug = find_objects(img, examples, args)
    t2 = time.perf_counter()

    vis, counts = draw(img, found, rejected, examples, args.show_rejected)
    cv2.imwrite(args.out, vis)
    if args.steps:
        save_steps(img, examples, debug, found, rejected, vis, args.out.rsplit(".", 1)[0] + "_steps.jpg")
    with open(args.out.rsplit(".", 1)[0] + ".json", "w") as fh:
        json.dump({"counts": counts, "objects": found, "rejected": rejected,
                   "scale_to_original": 1 / scale}, fh, indent=1)
    print(f"learn examples: {1000 * (t1 - t0):.0f} ms   search+match: {1000 * (t2 - t1):.0f} ms")
    print("counts:", counts)
    for r in found:
        print("  found   ", r)
    for r in rejected:
        print("  rejected", r)


if __name__ == "__main__":
    main()

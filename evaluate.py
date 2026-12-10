"""Checks fruit_finder against hand-marked ground truth, for every choice of
example (each apple x each orange), so the result does not depend on picking a
'lucky' example.

Usage: python evaluate.py [extra fruit_finder args...]
"""
import itertools
import json
import subprocess
import sys

IMAGE = "images/fruits1.jpg"
# ground truth boxes in ORIGINAL image pixels (x, y, w, h)
GT = {
    "A1": ("apple", (180, 318, 146, 128)), "A2": ("apple", (300, 282, 154, 138)),
    "A3": ("apple", (700, 394, 136, 132)), "A4": ("apple", (878, 135, 97, 115)),
    "O1": ("orange", (816, 378, 128, 142)), "O2": ("orange", (160, 584, 172, 144)),
    "O3": ("orange", (562, 822, 174, 180)), "O4": ("orange", (1302, 626, 142, 128)),
}


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def run(apple_id, orange_id, extra, verbose):
    a, o = GT[apple_id][1], GT[orange_id][1]
    cmd = ["python3", "fruit_finder.py", "--image", IMAGE,
           "--example", "apple:" + ",".join(map(str, a)),
           "--example", "orange:" + ",".join(map(str, o)), "--out", "/tmp/eval.jpg"] + extra
    subprocess.run(cmd, capture_output=True, check=True)
    res = json.load(open("/tmp/eval.json"))
    s = res["scale_to_original"]
    found = [(r, [v * s for v in r["box"]]) for r in res["objects"]]
    rejected = [(r, [v * s for v in r["box"]]) for r in res["rejected"]]
    tp, used = 0, set()
    lines = []
    for gid, (glabel, gbox) in GT.items():
        best = max(((iou(gbox, b), i, r) for i, (r, b) in enumerate(found)), default=(0, None, None))
        if best[0] > 0.3 and best[2]["label"] == glabel:
            tp += 1
            used.add(best[1])
            lines.append(f"    {gid} ok")
        elif best[0] > 0.3:
            used.add(best[1])
            lines.append(f"    {gid} WRONG LABEL {best[2]}")
        else:
            rb = max(((iou(gbox, b), r) for r, b in rejected), default=(0, None), key=lambda t: t[0])
            why = f"rejected {rb[1]}" if rb[0] > 0.3 else "no candidate region"
            lines.append(f"    {gid} MISSED ({why})")
    fp = len(found) - len(used)
    if verbose:
        print("\n".join(lines))
        if fp:
            print(f"    {fp} false detection(s)")
    return tp, fp


def main():
    extra = sys.argv[1:]
    total_tp = total_fp = perfect = 0
    for aid, oid in itertools.product([k for k in GT if k[0] == "A"], [k for k in GT if k[0] == "O"]):
        tp, fp = run(aid, oid, extra, verbose=False)
        total_tp += tp
        total_fp += fp
        perfect += tp == 8 and fp == 0
        print(f"examples {aid}+{oid}: {tp}/8 correct, {fp} false")
    print(f"\nperfect images: {perfect}/16   correct objects: {total_tp}/128   false detections: {total_fp}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        run(sys.argv[2], sys.argv[3], sys.argv[4:], verbose=True)
    else:
        main()

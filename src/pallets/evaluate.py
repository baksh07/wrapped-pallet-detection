"""Matching, recall split by wrapped / not wrapped, false positives, threshold sweep."""
from __future__ import annotations

import numpy as np
import pandas as pd


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box against N xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def stack_match(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Score in [0, 1] that is >= 0.5 when `box` covers the same pallet stack as each base box in `boxes`.

    LOCO boxes cover only the wooden base; a detector may box the base plus the load on top.
    Accept when horizontal 1D IoU >= 0.5, bottom edges are within half a base height, and the box reaches the base top.
    Returns the horizontal IoU where the vertical rules hold, else 0.
    """
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ux = np.maximum(box[2], boxes[:, 2]) - np.minimum(box[0], boxes[:, 0])
    x_iou = ix / (ux + 1e-9)
    h = boxes[:, 3] - boxes[:, 1]
    ok = (np.abs(box[3] - boxes[:, 3]) <= 0.5 * h) & (box[1] <= boxes[:, 1] + 0.5 * h)
    return np.where(ok, x_iou, 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5):
    """Class-agnostic non-max suppression. Returns the kept boxes and scores, highest score first."""
    if len(boxes) == 0:
        return boxes, scores
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious < iou_thr]
    keep = np.array(keep)
    return boxes[keep], scores[keep]


def evaluate(preds: pd.DataFrame, gt: pd.DataFrame, thr: float, iou_thr: float = 0.5, mode: str = "iou",
             ignore: pd.DataFrame | None = None) -> dict:
    """Greedy matching per image, highest score first. gt needs a boolean 'wrapped' column.

    mode="iou": standard IoU >= iou_thr against the base box. mode="stack": see stack_match (threshold 0.5).
    ignore: boxes (image_id, x1..y2) of real pallets that are not scored (smaller than min_box_side).
    An unmatched detection on one of them is neither a hit nor a false positive, as with COCO "crowd" regions.
    """
    score_fn = box_iou if mode == "iou" else stack_match
    min_score = iou_thr if mode == "iou" else 0.5
    ign = {} if ignore is None else {i: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for i, g in ignore.groupby("image_id")}
    hits, fps, n_ignored = set(), [], 0
    p_by_img = {i: p for i, p in preds[preds.score >= thr].groupby("image_id")}
    for i, g in gt.groupby("image_id"):
        G = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        used = np.zeros(len(G), bool)
        p = p_by_img.get(i)
        if p is not None:
            for b in p.sort_values("score", ascending=False)[["x1", "y1", "x2", "y2"]].to_numpy(float):
                ious = score_fn(b, G)
                ious[used] = -1
                j = int(ious.argmax())
                if ious[j] >= min_score:
                    used[j] = True
                elif i in ign and (score_fn(b, ign[i]) >= min_score).any():
                    n_ignored += 1
                else:
                    fps.append((i, *b))
        hits.update(g.gt_id.to_numpy()[used])
    hit = gt.gt_id.isin(hits)
    wrapped = gt.wrapped.astype(bool)
    rate = lambda m: float(hit[m].mean()) if m.any() else float("nan")
    return dict(
        recall_all=float(hit.mean()),
        recall_wrapped=rate(wrapped),
        recall_unwrapped=rate(~wrapped),
        fp_per_img=len(fps) / gt.image_id.nunique(),
        ignored=n_ignored,
        missed=gt.loc[~hit, "gt_id"].tolist(),
        fps=fps,
    )


def sweep(preds: pd.DataFrame, gt: pd.DataFrame, thresholds, iou_thr: float = 0.5, mode: str = "iou",
          ignore: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        r = evaluate(preds, gt, t, iou_thr, mode, ignore)
        rows.append(dict(thr=t, **{k: v for k, v in r.items() if k not in ("missed", "fps")}))
    return pd.DataFrame(rows)


def operating_point(curve: pd.DataFrame, max_fp_per_img: float) -> pd.Series:
    """Highest overall recall with at most max_fp_per_img false positives per image (else the least noisy threshold)."""
    ok = curve[curve.fp_per_img <= max_fp_per_img]
    return ok.loc[ok.recall_all.idxmax()] if len(ok) else curve.loc[curve.fp_per_img.idxmin()]

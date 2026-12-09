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


def evaluate(preds: pd.DataFrame, gt: pd.DataFrame, thr: float, iou_thr: float = 0.5) -> dict:
    """Greedy matching per image, highest score first. gt needs a boolean 'wrapped' column."""
    hits, fps = set(), []
    p_by_img = {i: p for i, p in preds[preds.score >= thr].groupby("image_id")}
    for i, g in gt.groupby("image_id"):
        G = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        used = np.zeros(len(G), bool)
        p = p_by_img.get(i)
        if p is not None:
            for b in p.sort_values("score", ascending=False)[["x1", "y1", "x2", "y2"]].to_numpy(float):
                ious = box_iou(b, G)
                ious[used] = -1
                j = int(ious.argmax())
                if ious[j] >= iou_thr:
                    used[j] = True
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
        missed=gt.loc[~hit, "gt_id"].tolist(),
        fps=fps,
    )


def sweep(preds: pd.DataFrame, gt: pd.DataFrame, thresholds, iou_thr: float = 0.5) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        r = evaluate(preds, gt, t, iou_thr)
        rows.append(dict(thr=t, **{k: v for k, v in r.items() if k not in ("missed", "fps")}))
    return pd.DataFrame(rows)


def operating_point(curve: pd.DataFrame, max_fp_per_img: float) -> pd.Series:
    """Highest overall recall with at most max_fp_per_img false positives per image (else the least noisy threshold)."""
    ok = curve[curve.fp_per_img <= max_fp_per_img]
    return ok.loc[ok.recall_all.idxmax()] if len(ok) else curve.loc[curve.fp_per_img.idxmin()]

"""Step 1: zero-shot benchmark of open-vocabulary detectors on the tagged images.

    python scripts/benchmark.py --config configs/default.yaml [--models owlv2-base] [--glare]

Recall uses "stack" matching (LOCO boxes cover only the pallet base, see configs/default.yaml); *_iou columns use strict IoU.
Writes results/results_table.csv (+ .md), results/curves.csv, results/recall_vs_threshold.png,
results/failures_missed_wrapped.png, results/failures_false_positives.png and, with --glare, results/glare_experiment.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pallets.config import load_config
from pallets.data import ImageCache, index_images, read_wrapped_ids
from pallets.detectors import build_detector
from pallets.evaluate import evaluate, operating_point, sweep
from pallets.preprocess import PREPROCESS
from pallets.viz import crop_sheet, recall_curve, with_context


def run(det, image_ids, load, preprocess=None, warmup=3):
    """Run one detector (prompt already set) over all images; median latency excludes warm-up runs."""
    preds, times = [], []
    cuda = det.device == "cuda"
    for n, i in enumerate(tqdm(image_ids, leave=False)):
        im = load(i) if preprocess is None else preprocess(load(i))
        if cuda: torch.cuda.synchronize()
        t = time.perf_counter()
        boxes, scores = det(im)
        if cuda: torch.cuda.synchronize()
        if n >= warmup: times.append((time.perf_counter() - t) * 1000)
        preds += [dict(image_id=i, x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=float(s)) for b, s in zip(boxes, scores)]
    cols = ["image_id", "x1", "y1", "x2", "y2", "score"]
    return pd.DataFrame(preds, columns=cols), float(np.median(times)) if times else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="*", help="subset of models from the config")
    ap.add_argument("--glare", action="store_true", help="also test CLAHE / lower exposure on the best setup")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, e, out = cfg["data"], cfg["eval"], cfg["output_dir"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    gt = pd.read_csv(out / "ground_truth.csv")
    wrapped = read_wrapped_ids(d["wrapped_ids"], gt)
    unknown = wrapped - set(gt.gt_id)
    if unknown:
        print(f"WARNING: {len(unknown)} ids in wrapped_ids.txt are not in ground_truth.csv, e.g. {sorted(unknown)[:5]}")
    gt["wrapped"] = gt.gt_id.isin(wrapped)
    print(f"{gt.image_id.nunique()} images | {len(gt)} pallets | {int(gt.wrapped.sum())} wrapped")
    if gt.wrapped.sum() == 0:
        print("WARNING: no wrapped pallets tagged yet, wrapped recall will be NaN")

    files = index_images(d["img_root"])
    paths = {r.image_id: files[r.file_name] for r in gt.drop_duplicates("image_id").itertuples()}
    load = ImageCache(paths)
    image_ids = list(paths)

    all_preds, rows, curves = [], [], {}
    for mname in args.models or cfg["models"]:
        det = build_detector(mname, device, e["low_conf"])
        for prompt in cfg["prompts"]:
            det.set_prompt(prompt)
            preds, ms = run(det, image_ids, load)
            all_preds.append(preds.assign(model=mname, prompt=prompt))
            curve = sweep(preds, gt, e["thresholds"], e["iou_thr"], mode="stack")
            curve_iou = sweep(preds, gt, e["thresholds"], e["iou_thr"], mode="iou")
            curves[(mname, prompt)] = (curve, preds, det)
            best = operating_point(curve, e["max_fp_per_img"])
            strict = curve_iou.set_index("thr").loc[best.thr]
            rows.append(dict(model=mname, prompt=prompt, thr=best.thr, recall_wrapped=best.recall_wrapped,
                             recall_unwrapped=best.recall_unwrapped, recall_all=best.recall_all,
                             recall_wrapped_iou=strict.recall_wrapped, recall_all_iou=strict.recall_all,
                             fp_per_img=best.fp_per_img, ms_per_img=ms))
            print(f"{mname:22s} | {prompt:32s} | recall wrapped {best.recall_wrapped:.2f} | all {best.recall_all:.2f} | FP/img {best.fp_per_img:.2f} | {ms:.0f} ms")

    pd.concat(all_preds).to_csv(out / "predictions.csv", index=False)
    pd.concat([c.assign(model=m, prompt=p) for (m, p), (c, _, _) in curves.items()]).to_csv(out / "curves.csv", index=False)
    table = pd.DataFrame(rows).sort_values(["recall_wrapped", "recall_all"], ascending=False)
    table.to_csv(out / "results_table.csv", index=False)
    try:
        (out / "results_table.md").write_text(table.round(3).to_markdown(index=False), encoding="utf-8")
    except ImportError:
        print("tabulate not installed, skipping results_table.md")
    print("\n" + table.round(3).to_string(index=False))

    bm, bp, bthr = table.iloc[0][["model", "prompt", "thr"]]
    curve, preds, det = curves[(bm, bp)]
    recall_curve(curve, out / "recall_vs_threshold.png", f'{bm} | "{bp}"')
    ev = evaluate(preds, gt, bthr, e["iou_thr"], mode="stack")
    g = gt.set_index("gt_id")
    missed_w = [m for m in ev["missed"] if g.loc[m, "wrapped"]]
    crop_sheet([(f"#{g.loc[m, 'idx']}", g.loc[m, "image_id"], *with_context(g.loc[m], d.get("context_above", 1.5)), tuple(g.loc[m, ["x1", "y1", "x2", "y2"]])) for m in missed_w[:48]], load,
               out / "failures_missed_wrapped.png", title=f"missed wrapped pallets ({len(missed_w)})")
    crop_sheet([(f"FP {i}", i, *b) for i, *b in ev["fps"][:48]], load,
               out / "failures_false_positives.png", title=f"false positives ({len(ev['fps'])})")
    print(f"best: {bm} | '{bp}' @ {bthr} -> missed wrapped {len(missed_w)}, false positives {len(ev['fps'])}")

    if args.glare:
        det.set_prompt(bp)
        res = [dict(variant="original", **{k: v for k, v in ev.items() if k not in ("missed", "fps")})]
        for name, fn in PREPROCESS.items():
            p, _ = run(det, image_ids, load, preprocess=fn)
            r = evaluate(p, gt, bthr, e["iou_thr"], mode="stack")
            res.append(dict(variant=name, **{k: v for k, v in r.items() if k not in ("missed", "fps")}))
        glare = pd.DataFrame(res)
        glare.to_csv(out / "glare_experiment.csv", index=False)
        print("\n" + glare.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

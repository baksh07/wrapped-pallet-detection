"""Step 1: zero-shot benchmark of open-vocabulary detectors on the tagged images.

    python scripts/benchmark.py --config configs/default.yaml [--models owlv2-base] [--glare] [--gpus 1]

Uses every visible GPU: jobs (model x prompt) are balanced across GPUs, one worker process per GPU.

Recall uses "stack" matching (LOCO boxes cover only the pallet base, see configs/default.yaml); *_iou columns use strict IoU.
Writes results/results_table.csv (+ .md), results/curves.csv, results/recall_vs_threshold.png,
results/failures_missed_wrapped.png, results/failures_false_positives.png and, with --glare, results/glare_experiment.csv.
"""
import argparse
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pallets.config import load_config
from pallets.data import ImageCache, index_images, read_wrapped_ids
from pallets.detectors import build_detector
from pallets.evaluate import evaluate, nms, operating_point, sweep
from pallets.preprocess import PREPROCESS
from pallets.viz import crop_sheet, recall_curve, with_context


MODEL_COST = {"grounding-dino-tiny": 3, "owlv2-base": 3, "yolo-world-v2-s": 1, "yolo-world-v2-x": 2}  # rough relative runtime, for load balancing


def run(det, image_ids, load, preprocess=None, warmup=3, desc="", nms_iou=0.5):
    """Run one detector (prompt already set) over all images; median latency excludes warm-up runs.

    The same class-agnostic NMS is applied to every model (OWLv2 and Grounding DINO return overlapping boxes).
    NMS time is included in the latency.
    """
    preds, times = [], []
    cuda = str(det.device).startswith("cuda")
    for n, i in enumerate(tqdm(image_ids, desc=desc, leave=False)):
        im = load(i) if preprocess is None else preprocess(load(i))
        if cuda: torch.cuda.synchronize(det.device)
        t = time.perf_counter()
        boxes, scores = det(im)
        boxes, scores = nms(np.asarray(boxes, float), np.asarray(scores, float), nms_iou)
        if cuda: torch.cuda.synchronize(det.device)
        if n >= warmup: times.append((time.perf_counter() - t) * 1000)
        preds += [dict(image_id=i, x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=float(s)) for b, s in zip(boxes, scores)]
    cols = ["image_id", "x1", "y1", "x2", "y2", "score"]
    return pd.DataFrame(preds, columns=cols), float(np.median(times)) if times else float("nan")


def load_inputs(cfg, verbose=False):
    d, out = cfg["data"], cfg["output_dir"]
    gt = pd.read_csv(out / "ground_truth.csv")
    wrapped = read_wrapped_ids(d["wrapped_ids"], gt)
    unknown = wrapped - set(gt.gt_id)
    if verbose and unknown:
        print(f"WARNING: {len(unknown)} ids in wrapped_ids.txt are not in ground_truth.csv, e.g. {sorted(unknown)[:5]}")
    gt["wrapped"] = gt.gt_id.isin(wrapped)
    ign_path = out / "ignore_regions.csv"   # small pallets (scripts/tag_wrapped.py), ignored rather than scored
    gt.attrs["ignore"] = pd.read_csv(ign_path) if ign_path.exists() else None
    if verbose:
        print(f"{gt.image_id.nunique()} images | {len(gt)} pallets | {int(gt.wrapped.sum())} wrapped")
        if gt.wrapped.sum() == 0:
            print("WARNING: no wrapped pallets tagged yet, wrapped recall will be NaN")
    files = index_images(d["img_root"])
    paths = {r.image_id: files[r.file_name] for r in gt.drop_duplicates("image_id").itertuples()}
    return gt, ImageCache(paths), list(paths)


def job_file(out, model, prompt, pre):
    slug = f"{model}__{prompt}__{pre or 'original'}".replace(" ", "_").replace("/", "_")
    return out / "preds" / f"{slug}.csv"


def job_path(out, model, prompt, pre):
    """Saved predictions of one job: the .csv, or the gzipped copy pushed from Kaggle. None if missing."""
    p = job_file(out, model, prompt, pre)
    gz = p.with_name(p.name + ".gz")
    return p if p.exists() else gz if gz.exists() else None


def worker(device, jobs, config_path):
    """Runs a list of (model, prompt, preprocess) jobs on one device. Each model is loaded once per worker."""
    cfg = load_config(config_path)
    out, low = cfg["output_dir"], cfg["eval"]["low_conf"]
    (out / "preds").mkdir(exist_ok=True)
    _, load, image_ids = load_inputs(cfg)
    dets, failed, done = {}, set(), []
    for model, prompt, pre in jobs:
        tag = f"[{device}] {model} | {prompt} | {pre or 'original'}"
        if model in failed:
            continue
        if model not in dets:
            try:
                dets[model] = build_detector(model, device, low)
            except Exception:  # a model that cannot load must not stop the other models
                print(f"[{device}] FAILED to load {model}\n{traceback.format_exc()}", flush=True)
                failed.add(model)
                continue
        det = dets[model]
        try:
            det.set_prompt(prompt)
            preds, ms = run(det, image_ids, load, PREPROCESS.get(pre), desc=tag, nms_iou=cfg["eval"].get("nms_iou", 0.5))
        except Exception:  # one broken job must not throw away the others
            print(f"{tag} FAILED\n{traceback.format_exc()}", flush=True)
            continue
        preds.to_csv(job_file(out, model, prompt, pre), index=False)
        done.append((model, prompt, pre, ms))
        print(f"[{device}] done {model} | {prompt} | {pre or 'original'} | {ms:.0f} ms/img", flush=True)
    return done


def split_jobs(jobs, n_devices):
    """Balance the estimated runtime job by job so no device sits idle.

    Jobs of the same model stay next to each other inside a device's list, so a worker loads each model once.
    A model may be loaded on several devices; that costs seconds, an idle GPU costs minutes.
    """
    order = sorted(jobs, key=lambda j: -MODEL_COST.get(j[0], 2))
    buckets, load = [[] for _ in range(n_devices)], [0.0] * n_devices
    for j in order:
        k = int(np.argmin(load))
        buckets[k].append(j)
        load[k] += MODEL_COST.get(j[0], 2)
    return [sorted(b, key=lambda j: (j[0], j[1], j[2] or "")) for b in buckets]


def run_parallel(job_buckets, devices, config_path):
    """One process per device; falls back to running in this process when there is a single device."""
    pairs = [(dev, b) for dev, b in zip(devices, job_buckets) if b]
    if len(pairs) == 1:
        return worker(pairs[0][0], pairs[0][1], config_path)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(pairs), mp_context=ctx) as ex:
        futures = [ex.submit(worker, dev, b, config_path) for dev, b in pairs]
        return [r for f in futures for r in f.result()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="*", help="subset of models from the config")
    ap.add_argument("--glare", action="store_true", help="also test CLAHE / lower exposure on the best setup")
    ap.add_argument("--gpus", type=int, default=None, help="how many GPUs to use (default: all). Use 1 for clean latency numbers")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, e, out = cfg["data"], cfg["eval"], cfg["output_dir"]

    n_gpu = torch.cuda.device_count()
    n_use = min(args.gpus or n_gpu, n_gpu)
    devices = [f"cuda:{k}" for k in range(n_use)] or ["cpu"]
    for dev in devices:
        print("device:", dev, torch.cuda.get_device_name(int(dev[-1])) if dev.startswith("cuda") else "")
    if len(devices) > 1:
        print("note: models run in parallel on separate GPUs; for clean latency numbers rerun with --gpus 1")

    gt, load, image_ids = load_inputs(cfg, verbose=True)
    models = args.models or cfg["models"]
    jobs = [(m, p, None) for m in models for p in cfg["prompts"]]
    t0 = time.perf_counter()
    done = run_parallel(split_jobs(jobs, len(devices)), devices, args.config)
    print(f"all jobs finished in {time.perf_counter() - t0:.0f} s on {len(devices)} device(s)")
    ms_of = {(m, p): ms for m, p, pre, ms in done if pre is None}
    pd.DataFrame([dict(model=m, prompt=p, pre=pre or "original", ms_per_img=ms) for m, p, pre, ms in done]).to_csv(
        out / "preds" / "timings.csv", index=False)
    report(cfg, gt, load, models, ms_of, run_glare=(lambda gjobs: run_parallel(split_jobs(gjobs, len(devices)), devices, args.config)) if args.glare else None)


def report(cfg, gt, load, models, ms_of, run_glare=None, glare_from_files=False):
    """Tables, curves and failure sheets from the saved predictions. Also used by scripts/reevaluate.py (no GPU)."""
    d, e, out = cfg["data"], cfg["eval"], cfg["output_dir"]
    ignore = gt.attrs.get("ignore")

    all_preds, rows, curves = [], [], {}
    missing = [(m, p) for m in models for p in cfg["prompts"] if (m, p) not in ms_of]
    if missing:
        print(f"WARNING: {len(missing)} jobs failed and are left out of the table: {missing}")
    for mname in models:
        for prompt in cfg["prompts"]:
            if (mname, prompt) not in ms_of:
                continue
            preds = pd.read_csv(job_path(out, mname, prompt, None))
            ms = ms_of[(mname, prompt)]
            all_preds.append(preds.assign(model=mname, prompt=prompt))
            curve = sweep(preds, gt, e["thresholds"], e["iou_thr"], mode="stack", ignore=ignore)
            curve_iou = sweep(preds, gt, e["thresholds"], e["iou_thr"], mode="iou", ignore=ignore)
            curves[(mname, prompt)] = (curve, preds)
            best = operating_point(curve, e["max_fp_per_img"])
            strict = curve_iou.set_index("thr").loc[best.thr]
            rows.append(dict(model=mname, prompt=prompt, thr=best.thr, recall_wrapped=best.recall_wrapped,
                             recall_unwrapped=best.recall_unwrapped, recall_all=best.recall_all,
                             recall_wrapped_iou=strict.recall_wrapped, recall_all_iou=strict.recall_all,
                             fp_per_img=best.fp_per_img, ms_per_img=ms))
            print(f"{mname:22s} | {prompt:32s} | recall wrapped {best.recall_wrapped:.2f} | all {best.recall_all:.2f} | FP/img {best.fp_per_img:.2f} | {ms:.0f} ms")

    pd.concat(all_preds).to_csv(out / "predictions.csv", index=False)
    pd.concat([c.assign(model=m, prompt=p) for (m, p), (c, _) in curves.items()]).to_csv(out / "curves.csv", index=False)
    table = pd.DataFrame(rows).sort_values(["recall_wrapped", "recall_all"], ascending=False)
    table.to_csv(out / "results_table.csv", index=False)
    try:
        (out / "results_table.md").write_text(table.round(3).to_markdown(index=False), encoding="utf-8")
    except ImportError:
        print("tabulate not installed, skipping results_table.md")
    print("\n" + table.round(3).to_string(index=False))

    bm, bp, bthr = table.iloc[0][["model", "prompt", "thr"]]
    curve, preds = curves[(bm, bp)]
    recall_curve(curve, out / "recall_vs_threshold.png", f'{bm} | "{bp}"')
    ev = evaluate(preds, gt, bthr, e["iou_thr"], mode="stack", ignore=ignore)
    g = gt.set_index("gt_id")
    missed_w = [m for m in ev["missed"] if g.loc[m, "wrapped"]]
    crop_sheet([(f"#{g.loc[m, 'idx']}", g.loc[m, "image_id"], *with_context(g.loc[m], d.get("context_above", 1.5)), tuple(g.loc[m, ["x1", "y1", "x2", "y2"]])) for m in missed_w[:48]], load,
               out / "failures_missed_wrapped.png", title=f"missed wrapped pallets ({len(missed_w)})")
    crop_sheet([(f"FP {i}", i, *b) for i, *b in ev["fps"][:48]], load,
               out / "failures_false_positives.png", title=f"false positives ({len(ev['fps'])})")
    print(f"best: {bm} | '{bp}' @ {bthr} -> missed wrapped {len(missed_w)}, false positives {len(ev['fps'])}")

    if run_glare or glare_from_files:
        if glare_from_files:  # the glare runs belong to the best setup of the run that produced them
            done_g = [(m, p) for m in models for p in cfg["prompts"] if any(job_path(out, m, p, x) for x in PREPROCESS)]
            if done_g:
                bm, bp = done_g[0]
                bthr = table.set_index(["model", "prompt"]).loc[(bm, bp), "thr"]
                preds = curves[(bm, bp)][1]
                ev = evaluate(preds, gt, bthr, e["iou_thr"], mode="stack", ignore=ignore)
        gjobs = [(bm, bp, name) for name in PREPROCESS]
        if run_glare:
            run_glare(gjobs)
        gjobs = [j for j in gjobs if job_path(out, *j)]
        print(f"glare test on {bm} | '{bp}' @ {bthr}")
        res = [dict(variant="original", **{k: v for k, v in ev.items() if k not in ("missed", "fps")})]
        for _, _, name in gjobs:
            r = evaluate(pd.read_csv(job_path(out, bm, bp, name)), gt, bthr, e["iou_thr"], mode="stack", ignore=ignore)
            res.append(dict(variant=name, **{k: v for k, v in r.items() if k not in ("missed", "fps")}))
        glare = pd.DataFrame(res)
        glare.to_csv(out / "glare_experiment.csv", index=False)
        print("\n" + glare.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

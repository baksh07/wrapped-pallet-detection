"""Rebuild every table and plot from saved predictions, without a GPU.

    python scripts/reevaluate.py --config configs/local.yaml

Reads results/preds/*.csv (or *.csv.gz from the Kaggle run) and results/preds/timings.csv
(falls back to the ms_per_img column of an existing results_table.csv). Use it after changing the
evaluation, so the detectors never have to run again.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import job_path, load_inputs, report  # noqa: E402
from pallets.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg["output_dir"]

    timings = out / "preds" / "timings.csv"
    if timings.exists():
        t = pd.read_csv(timings)
        t = t[t.pre == "original"]
    else:
        t = pd.read_csv(out / "results_table.csv")
        print("no timings.csv, latency taken from the previous results_table.csv")
    ms_of = {(r.model, r.prompt): r.ms_per_img for r in t.itertuples()}
    ms_of = {k: v for k, v in ms_of.items() if job_path(out, k[0], k[1], None)}
    models = [m for m in cfg["models"] if any(k[0] == m for k in ms_of)]

    gt, load, _ = load_inputs(cfg, verbose=True)
    report(cfg, gt, load, models, ms_of, glare_from_files=True)


if __name__ == "__main__":
    main()

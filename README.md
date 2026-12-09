# Wrapped Pallet Detection

**Question:** can open-vocabulary detectors find pallets in warehouse images when the load is wrapped in stretch film?
Film reflects light and hides the pallet's edges, which makes classical detection hard.

**Plan**

| Stage | What | Status |
|---|---|---|
| 1. Zero-shot benchmark | Grounding DINO, OWLv2 and YOLO-World with several text prompts, no training. Recall reported separately for wrapped and unwrapped pallets. | in progress |
| 2. Fast detector | Use the best zero-shot model as a teacher to label images, train a small YOLO as the student. | planned |
| 3. Optimization | Export to ONNX / TensorRT FP16, target under 50 ms per image. | planned |

## Results

Results will be added here after the first run. Every number in this section comes from `results/`.

## Data

[LOCO, Logistics Objects in Context](https://github.com/tum-fml/loco) (TU Munich, CC0): real warehouse images with COCO boxes for pallets, forklifts and more.
I picked 200 images with pallets (fixed seed) and tagged every stretch-wrapped pallet by hand (`data/wrapped_ids.txt`). See `data/README.md`.

## How it works

- **Metric:** recall, split into wrapped and not wrapped, plus false positives per image and median latency per image.
- **Matching:** LOCO boxes cover only the wooden pallet base, while a detector may box the base together with the load on top.
  The main numbers use "stack" matching (same horizontal extent, bottom edges aligned, box reaches the base); strict IoU 0.5 is reported alongside.
- **Selection:** pallets at least 100 px on each side (close enough for a robot to act on).
- **Labels:** 200 images, 754 pallets, of which 83 (in 45 images) carry a stretch-wrapped load. Tagged by hand from crops that show the load above each pallet base.
  Rule: wrapped only when film around the load is visible (shine across several packs, wrinkles, a film edge). Single packs in their own plastic (for example bottle 6-packs), wooden pallet collars and empty pallets are not wrapped.
- **Operating point:** for each model and prompt, the confidence threshold with the highest recall at no more than 1 false positive per image.
- **Glare test:** the best setup is rerun with CLAHE and with lower exposure, to see whether reducing reflections at test time helps the wrapped pallets.

## Run it

```bash
pip install -r requirements.txt
export PALLETS_IMG_ROOT=/path/to/loco/images   # or set data.img_root in configs/default.yaml
python scripts/tag_wrapped.py --config configs/default.yaml   # selection + contact sheets for tagging
# write the sheet numbers of wrapped pallets into data/wrapped_ids.txt
python scripts/benchmark.py --config configs/default.yaml --glare
pytest -q
```

On Kaggle: `notebooks/kaggle_runner.ipynb` clones this repo and runs the same scripts on a free GPU.

**Multi-GPU:** `benchmark.py` uses every visible GPU. Jobs (model x prompt) are balanced across GPUs, one worker
process per GPU, so even a single-model run keeps both cards busy. The glare variants are split the same way. Latency numbers in a parallel run share the CPU, so the final
speed table is measured with `--gpus 1`.

## Layout

```
configs/default.yaml     all settings (paths, prompts, models, thresholds)
src/pallets/             data loading, detectors, evaluation, preprocessing, plots
scripts/                 tag_wrapped.py, benchmark.py (train.py and export.py in stage 2 and 3)
tests/                   unit tests for IoU matching and recall
results/                 tables and plots used in this README
```

## Credits

Mayershofer, C., Holm, D.-M., Molter, B., Fottner, J. "LOCO: Logistics Objects in Context." IEEE ICMLA 2020.

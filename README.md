# Wrapped Pallet Detection

**Question:** can open-vocabulary detectors find pallets in warehouse images when the load is wrapped in stretch film?
Film reflects light and hides the pallet's edges, which makes classical detection hard.

**Plan**

| Stage | What | Status |
|---|---|---|
| 1. Zero-shot benchmark | Grounding DINO, OWLv2 and YOLO-World with several text prompts, no training. Recall reported separately for wrapped and unwrapped pallets. | done |
| 2. Fast detector | Use the best zero-shot model as a teacher to label images, train a small YOLO as the student. | planned |
| 3. Optimization | Export to ONNX / TensorRT FP16, target under 50 ms per image. | planned |

## Results

Run on Kaggle, 2x Tesla T4, 4 models x 4 prompts, 200 images, 754 pallets (83 wrapped). Every number here comes from `results/`.
Latency is the median per image with both GPUs busy at the same time, so treat it as approximate.

**Operating point: at most 1 false positive per image** (best prompt per model, from `results/results_table.csv` and `results/curves.csv`)

| Model | Best prompt | Recall all | Recall wrapped | FP / image | ms / image |
|---|---|---|---|---|---|
| OWLv2 base | pallet | 0.15 | 0.05 | 0.50 | 628 |
| OWLv2 base | pallet wrapped in plastic film | 0.10 | 0.12 | 0.81 | 659 |
| Grounding DINO tiny | wooden pallet | 0.11 | 0.05 | 0.94 | 636 |
| Grounding DINO tiny | pallet wrapped in plastic film | 0.07 | 0.08 | 0.70 | 562 |
| YOLO-World v2 x | stretch-wrapped pallet load | 0.04 | 0.04 | 0.40 | 95 |
| YOLO-World v2 s | wooden pallet | 0.01 | 0.00 | 0.03 | 16 |

**Looser and lowest thresholds** (same predictions)

| Model | Recall all at <= 5 FP / image | Recall all at threshold 0.01 | FP / image at 0.01 |
|---|---|---|---|
| OWLv2 base | 0.29 | 0.98 | 422 |
| Grounding DINO tiny | 0.24 | 0.89 | 183 |
| YOLO-World v2 x | 0.04 | 0.04 | 0.4 |

**Findings**

1. **No zero-shot model is usable as is.** At 1 false positive per image the best model finds 15% of pallets, and at most 12% of the wrapped ones.
2. **OWLv2 and Grounding DINO do see the pallets, but their scores do not separate them.** At the lowest threshold they find 98% and 89% of all pallets (98% and 84% of the wrapped ones), buried among hundreds of other boxes per image. The knowledge is there; the ranking is the problem. That is what fine-tuning or distillation fixes, so stage 2 is justified.
3. **YOLO-World is fast but blind to pallets.** 16 ms (v2-s) and 85 to 95 ms (v2-x) per image, yet it gives "pallet" a score below 0.01 and finds at most 4%. It does detect "box" and "shelf", so the gap is in its vocabulary, not the images.
4. **Naming the film helps a little on wrapped pallets.** "pallet wrapped in plastic film" gives the best wrapped recall for both OWLv2 (0.12 vs 0.05) and Grounding DINO (0.08 vs 0.06), at the cost of recall on unwrapped pallets.
5. **Reducing glare at test time does not help.** On Grounding DINO with the film prompt, CLAHE and lower exposure leave wrapped recall at 0.08 (`results/glare_experiment.csv`). Glare is better handled in training, with augmentation.
6. **Many false positives are near misses.** Common ones: a box around two neighbouring pallets at once, or a whole rack aisle. Detections on pallets smaller than 100 px are ignored instead of counted (4,582 such pallets in the 200 images, `results/ignore_regions.csv`), which removed 19% to 41% of the false positives at the operating points.
7. **Too slow for a robot.** OWLv2 and Grounding DINO take 550 to 690 ms per image on a T4, more than 10x the 50 ms target. They can only serve as offline teachers.

**Next (stage 2):** label the LOCO training images with OWLv2 at a low threshold, filter the labels, and train a small YOLO student on both GPUs; then export it for the 50 ms target (stage 3).

![Recall vs threshold](results/recall_vs_threshold.png)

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
- **Ignored pallets:** pallets under 100 px are not scored, and a detection on one of them counts as neither a hit nor a false positive (like COCO "crowd" regions).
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
scripts/                 tag_wrapped.py, benchmark.py, reevaluate.py (no GPU: rebuilds tables from saved predictions)
tests/                   unit tests for IoU matching and recall
results/                 tables and plots used in this README
```

## Credits

Mayershofer, C., Holm, D.-M., Molter, B., Fottner, J. "LOCO: Logistics Objects in Context." IEEE ICMLA 2020.

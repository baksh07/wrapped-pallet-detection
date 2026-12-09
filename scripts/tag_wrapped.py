"""Step 0: pick the images, save the ground truth and make contact sheets for tagging wrapped pallets by hand.

    python scripts/tag_wrapped.py --config configs/default.yaml

Then open results/tagging/page_*.png and write the numbers (#12 -> 12) of every pallet carrying a stretch-wrapped
load into data/wrapped_ids.txt, separated by spaces or new lines. The red box marks the pallet base that is scored.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pallets.config import load_config
from pallets.data import ImageCache, index_images, load_coco, select_images
from pallets.viz import crop_sheet, with_context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--per-page", type=int, default=64)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d, out = cfg["data"], cfg["output_dir"]

    coco = load_coco(d["ann_path"], d.get("ann_url"))
    files = index_images(d["img_root"])
    print(f"{len(coco['images'])} annotated images in JSON, {len(files)} image files under {d['img_root']}")

    paths, gt = select_images(coco, files, d["n_images"], d["seed"], d["min_box_side"])
    gt["file_name"] = gt.image_id.map(lambda i: paths[i].name)
    gt.to_csv(out / "ground_truth.csv", index=False)
    print(f"selected {len(paths)} images with {len(gt)} pallets -> {out / 'ground_truth.csv'}")

    sheets = out / "tagging"
    sheets.mkdir(exist_ok=True)
    load = ImageCache(paths)
    ctx = d.get("context_above", 1.5)
    items = [(f"#{r.idx}", r.image_id, *with_context(r, ctx), (r.x1, r.y1, r.x2, r.y2)) for r in gt.itertuples()]
    for k in range(0, len(items), args.per_page):
        page = k // args.per_page
        crop_sheet(items[k:k + args.per_page], load, sheets / f"page_{page:02d}.png", title=f"page {page}: numbers of wrapped pallets -> data/wrapped_ids.txt (red box = scored pallet base)")
    print(f"contact sheets -> {sheets}")


if __name__ == "__main__":
    main()

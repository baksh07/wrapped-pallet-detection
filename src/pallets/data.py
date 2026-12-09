"""LOCO loading, image selection and ground truth."""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import resolve

IMG_EXT = {".jpg", ".jpeg", ".png"}


def load_coco(ann_path: str | Path, ann_url: str | None = None) -> dict:
    ann_path = resolve(ann_path)
    if not ann_path.exists():
        if not ann_url:
            raise FileNotFoundError(ann_path)
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ann_url, ann_path)
    if open(ann_path, "rb").read(40).startswith(b"version https://git-lfs"):
        raise RuntimeError(f"{ann_path} is a Git LFS pointer. Download the JSON by hand and set data.ann_path.")
    with open(ann_path, encoding="utf-8") as f:
        return json.load(f)


def index_images(img_root: str | Path) -> dict[str, Path]:
    """Map file name -> path for every image under img_root (LOCO uses sub-folders)."""
    return {p.name: p for p in Path(img_root).rglob("*") if p.suffix.lower() in IMG_EXT}


def pallet_category_ids(coco: dict) -> list[int]:
    return [c["id"] for c in coco["categories"] if c["name"].lower().strip() == "pallet"]


def select_images(coco: dict, files: dict[str, Path], n: int, seed: int, min_box_side: float):
    """Pick n images that contain at least one pallet and return (image_paths, ground_truth)."""
    cat_ids = set(pallet_category_ids(coco))
    if not cat_ids:
        raise ValueError(f"No 'pallet' category in {[c['name'] for c in coco['categories']]}")
    images = {im["id"]: im for im in coco["images"]}

    boxes: dict[int, list[list[float]]] = {}
    for a in coco["annotations"]:
        if a["category_id"] in cat_ids:
            x, y, w, h = a["bbox"]
            if min(w, h) >= min_box_side:
                boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])

    candidates = sorted(i for i in boxes if Path(images[i]["file_name"]).name in files)
    random.Random(seed).shuffle(candidates)
    chosen = candidates[:n]

    paths = {i: files[Path(images[i]["file_name"]).name] for i in chosen}
    gt = pd.DataFrame(
        [dict(image_id=i, gt_id=f"{i}_{k}", x1=b[0], y1=b[1], x2=b[2], y2=b[3])
         for i in chosen for k, b in enumerate(boxes[i])]
    )
    return paths, gt


def read_wrapped_ids(path: str | Path) -> set[str]:
    p = resolve(path)
    if not p.exists():
        return set()
    return {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}


class ImageCache:
    """Loads each image once (200 images fit easily in memory)."""

    def __init__(self, paths: dict[int, Path]):
        self.paths = paths
        self._cache: dict[int, Image.Image] = {}

    def __call__(self, image_id: int) -> Image.Image:
        if image_id not in self._cache:
            self._cache[image_id] = Image.open(self.paths[image_id]).convert("RGB")
        return self._cache[image_id]

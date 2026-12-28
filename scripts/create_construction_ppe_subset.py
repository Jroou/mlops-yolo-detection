#!/usr/bin/env python3
"""Create a small YOLO subset of the Construction-PPE dataset.

Copies a random (seeded) sample of images and their label files from the full
dataset into a new dataset directory and writes a matching data.yaml.

The Ultralytics Construction-PPE archive may ship without a ``test`` split. In
that case the test subset is sampled from validation images that were *not*
picked for the val subset, so val and test never overlap.

Example:
    python scripts/create_construction_ppe_subset.py
    python scripts/create_construction_ppe_subset.py --train 50 --val 20 --test 20 --overwrite
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        return []
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("datasets/construction-ppe"), help="full dataset dir")
    p.add_argument("--output", type=Path, default=Path("datasets/construction-ppe-small"), help="subset dir")
    p.add_argument("--train", type=int, default=100, help="number of train images (default: 100)")
    p.add_argument("--val", type=int, default=30, help="number of val images (default: 30)")
    p.add_argument("--test", type=int, default=30, help="number of test images (default: 30)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    p.add_argument("--overwrite", action="store_true", help="remove the output dir if it exists")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    counts = {"train": args.train, "val": args.val, "test": args.test}
    if any(n < 0 for n in counts.values()):
        print("ERROR: counts must be non-negative", file=sys.stderr)
        return 1

    src, out = args.source, args.output
    src_yaml = src / "data.yaml"
    if not src_yaml.is_file():
        print(f"ERROR: {src_yaml} not found. Download the full dataset first.", file=sys.stderr)
        return 1

    if out.exists():
        if not args.overwrite:
            print(f"ERROR: {out} already exists. Use --overwrite to recreate it.", file=sys.stderr)
            return 1
        shutil.rmtree(out)

    with open(src_yaml, encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]

    rng = random.Random(args.seed)
    pools = {s: list_images(src / "images" / s) for s in SPLITS}

    # Pick train/val first; fall back to unused val images when test is absent.
    picked: dict[str, list[Path]] = {}
    for split in ("train", "val"):
        pool = pools[split]
        if counts[split] > len(pool):
            print(f"ERROR: requested {counts[split]} {split} images, only {len(pool)} available", file=sys.stderr)
            return 1
        picked[split] = rng.sample(pool, counts[split])

    if pools["test"]:
        test_pool = pools["test"]
        test_note = "source test split"
    else:
        used = set(picked["val"])
        test_pool = [p for p in pools["val"] if p not in used]
        test_note = "no test split in source: sampled from val images not used in val subset"
    if counts["test"] > len(test_pool):
        print(f"ERROR: requested {counts['test']} test images, only {len(test_pool)} available", file=sys.stderr)
        return 1
    picked["test"] = rng.sample(test_pool, counts["test"])
    test_label_split = "test" if pools["test"] else "val"

    for split in SPLITS:
        img_out = out / "images" / split
        lbl_out = out / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        label_split = test_label_split if split == "test" else split
        for img in sorted(picked[split]):
            shutil.copy2(img, img_out / img.name)
            lbl = src / "labels" / label_split / f"{img.stem}.txt"
            if lbl.is_file():
                shutil.copy2(lbl, lbl_out / lbl.name)
            else:
                # YOLO treats an empty label file as "background image".
                (lbl_out / f"{img.stem}.txt").touch()
                print(f"WARNING: no label for {img.name}; created empty label")

    data = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    print(f"Created {out}  (seed={args.seed})")
    for split in SPLITS:
        print(f"  {split}: {len(picked[split])} images")
    print(f"  test source: {test_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

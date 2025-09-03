from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from ..configuration import DOCLAYNET_TYPE_BY_ID


@dataclass(frozen=True)
class SplitConfig:
    val_ratio: float
    test_ratio: float
    seed: int


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def discover_document_jsons(annotations_dir: Path) -> List[Path]:
    all_jsons = sorted(p for p in annotations_dir.glob("*.json"))
    # Skip any already-aggregated split files if present
    skip_names = {"train.json", "val.json", "test.json"}
    return [p for p in all_jsons if p.name not in skip_names]


def split_documents(docs: List[Path], cfg: SplitConfig) -> Tuple[List[Path], List[Path], List[Path]]:
    rng = random.Random(cfg.seed)
    shuffled = docs[:]
    rng.shuffle(shuffled)

    total = len(shuffled)
    num_val = int(round(total * cfg.val_ratio))
    num_test = int(round(total * cfg.test_ratio))
    num_train = max(0, total - num_val - num_test)

    train_docs = shuffled[:num_train]
    val_docs = shuffled[num_train : num_train + num_val]
    test_docs = shuffled[num_train + num_val : num_train + num_val + num_test]
    return train_docs, val_docs, test_docs


def build_global_categories() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    items = sorted(DOCLAYNET_TYPE_BY_ID.items(), key=lambda kv: kv[0])
    categories = [{"id": cid, "name": name, "supercategory": "document"} for cid, name in items]
    name_to_id = {name: cid for cid, name in items}
    return categories, name_to_id


def try_symlink(src: Path, dst: Path) -> None:
    try:
        if dst.exists() or dst.is_symlink():
            return
        ensure_dir(dst.parent)
        os.symlink(src, dst)
    except OSError:
        # Fallback to copy if symlink not permitted
        if not dst.exists():
            ensure_dir(dst.parent)
            shutil.copy2(src, dst)


def aggregate_docs_for_split(
    doc_jsons: Iterable[Path],
    in_images_root: Path,
    out_images_split_dir: Path,
    next_image_id_start: int,
    next_ann_id_start: int,
    name_to_global_cat_id: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    images_out: List[Dict[str, Any]] = []
    annotations_out: List[Dict[str, Any]] = []
    next_image_id = next_image_id_start
    next_ann_id = next_ann_id_start

    for doc_path in doc_jsons:
        with doc_path.open("r", encoding="utf-8") as f:
            doc_coco = json.load(f)

        # Build local id->name mapping from the doc's categories
        local_id_to_name: Dict[int, str] = {int(c["id"]): str(c["name"]) for c in doc_coco.get("categories", [])}

        # Derive document base name to locate images
        # Assumes original file_name like "images/{doc_base}/{file}.jpg"
        # We'll preserve doc_base under each split dir to avoid filename collisions
        # We detect doc_base per-image from its path segment after "images/"
        local_image_id_to_new: Dict[int, int] = {}

        for img in doc_coco.get("images", []):
            original_file_name = str(img.get("file_name"))
            parts = Path(original_file_name).parts
            # Expected: ("images", doc_base, filename)
            if len(parts) >= 3 and parts[0] == "images":
                doc_base = parts[1]
                file_basename = parts[-1]
                src_path = in_images_root / doc_base / file_basename
                dst_rel = Path(doc_base) / file_basename
            else:
                # Fallback: treat entire name as a basename within doc directory inferred from json filename stem
                doc_base = doc_path.stem
                file_basename = Path(original_file_name).name
                src_path = in_images_root / doc_base / file_basename
                dst_rel = Path(doc_base) / file_basename

            new_image_id = next_image_id
            next_image_id += 1
            local_image_id_to_new[int(img["id"])] = new_image_id

            # Link/copy image into split dir
            dst_path = out_images_split_dir / dst_rel
            try_symlink(src_path, dst_path)

            images_out.append(
                {
                    "id": new_image_id,
                    # file_name should be relative to the split's image_root
                    # e.g., for train split, image_root=/.../images/train and file_name="{doc_base}/{file}"
                    "file_name": str(dst_rel),
                    "width": int(img["width"]),
                    "height": int(img["height"]),
                }
            )

        for ann in doc_coco.get("annotations", []):
            old_img_id = int(ann["image_id"])
            new_img_id = local_image_id_to_new.get(old_img_id)
            if new_img_id is None:
                continue

            local_cat_id = int(ann["category_id"]) if not isinstance(ann["category_id"], str) else int(ann["category_id"])  # enforce int
            cat_name = local_id_to_name.get(local_cat_id)
            if cat_name is None:
                continue

            global_cat_id = name_to_global_cat_id.get(cat_name)
            if global_cat_id is None:
                # Skip unknown categories
                continue

            bbox = ann.get("bbox", [0, 0, 1, 1])
            w = float(bbox[2]) if len(bbox) >= 3 else 1.0
            h = float(bbox[3]) if len(bbox) >= 4 else 1.0

            annotations_out.append(
                {
                    "id": next_ann_id,
                    "image_id": new_img_id,
                    "category_id": int(global_cat_id),
                    "bbox": [float(bbox[0]), float(bbox[1]), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
            )
            next_ann_id += 1

    return images_out, annotations_out, next_image_id, next_ann_id


def write_coco(out_path: Path, images: List[Dict[str, Any]], annotations: List[Dict[str, Any]], categories: List[Dict[str, Any]]) -> None:
    ensure_dir(out_path.parent)
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-document COCO JSONs into train/val/test splits with consistent categories.")
    parser.add_argument("--in-annotations-dir", required=True, help="Directory containing per-document COCO JSONs (outputs of convert_to_coco.py)")
    parser.add_argument("--in-images-root", required=True, help="Root images directory containing per-document subfolders (as created by convert_to_coco.py)")
    parser.add_argument("--out-root", required=True, help="Output dataset root; will write images/{split}/ and annotations/{split}.json")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio (default: 0.2)")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Test ratio (default: 0.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting (default: 42)")

    args = parser.parse_args()

    in_ann_dir = Path(args["in_annotations_dir"]) if isinstance(args, dict) else Path(args.in_annotations_dir)
    in_img_root = Path(args["in_images_root"]) if isinstance(args, dict) else Path(args.in_images_root)
    out_root = Path(args["out_root"]) if isinstance(args, dict) else Path(args.out_root)

    cfg = SplitConfig(val_ratio=float(args.val_ratio), test_ratio=float(args.test_ratio), seed=int(args.seed))

    if cfg.val_ratio + cfg.test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    docs = discover_document_jsons(in_ann_dir)
    if not docs:
        raise FileNotFoundError(f"No document JSONs found under: {in_ann_dir}")

    train_docs, val_docs, test_docs = split_documents(docs, cfg)

    categories, name_to_global_id = build_global_categories()

    out_images_train = out_root / "images" / "train"
    out_images_val = out_root / "images" / "val"
    out_images_test = out_root / "images" / "test"
    out_annotations_dir = out_root / "annotations"
    ensure_dir(out_images_train)
    ensure_dir(out_images_val)
    if cfg.test_ratio > 0.0:
        ensure_dir(out_images_test)
    ensure_dir(out_annotations_dir)

    next_image_id = 1
    next_ann_id = 1

    # Train
    train_images, train_anns, next_image_id, next_ann_id = aggregate_docs_for_split(
        train_docs,
        in_img_root,
        out_images_train,
        next_image_id,
        next_ann_id,
        name_to_global_id,
    )
    write_coco(out_annotations_dir / "train.json", train_images, train_anns, categories)

    # Val
    val_images, val_anns, next_image_id, next_ann_id = aggregate_docs_for_split(
        val_docs,
        in_img_root,
        out_images_val,
        next_image_id,
        next_ann_id,
        name_to_global_id,
    )
    write_coco(out_annotations_dir / "val.json", val_images, val_anns, categories)

    # Test (optional)
    if test_docs:
        test_images, test_anns, next_image_id, next_ann_id = aggregate_docs_for_split(
            test_docs,
            in_img_root,
            out_images_test,
            next_image_id,
            next_ann_id,
            name_to_global_id,
        )
        write_coco(out_annotations_dir / "test.json", test_images, test_anns, categories)

    print("Aggregation complete.")
    print(f"Train docs: {len(train_docs)}, Val docs: {len(val_docs)}, Test docs: {len(test_docs)}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    main()



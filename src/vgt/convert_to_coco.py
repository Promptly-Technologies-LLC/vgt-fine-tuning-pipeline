#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple

from pdf2image import convert_from_path
from PIL import Image


@dataclass(frozen=True)
class SourceBox:
    left: float
    top: float
    width: float
    height: float
    page_number: int
    page_width: int
    page_height: int
    text: str
    type: str
    id: str


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def render_pdf_to_images(
    pdf_path: str,
    out_dir: str,
    dpi: int = 144,
    image_format: str = "JPEG",
    jpeg_quality: int = 90,
) -> List[Tuple[str, int, int]]:
    """
    Render a PDF to images.
    Returns a list of tuples: (file_name, width, height) in the order of pages (1-indexed).
    """
    ensure_dir(out_dir)
    pages: List[Image.Image] = convert_from_path(pdf_path, dpi=dpi)
    image_infos: List[Tuple[str, int, int]] = []
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    for idx, page in enumerate(pages, start=1):
        ext = "jpg" if image_format.upper() == "JPEG" else "png"
        file_name = f"{base}_{idx:04d}.{ext}"
        save_path = os.path.join(out_dir, file_name)
        save_kwargs: Dict[str, Any] = {"format": image_format.upper()}
        if image_format.upper() == "JPEG":
            save_kwargs["quality"] = jpeg_quality
        page.convert("RGB").save(save_path, **save_kwargs)
        width, height = page.size
        image_infos.append((file_name, width, height))
    return image_infos


def load_boxes(json_path: str) -> List[SourceBox]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    boxes: List[SourceBox] = []
    for obj in raw:
        boxes.append(
            SourceBox(
                left=float(obj["left"]),
                top=float(obj["top"]),
                width=float(obj["width"]),
                height=float(obj["height"]),
                page_number=int(obj["page_number"]),
                page_width=int(obj["page_width"]),
                page_height=int(obj["page_height"]),
                text=str(obj.get("text", "")),
                type=str(obj.get("type", "unknown")),
                id=str(obj.get("id", "")),
            )
        )
    return boxes


def build_categories(types: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    unique = sorted(set(types))
    categories = [{"id": idx + 1, "name": name, "supercategory": "document"} for idx, name in enumerate(unique)]
    mapping = {c["name"]: c["id"] for c in categories}
    return categories, mapping


def clip(val: int, lo: int, hi: int) -> int:
    return max(lo, min(val, hi))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDF + JSON annotations to COCO format")
    parser.add_argument("--pdf", required=True, help="Path to the input PDF file")
    parser.add_argument("--json", required=True, help="Path to the JSON annotations (custom format)")
    parser.add_argument(
        "--out-root",
        default="datasets/my_dataset",
        help="Root output directory containing images/ and annotations/ (default: datasets/my_dataset)",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Optional override for images output directory. Defaults to {out-root}/images/{pdf_stem}",
    )
    parser.add_argument(
        "--annotations-path",
        default=None,
        help="Optional override for annotations JSON path. Defaults to {out-root}/annotations/{pdf_stem}.json",
    )
    parser.add_argument("--dpi", type=int, default=144, help="DPI for PDF rendering (default: 144)")
    parser.add_argument(
        "--image-format",
        choices=["jpeg", "png"],
        default="jpeg",
        help="Output image format (default: jpeg)",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality (default: 90)")

    args = parser.parse_args()

    pdf_path = args.pdf
    json_path = args.json
    coco_root = args.out_root
    doc_base = os.path.splitext(os.path.basename(pdf_path))[0]
    images_dir = args.images_dir or os.path.join(coco_root, "images", doc_base)
    annotations_dir = os.path.join(coco_root, "annotations")
    out_json = args.annotations_path or os.path.join(annotations_dir, f"{doc_base}.json")

    ensure_dir(images_dir)
    ensure_dir(annotations_dir)

    # 1) Render PDF pages -> images
    image_infos = render_pdf_to_images(
        pdf_path,
        images_dir,
        dpi=args.dpi,
        image_format=args.image_format.upper(),
        jpeg_quality=args.jpeg_quality,
    )
    # Map page_number (1-indexed) → image_id and metadata
    images: List[Dict[str, Any]] = []
    page_to_image_id: Dict[int, int] = {}
    for idx, (file_name, width, height) in enumerate(image_infos, start=1):
        images.append(
            {
                "id": idx,
                "file_name": os.path.join("images", doc_base, file_name),  # relative inside COCO
                "width": width,
                "height": height,
            }
        )
        page_to_image_id[idx] = idx

    # 2) Load source boxes
    boxes = load_boxes(json_path)

    # 3) Build categories from "type"
    types = [b.type for b in boxes]
    categories, type_to_cat_id = build_categories(types)

    # 4) Convert annotations with scaling from PDF points to image pixels
    # Source JSON appears to use PDF points with page_width=612, page_height=792 (US Letter @ 72dpi)
    annotations: List[Dict[str, Any]] = []
    ann_id = 1
    for b in boxes:
        if b.page_number not in page_to_image_id:
            # If the JSON has pages that aren't rendered, skip
            continue
        image_id = page_to_image_id[b.page_number]
        img_meta = next(i for i in images if i["id"] == image_id)
        img_w, img_h = img_meta["width"], img_meta["height"]

        # Scale factors from PDF units to rendered pixels
        scale_x = img_w / float(b.page_width)
        scale_y = img_h / float(b.page_height)

        x = int(round(b.left * scale_x))
        y = int(round(b.top * scale_y))
        w = int(round(b.width * scale_x))
        h = int(round(b.height * scale_y))

        # Clip to image bounds and skip degenerate boxes
        x = clip(x, 0, img_w - 1)
        y = clip(y, 0, img_h - 1)
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))

        category_id = type_to_cat_id.get(b.type, None)
        if category_id is None:
            continue

        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [x, y, w, h],
                "area": float(w * h),
                "iscrowd": 0,
                # Optional custom fields (kept if your training pipeline tolerates extras):
                "attributes": {"source_id": b.id},
                "text": b.text,
            }
        )
        ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)

    print(f"Wrote COCO: {out_json}")
    print(f"Images under: {images_dir}")
    print(f"Images count: {len(images)}, Annotations count: {len(annotations)}, Categories: {len(categories)}")


if __name__ == "__main__":
    main()
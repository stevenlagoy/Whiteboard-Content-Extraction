
import argparse
import random
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

KEYFRAME_IDS = [
    "10423",
    "18212",
    "21894",
    "34514",
    "45437",
    "70032",
    "79073",
]

CLASS_NAME = "text"


# ---------------------------------------------------------
# XML parsing
# ---------------------------------------------------------

def load_portions(xml_path):
    """
    Read AccessMath portions.xml.

    Expected structure:
        Annotations
          KeyFrames
            KeyFrame
              Index
              Portions
                KeyFramePortion
                  X, Y, W, H
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = {}

    for keyframe in root.findall(".//KeyFrame"):
        index_element = keyframe.find("Index")

        if index_element is None:
            continue

        frame_id = index_element.text.strip()

        boxes = []

        for portion in keyframe.findall(".//KeyFramePortion"):
            x = portion.findtext("X")
            y = portion.findtext("Y")
            w = portion.findtext("W")
            h = portion.findtext("H")

            if None in (x, y, w, h):
                continue

            x = float(x)
            y = float(y)
            w = float(w)
            h = float(h)

            if w <= 0 or h <= 0:
                continue

            boxes.append((x, y, x + w, y + h))

        annotations[frame_id] = boxes

    return annotations


# ---------------------------------------------------------
# Bounding-box validation
# ---------------------------------------------------------

def clamp_box(box, image_width, image_height):
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(round(x1)), image_width - 1))
    y1 = max(0, min(int(round(y1)), image_height - 1))
    x2 = max(0, min(int(round(x2)), image_width))
    y2 = max(0, min(int(round(y2)), image_height))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# ---------------------------------------------------------
# Pascal VOC annotation generation
# ---------------------------------------------------------

def create_voc_annotation(
        image_path,
        boxes,
        annotation_path
):
    with Image.open(image_path) as image:
        width, height = image.size

    root = ET.Element("annotation")

    ET.SubElement(root, "folder").text = "JPEGImages"
    ET.SubElement(root, "filename").text = image_path.name

    size = ET.SubElement(root, "size")

    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"

    ET.SubElement(root, "segmented").text = "0"

    for box in boxes:
        x1, y1, x2, y2 = box

        obj = ET.SubElement(root, "object")

        ET.SubElement(obj, "name").text = CLASS_NAME
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"

        bbox = ET.SubElement(obj, "bndbox")

        ET.SubElement(bbox, "xmin").text = str(x1)
        ET.SubElement(bbox, "ymin").text = str(y1)
        ET.SubElement(bbox, "xmax").text = str(x2)
        ET.SubElement(bbox, "ymax").text = str(y2)

    tree = ET.ElementTree(root)

    ET.indent(tree, space="  ")

    tree.write(
        annotation_path,
        encoding="utf-8",
        xml_declaration=True
    )


# ---------------------------------------------------------
# Visualization
# ---------------------------------------------------------

def create_preview(image_path, boxes, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            f"Text {i}",
            fill="red",
            font=font
        )

    image.save(output_path)


# ---------------------------------------------------------
# Main dataset preparation
# ---------------------------------------------------------

def prepare_dataset(
        images_dir,
        portions_xml,
        output_dir,
        test_ratio,
        seed
):
    images_dir = Path(images_dir)
    portions_xml = Path(portions_xml)
    output_dir = Path(output_dir)

    if not images_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {images_dir}"
        )

    if not portions_xml.exists():
        raise FileNotFoundError(
            f"Annotation XML not found: {portions_xml}"
        )

    annotations = load_portions(portions_xml)

    # Find images using the AccessMath frame indices.
    image_lookup = {}

    for frame_id in KEYFRAME_IDS:
        candidates = [
            images_dir / f"{frame_id}.png",
            images_dir / f"{frame_id}.jpg",
            images_dir / f"{frame_id}.jpeg"
        ]

        image_path = next(
            (p for p in candidates if p.exists()),
            None
        )

        if image_path is not None:
            image_lookup[frame_id] = image_path

    if not image_lookup:
        raise RuntimeError(
            "No matching keyframe images were found."
        )

    # Create output directories.
    jpeg_dir = output_dir / "JPEGImages"
    annotation_dir = output_dir / "Annotations"
    image_sets_dir = output_dir / "ImageSets" / "Main"
    preview_dir = output_dir / "previews"

    for directory in [
        jpeg_dir,
        annotation_dir,
        image_sets_dir,
        preview_dir
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    # Build the image/annotation records.
    records = []

    for frame_id, source_image in image_lookup.items():

        if frame_id not in annotations:
            print(f"[WARNING] No annotations for {frame_id}")
            continue

        with Image.open(source_image) as image:
            width, height = image.size

        valid_boxes = []

        for box in annotations[frame_id]:
            clamped = clamp_box(box, width, height)

            if clamped is not None:
                valid_boxes.append(clamped)

        if not valid_boxes:
            print(f"[WARNING] No valid boxes for {frame_id}")
            continue

        image_name = f"{frame_id}.jpg"

        destination_image = jpeg_dir / image_name
        destination_xml = annotation_dir / f"{frame_id}.xml"
        destination_preview = preview_dir / image_name

        # Convert PNG to JPEG for a consistent VOC dataset.
        with Image.open(source_image) as image:
            image.convert("RGB").save(
                destination_image,
                quality=95
            )

        create_voc_annotation(
            destination_image,
            valid_boxes,
            destination_xml
        )

        create_preview(
            destination_image,
            valid_boxes,
            destination_preview
        )

        records.append(frame_id)

        print(
            f"[OK] {frame_id}: "
            f"{len(valid_boxes)} bounding boxes"
        )

    if len(records) < 2:
        raise RuntimeError(
            "At least two annotated images are required "
            "for a train/test split."
        )

    # Shuffle and split at the image/keyframe level.
    random.seed(seed)
    random.shuffle(records)

    test_count = max(
        1,
        round(len(records) * test_ratio)
    )

    test_ids = records[:test_count]
    train_ids = records[test_count:]

    # Write VOC image lists (IDs without extensions).
    (image_sets_dir / "train.txt").write_text(
        "\n".join(train_ids) + "\n",
        encoding="utf-8"
    )

    (image_sets_dir / "test.txt").write_text(
        "\n".join(test_ids) + "\n",
        encoding="utf-8"
    )

    (image_sets_dir / "trainval.txt").write_text(
        "\n".join(train_ids) + "\n",
        encoding="utf-8"
    )

    print("\n========== DATASET SUMMARY ==========")
    print(f"Total images: {len(records)}")
    print(f"Training images: {len(train_ids)}")
    print(f"Testing images: {len(test_ids)}")
    print(f"Output directory: {output_dir}")

    print("\nTraining:", train_ids)
    print("Testing:", test_ids)

    print("\nPreview images:")
    print(preview_dir)

    print("\nDataset preparation complete.")


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Convert AccessMath annotations "
                    "into a Pascal VOC TextBoxes dataset."
    )

    parser.add_argument(
        "--images-dir",
        required=True,
        help="Directory containing the seven keyframe PNGs."
    )

    parser.add_argument(
        "--portions-xml",
        required=True,
        help="Path to AccessMath portions.xml."
    )

    parser.add_argument(
        "--output-dir",
        default="data/accessmath_textboxes",
        help="Output dataset directory."
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.30,
        help="Fraction of images reserved for testing."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if not 0 < args.test_ratio < 1:
        parser.error("--test-ratio must be between 0 and 1.")

    prepare_dataset(
        images_dir=args.images_dir,
        portions_xml=args.portions_xml,
        output_dir=args.output_dir,
        test_ratio=args.test_ratio,
        seed=args.seed
    )

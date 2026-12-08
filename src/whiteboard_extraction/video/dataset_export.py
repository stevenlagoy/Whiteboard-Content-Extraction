"""Export TextBoxes predictions from selected lecture-video keyframes.

The resulting annotations are pseudo-labels. Review/correct them before using
this dataset as ground truth for training another detector.
"""

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


class TextBoxesDatasetExporter:
    """Write frames, VOC XML boxes, crops, visualizations, and a CSV manifest."""

    def __init__(self, output_dir: Path, video_path: Path):
        self.output_dir = Path(output_dir)
        self.video_path = Path(video_path)
        self.frames_dir = self.output_dir / "JPEGImages"
        self.annotations_dir = self.output_dir / "Annotations"
        self.portions_dir = self.output_dir / "portions"
        self.visualization_dir = self.output_dir / "visualization"
        for directory in (
            self.frames_dir,
            self.annotations_dir,
            self.portions_dir,
            self.visualization_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.manifest_rows = []

    @staticmethod
    def _clip_box(box, width, height):
        x, y, box_width, box_height = map(int, box)
        x1 = max(0, min(width, x))
        y1 = max(0, min(height, y))
        x2 = max(0, min(width, x + box_width))
        y2 = max(0, min(height, y + box_height))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2 - x1, y2 - y1

    def add_frame(self, frame_name: str, timestamp: float,
                  frame: np.ndarray, boxes: list[tuple[int, int, int, int]]):
        """Export one original frame and its detected boxes."""
        if frame is None or frame.size == 0:
            raise ValueError(f"Cannot export empty frame: {frame_name}")

        height, width = frame.shape[:2]
        stem = Path(frame_name).stem
        image_filename = f"{stem}.jpg"
        image_path = self.frames_dir / image_filename
        if not cv2.imwrite(str(image_path), frame):
            raise OSError(f"Could not write image: {image_path}")

        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "JPEGImages"
        ET.SubElement(root, "filename").text = image_filename
        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Lecture video pseudo-labels"
        ET.SubElement(source, "video").text = str(self.video_path)
        ET.SubElement(root, "timestamp_seconds").text = f"{timestamp:.3f}"
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = str(frame.shape[2] if frame.ndim == 3 else 1)
        ET.SubElement(root, "segmented").text = "0"
        ET.SubElement(root, "pseudo_label").text = "1"

        annotated = frame.copy()
        crop_dir = self.portions_dir / stem
        crop_dir.mkdir(parents=True, exist_ok=True)
        valid_count = 0

        for index, raw_box in enumerate(boxes, start=1):
            box = self._clip_box(raw_box, width, height)
            if box is None:
                continue
            x, y, box_width, box_height = box
            x2, y2 = x + box_width, y + box_height
            valid_count += 1

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = "text"
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            # Keep difficult=0 so the Caffe detector can train on the object.
            # The annotation-level pseudo_label flag records its unverified origin.
            ET.SubElement(obj, "difficult").text = "0"
            bndbox = ET.SubElement(obj, "bndbox")
            # Pascal VOC coordinates are 1-based; x2/y2 are exclusive
            # OpenCV bounds, so they are the matching 1-based inclusive maxima.
            ET.SubElement(bndbox, "xmin").text = str(x + 1)
            ET.SubElement(bndbox, "ymin").text = str(y + 1)
            ET.SubElement(bndbox, "xmax").text = str(x2)
            ET.SubElement(bndbox, "ymax").text = str(y2)

            crop = frame[y:y2, x:x2]
            crop_path = crop_dir / f"box_{valid_count:04}.jpg"
            if not cv2.imwrite(str(crop_path), crop):
                raise OSError(f"Could not write crop: {crop_path}")

            cv2.rectangle(annotated, (x, y), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated, f"Text {valid_count}",
                        (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1, cv2.LINE_AA)

            self.manifest_rows.append({
                "frame": image_filename,
                "timestamp_seconds": f"{timestamp:.3f}",
                "box_index": valid_count,
                "x": x, "y": y, "width": box_width, "height": box_height,
                "crop": str(crop_path.relative_to(self.output_dir)),
                "annotation_status": "unreviewed_pseudo_label",
            })

        xml_path = self.annotations_dir / f"{stem}.xml"
        ET.indent(root, space="  ")
        ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)

        visualization_path = self.visualization_dir / image_filename
        if not cv2.imwrite(str(visualization_path), annotated):
            raise OSError(f"Could not write visualization: {visualization_path}")

        if valid_count == 0:
            self.manifest_rows.append({
                "frame": image_filename,
                "timestamp_seconds": f"{timestamp:.3f}",
                "box_index": "", "x": "", "y": "", "width": "", "height": "",
                "crop": "", "annotation_status": "no_detections",
            })

    def close(self):
        manifest = self.output_dir / "manifest.csv"
        fields = ["frame", "timestamp_seconds", "box_index", "x", "y",
                  "width", "height", "crop", "annotation_status"]
        with manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.manifest_rows)

        readme = self.output_dir / "README.txt"
        readme.write_text(
            "TextBoxes lecture-video export\n"
            "These boxes are automatic model predictions (pseudo-labels), not verified ground truth.\n"
            "Review and correct every annotation before using this dataset for supervised training.\n"
            "TextBoxes detections are not guaranteed to correspond to exactly one handwritten line.\n",
            encoding="utf-8",
        )

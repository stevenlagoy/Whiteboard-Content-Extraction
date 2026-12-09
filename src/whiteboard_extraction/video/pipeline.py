"""Run the whiteboard extraction pipeline on a video."""

import argparse
import csv
from pathlib import Path
import sys
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from whiteboard_extraction.data.datasets import PROCESSED_DIR
from whiteboard_extraction.utils.visualization import create_directory_contact_sheet
from .sampling import sample_frames
from .keyframes import extract_keyframes
from .board_detection import detect_board_region, crop_to_board, detect_textboxes, load_textboxes
from .enhancement import enhance_board

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

STAGES = (
    "sampled_frames",
    "keyframe_inspection",
    "board_detection",
    "board_crops",
    "occlusion_masks",
    "masked_previews",
    "reconstructed",
    "enhanced",
    "output",
)


@dataclass(frozen=True)
class BoardKeyframe:
    timestamp: float
    image_path: Path
    box: tuple[int, int, int, int]


def timestamp_name(timestamp: float) -> str:
    """Format seconds as HH-MM-SS-mmm."""
    milliseconds = max(0, round(timestamp * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02}-{minutes:02}-{seconds:02}-{millis:03}"


def frame_name(index: int, timestamp: float) -> str:
    return f"keyframe_{index:04}_{timestamp_name(timestamp)}"


def save_image(path: Path, image: np.ndarray) -> None:
    """Save an image, raise error if OpenCV fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_stage_dirs(output_root: Path, video_name: str) -> dict[str, Path]:
    directories = {
        stage: output_root / (str(i) + "_" + stage) / video_name
        for i, stage in enumerate(STAGES)
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories

def run_pipeline(
    video_path: Path,
    output_root: Path = PROCESSED_DIR,
    interval: float = 2.0,
    threshold: float = 0.02,
    quota: int = 0,
    skip_occlusion: bool = False,
    skip_inpainting: bool = False,
    skip_enhancement: bool = False,
    detector: str = "cv2",
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    on_progress: Callable[[float], None] | None = None,
    contact_sheets: bool = True,
) -> list[BoardKeyframe]:
    """Run the complete pipeline while keeping only small board thumbnails in RAM.

    Returns the finished board images in time order. ``on_progress`` receives 0.0 to 1.0
    (sampling is the first half, keyframe processing the second) and may raise to cancel.
    """
    video_path = video_path.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format: {video_path.suffix}")
    if interval <= 0:
        raise ValueError("Sampling interval must be greater than zero.")
    if threshold < 0 or quota < 0:
        raise ValueError("Threshold and quota must be nonnegative.")
    if detector not in {"cv2", "textboxes"}:
        raise ValueError("Detector must be either 'cv2' or 'textboxes'.")
    if start_seconds < 0 or (end_seconds is not None and end_seconds <= start_seconds):
        raise ValueError("The trim range must start at zero or later and end after it starts.")

    def report(fraction: float) -> None:
        if on_progress is not None:
            on_progress(min(max(fraction, 0.0), 1.0))
            
    video_name = video_path.stem
    directories = make_stage_dirs(output_root, video_name)
    print(f"Video: {video_path}")
    print(f"Output: {output_root.resolve()}")
    print(f"Sampling every {interval:g} seconds...")

    # Persist each full frame immediately. Only a small grayscale board proxy
    # is retained for keyframe selection, so RAM use does not grow with video
    # resolution or duration.
    sampled_rows: list[dict] = []
    board_proxies: list[tuple[float, np.ndarray]] = []
    sample_paths: dict[float, Path] = {}
    board_detection_errors: list[dict] = []

    # Store every individual TextBoxes detection for visualization.
    text_boxes_by_timestamp = {}

    textboxes_net = None
    if detector == "textboxes":
        textboxes_net = load_textboxes()

    for sample_index, (timestamp, frame) in enumerate(sample_frames(video_path, interval)):
        if timestamp < start_seconds:
            continue
        if end_seconds is not None and timestamp > end_seconds:
            break
        if end_seconds is not None:
            report(0.5 * (timestamp - start_seconds) / (end_seconds - start_seconds))
        sample_name = f"sample_{sample_index:05}_{timestamp_name(timestamp)}.jpg"
        sample_path = directories["sampled_frames"] / sample_name
        save_image(sample_path, frame)
        sample_paths[timestamp] = sample_path
        sampled_rows.append({
            "index": sample_index,
            "timestamp_seconds": timestamp,
            "filename": sample_name,
        })

        # Detect/crop the board BEFORE comparing frames. This avoids selecting
        # keyframes because the instructor or classroom background moved.
        try:
            if detector == "cv2":
                board_box = detect_board_region(frame)
                board_crop = crop_to_board(frame, board_box)
                # A fixed proxy size lets crops with slightly different detected
                # dimensions be compared without retaining full-resolution images.
                proxy = cv2.resize(board_crop, (320, 180), interpolation=cv2.INTER_AREA)
                proxy = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
                board_proxies.append((timestamp, proxy))

            elif detector == "textboxes":
                boxes = detect_textboxes(frame, textboxes_net)

                if not boxes:
                    raise ValueError("No text regions detected.")
                text_boxes_by_timestamp[timestamp] = boxes

                x1 = min(box[0] for box in boxes)
                y1 = min(box[1] for box in boxes)
                x2 = max(box[0] + box[2] for box in boxes)
                y2 = max(box[1] + box[3] for box in boxes)

                board_box = (x1, y1, x2 - x1, y2 - y1)

                board_crop = crop_to_board(frame, board_box)

                proxy = cv2.resize(
                    board_crop,
                    (320, 180),
                    interpolation=cv2.INTER_AREA
                )
                proxy = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)

                board_proxies.append((timestamp, proxy))

        except (ValueError, cv2.error) as error:
            board_detection_errors.append({
                "filename": sample_name,
                "timestamp_seconds": timestamp,
                "detected": False,
                "error": str(error),
            })

    if not sampled_rows:
        raise RuntimeError("No frames were sampled. Check that OpenCV can decode this video.")

    write_csv(
        directories["sampled_frames"] / "manifest.csv",
        sampled_rows,
        ["index", "timestamp_seconds", "filename"],
    )
    print(f"Sampled {len(sampled_rows)} frames; detected board regions in {len(board_proxies)}.")

    if not board_proxies:
        raise RuntimeError("No board regions were detected in sampled frames; cannot select board keyframes.")

    # Feature 7 keyframe selection now runs on board-only thumbnails.
    keyframe_proxies = extract_keyframes(board_proxies, threshold=threshold, quota=quota)
    frames_to_process: list[tuple[str, float, Path]] = []
    keyframe_rows: list[dict] = []
    for keyframe_index, (timestamp, _proxy) in enumerate(keyframe_proxies):
        sample_path = sample_paths[timestamp]
        frame = cv2.imread(str(sample_path))
        if frame is None:
            print(f"Could not reload sampled frame: {sample_path}", file=sys.stderr)
            continue
        name = frame_name(keyframe_index, timestamp)
        save_image(directories["keyframe_inspection"] / f"{name}.jpg", frame)
        keyframe_rows.append({
            "index": keyframe_index,
            "timestamp_seconds": timestamp,
            "filename": f"{name}.jpg",
        })
        frames_to_process.append((name, timestamp, sample_path))
        del frame

    write_csv(
        directories["keyframe_inspection"] / "manifest.csv",
        keyframe_rows,
        ["index", "timestamp_seconds", "filename"],
    )
    print(f"Selected {len(frames_to_process)} board keyframes using pixel change + SSIM.")
    report(0.5)

    # Load YOLO lazily only when occlusion detection is enabled.
    occlusion_detector = None
    if not skip_occlusion:
        try:
            from .occlusion import detect_occluding_objects
            occlusion_detector = detect_occluding_objects
        except ImportError as error:
            raise RuntimeError(
                "Occlusion detection requires ultralytics. Install with `python -m pip install ultralytics`, "
                "or use --skip-occlusion."
            ) from error

    board_rows = list(board_detection_errors)
    processed_boards = []

    for index, (name, timestamp, sample_path) in enumerate(frames_to_process):
        print(f"[{index + 1}/{len(frames_to_process)}] Processing {name}...")
        report(0.5 + 0.5 * index / len(frames_to_process))
        frame = cv2.imread(str(sample_path))
        if frame is None:
            print(f"\tCould not reload sampled frame: {sample_path}", file=sys.stderr)
            continue
        try:
            if detector == "cv2":
                box = detect_board_region(frame)
            else:
                boxes = detect_textboxes(frame, textboxes_net)
                text_boxes_by_timestamp[timestamp] = boxes
                if not boxes:
                    raise ValueError("No text regions detected.")
                x1 = min(box[0] for box in boxes)
                y1 = min(box[1] for box in boxes)
                x2 = max(box[0] + box[2] for box in boxes)
                y2 = max(box[1] + box[3] for box in boxes)
                box = (x1, y1, x2 - x1, y2 - y1)
            board = crop_to_board(frame, box)
        except (ValueError, cv2.error) as error:
            print(f"\tBoard detection failed: {error}", file=sys.stderr)
            board_rows.append({
                "filename": name,
                "timestamp_seconds": timestamp,
                "detected": False,
                "x": "", "y": "", "width": "", "height": "",
                "error": str(error),
            })
            continue

        # Save an annotated full-frame visualization
        x, y, w, h = box
        annotated = frame.copy()

        if detector == "textboxes":
                # Draw individual TextBoxes detections in RED.
            individual_boxes = text_boxes_by_timestamp.get(timestamp, [])

            for detection_index, (dx, dy, dw, dh) in enumerate(individual_boxes):

                cv2.rectangle(
                    annotated,
                    (dx, dy),
                    (dx + dw, dy + dh),
                    (0, 0, 255),
                    2,
                )

                # Optional: label each detection.
                cv2.putText(
                    annotated,
                    f"Text {detection_index + 1}",
                    (dx, max(dy - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Draw the combined bounding region in GREEN.
            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3,
            )
        else:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        save_image(directories["board_detection"] / f"{name}.jpg", annotated)
        save_image(directories["board_crops"] / f"{name}.jpg", board)
        board_rows.append({
            "filename": name,
            "timestamp_seconds": timestamp,
            "detected": True,
            "x": x, "y": y, "width": w, "height": h,
            "error": "",
        })

        if occlusion_detector is None:
            visible_mask = np.full(board.shape[:2], 255, dtype=np.uint8)
        else:
            try:
                visible_mask = occlusion_detector(board)
                if visible_mask.shape != board.shape[:2]:
                    raise ValueError("Occlusion mask dimensions do not match the board crop.")
            except Exception as error:
                print(f"\tOcclusion detection failed; treating board as visible: {error}", file=sys.stderr)
                visible_mask = np.full(board.shape[:2], 255, dtype=np.uint8)

        save_image(directories["occlusion_masks"] / f"{name}.png", visible_mask)
        preview = cv2.bitwise_and(board, board, mask=visible_mask)
        save_image(directories["masked_previews"] / f"{name}.jpg", preview)

        # Inpainting remains a local fallback. It cannot infer hidden equations;
        # temporal reconstruction is a separate follow-up improvement.
        if skip_inpainting:
            reconstructed = board.copy()
        else:
            occluded_mask = cv2.bitwise_not(visible_mask)
            reconstructed = cv2.inpaint(board, occluded_mask, 3, cv2.INPAINT_TELEA)
        
        save_image(directories["reconstructed"] / f"{name}.jpg", reconstructed)

        # Improve local contrast
        if skip_enhancement:
            enhanced = reconstructed.copy()
        else:
            enhanced = enhance_board(reconstructed)

        save_image(directories["enhanced"] / f"{name}.jpg", enhanced)
        save_image(directories["output"] / f"{name}.jpg", enhanced)

        processed_boards.append({
            "filename": name,
            "timestamp_seconds": timestamp,
            "board_box": box,
        })
        del frame, board, annotated, preview, reconstructed, enhanced

    write_csv(
        directories["board_detection"] / "manifest.csv",
        board_rows,
        [
            "filename", "timestamp_seconds", "detected",
            "x", "y", "width", "height", "error",
        ],
    )
    write_csv(
        directories["output"] / "manifest.csv",
        [
            {
                "filename": row["filename"] + ".jpg",
                "timestamp_seconds": row["timestamp_seconds"],
                "x": row["board_box"][0],
                "y": row["board_box"][1],
                "width": row["board_box"][2],
                "height": row["board_box"][3],
            }
            for row in processed_boards
        ],
        [
            "filename", "timestamp_seconds",
            "x", "y", "width", "height",
        ],
    )

    if contact_sheets:
        print("Creating contact sheets...")
        for directory in directories.values():
            if directory.is_dir():
                create_directory_contact_sheet(directory)

    print(
        f"Finished: {len(processed_boards)}/{len(keyframe_rows)} "
        f"keyframes successfully processed."
    )
    print(f"Final images: {directories['output']}")
    report(1.0)
    return [
        BoardKeyframe(
            timestamp=board["timestamp_seconds"],
            image_path=directories["output"] / f"{board['filename']}.jpg",
            box=board["board_box"],
        )
        for board in processed_boards
    ]

def main() -> None:
    parser = argparse.ArgumentParser(
    description="Extract clean whiteboard/blackboard frames from a video."
    )
    parser.add_argument(
        "video",
        type=Path,
        help="Path to the input video.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between sampled frames (default: 2).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.02,
        help="Pixel-change threshold for keyframe selection (default: 0.02).",
    )
    parser.add_argument(
        "--quota",
        type=int,
        default=0,
        help="Target minimum number of keyframes; 0 disables the target.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Root output directory (default: data/processed).",
    )
    parser.add_argument(
        "--skip-occlusion",
        action="store_true",
        help="Skip YOLO segmentation and mark all pixels visible.",
    )
    parser.add_argument(
        "--skip-inpainting",
        action="store_true",
        help="Skip OpenCV inpainting.",
    )
    parser.add_argument(
        "--skip-enhancement",
        action="store_true",
        help="Skip CLAHE contrast enhancement.",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="cv2",
        choices=("cv2", "textboxes"),
        help="Board/text-region detector (default: cv2).",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            video_path=args.video,
            output_root=args.output_dir,
            interval=args.interval,
            threshold=args.threshold,
            quota=args.quota,
            skip_occlusion=args.skip_occlusion,
            skip_inpainting=args.skip_inpainting,
            skip_enhancement=args.skip_enhancement,
            detector=args.detector
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

if __name__ == "__main__":
    main()
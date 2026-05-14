import argparse
import csv
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--output", default="outputs/tracked_output.mp4")
    parser.add_argument("--metrics", default="outputs/metrics.json")
    parser.add_argument("--screenshots", default="outputs/screenshots")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--screenshot-count", type=int, default=5)
    return parser.parse_args()


def make_dirs(*paths):
    for path in paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)


def box_color(track_id):
    track_id = max(track_id, 0)
    return (
        80 + (track_id * 37) % 175,
        80 + (track_id * 17) % 175,
        80 + (track_id * 29) % 175,
    )


def screenshot_indices(total_frames, count, limit):
    if limit:
        total_frames = min(total_frames, limit) if total_frames else limit
    if total_frames <= 0 or count <= 0:
        return set()
    count = min(count, total_frames)
    if count == 1:
        return {0}
    return {round(i * (total_frames - 1) / (count - 1)) for i in range(count)}


def draw_people(frame, result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0, 0

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)

    tracked = 0
    for box, conf, track_id in zip(xyxy, confs, ids):
        x1, y1, x2, y2 = [int(v) for v in box]
        track_id = int(track_id)
        if track_id >= 0:
            tracked += 1

        color = box_color(track_id)
        text = f"Person ID {track_id if track_id >= 0 else 'N/A'} | {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(0, y1 - text_h - 8)
        cv2.rectangle(frame, (x1, label_y), (x1 + text_w + 8, label_y + text_h + 8), color, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 4, label_y + text_h + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return len(xyxy), tracked


def main():
    args = get_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    metrics_path = Path(args.metrics)
    csv_path = Path(args.csv) if args.csv else metrics_path.with_suffix(".csv")
    screenshots_path = Path(args.screenshots)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    make_dirs(output_path, metrics_path, csv_path)
    screenshots_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    save_frames = screenshot_indices(total_frames, args.screenshot_count, args.max_frames)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {output_path}")

    model = YOLO(args.model)
    rows = []
    detections_per_frame = []
    track_ids = set()
    inference_seconds = 0
    saved_screenshots = set()
    last_frame = None
    started = time.perf_counter()

    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_number >= args.max_frames):
            break

        infer_started = time.perf_counter()
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]
        inference_seconds += time.perf_counter() - infer_started

        detections, tracked = draw_people(frame, result)
        if result.boxes is not None and result.boxes.id is not None:
            track_ids.update(int(track_id) for track_id in result.boxes.id.cpu().numpy())

        writer.write(frame)
        if frame_number in save_frames:
            cv2.imwrite(str(screenshots_path / f"frame_{frame_number:05d}.jpg"), frame)
            saved_screenshots.add(frame_number)
        last_frame = frame.copy()

        detections_per_frame.append(detections)
        rows.append({"frame": frame_number, "detections": detections, "tracked_people": tracked})
        frame_number += 1

    cap.release()
    writer.release()

    if len(saved_screenshots) < args.screenshot_count and last_frame is not None:
        cv2.imwrite(str(screenshots_path / f"frame_{frame_number - 1:05d}.jpg"), last_frame)

    total_seconds = time.perf_counter() - started
    processed = len(rows)
    avg_detections = sum(detections_per_frame) / processed if processed else 0

    summary = {
        "input": str(input_path),
        "model": args.model,
        "tracker": "ByteTrack",
        "device": args.device,
        "confidence_threshold": args.conf,
        "output_video": str(output_path),
        "processed_frames": processed,
        "source_fps": fps,
        "resolution": {"width": width, "height": height},
        "total_processing_seconds": round(total_seconds, 4),
        "average_fps": round(processed / total_seconds, 4) if total_seconds else 0,
        "total_inference_seconds": round(inference_seconds, 4),
        "average_inference_ms_per_frame": round(inference_seconds * 1000 / processed, 4)
        if processed
        else 0,
        "average_detections_per_frame": round(avg_detections, 4),
        "max_detections_in_frame": max(detections_per_frame) if detections_per_frame else 0,
        "unique_track_ids": len(track_ids),
        "screenshots_dir": str(screenshots_path),
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=["frame", "detections", "tracked_people"])
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

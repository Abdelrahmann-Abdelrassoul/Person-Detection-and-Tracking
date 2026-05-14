# Person Detection and Tracking

Small assignment project for detecting and tracking people in a video using transfer learning.

## Method

- Detector: pretrained YOLO COCO model, filtered to the `person` class.
- Tracker: ByteTrack through the Ultralytics tracking API.
- Runtime: CPU by default.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Input Video

The input video used for the assignment is:

- **File:** `data/input/Pedestrians-Crossing-the-Road Stock-Video.mp4`
- **Description:** pedestrians crossing a road, used as the test video for detection and tracking.

The video is already placed in `data/input`.

## Run

```powershell
python src/process_video.py --input "data/input/Pedestrians-Crossing-the-Road Stock-Video.mp4" --model yolov8n.pt --output outputs/tracked_output.mp4 --metrics outputs/metrics_yolov8n.json --screenshots outputs/screenshots
```

For the comparison model:

```powershell
python src/process_video.py --input "data/input/Pedestrians-Crossing-the-Road Stock-Video.mp4" --model yolov8s.pt --output outputs/tracked_output_yolov8s.mp4 --metrics outputs/metrics_yolov8s.json --screenshots outputs/screenshots_yolov8s
```

Use `--max-frames` for a quick test run.

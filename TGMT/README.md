# Vehicle Counting (YOLOv8 + DeepSORT)

This project runs object detection and tracking to count vehicles crossing a horizontal line in a video.

## 🛠️ Setup

1. Open a terminal in `d:\TGMT`.

2. Create and activate the virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

## ▶️ Run

```powershell
python vehicle_count.py path\to\video.mp4 --line-y 340
```

### Optional arguments

- `--line-y`: Y coordinate of the counting line (default: 340)
- `--conf`: Confidence threshold (default: 0.4)
- `--max-age`: Tracker max age (default: 50)

## Notes

- The script uses `yolov8n.pt` and will download it automatically the first time it runs.
- If you want to change the line position, adjust `--line-y` or edit `line_y` inside `vehicle_count.py`.

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

def main(video_path):
    cap = cv2.VideoCapture(video_path)

    counted_ids = set()
    prev_positions = {}

    count_left = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0}
    count_right = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0}

    VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    LANE_DIVIDER_X = 640  

    # 🎨 màu theo loại xe
    COLORS = {
        'car': (0, 255, 0),
        'motorcycle': (255, 0, 0),
        'bus': (0, 0, 255),
        'truck': (0, 255, 255)
    }

    # 🔥 ROI polygon (chỉnh theo video của bạn)
    lane_polygon = np.array([
        [300, 720],
        [500, 400],
        [800, 400],
        [1000, 720]
    ])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))
        LINE_Y = frame.shape[0] // 2

        results = model.track(frame, persist=True, verbose=False)

        # 🎯 vẽ line đếm + chia làn
        cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (0, 255, 0), 2)
        cv2.line(frame, (LANE_DIVIDER_X, 0), (LANE_DIVIDER_X, frame.shape[0]), (0, 255, 255), 2)

        # 🎯 vẽ ROI
        cv2.polylines(frame, [lane_polygon], True, (255, 0, 255), 2)

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            clss = results[0].boxes.cls.int().cpu().numpy()

            for box, track_id, cls in zip(boxes, track_ids, clss):

                if cls not in VEHICLE_CLASSES:
                    continue

                class_name = VEHICLE_CLASSES[cls]
                x1, y1, x2, y2 = map(int, box)

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # 🔥 ROI filter (QUAN TRỌNG)
                if cv2.pointPolygonTest(lane_polygon, (cx, cy), False) < 0:
                    continue

                color = COLORS[class_name]

                # 🎨 vẽ object
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (cx, cy), 5, color, -1)
                cv2.putText(frame, f"ID:[{track_id}] {class_name}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2)

                # 🚦 kiểm tra cắt line
                if track_id in prev_positions:
                    prev_cy = prev_positions[track_id]

                    if (prev_cy < LINE_Y and cy >= LINE_Y) or (prev_cy > LINE_Y and cy <= LINE_Y):
                        if track_id not in counted_ids:
                            counted_ids.add(track_id)

                            if cx < LANE_DIVIDER_X:
                                count_left[class_name] += 1
                            else:
                                count_right[class_name] += 1

                prev_positions[track_id] = cy

        # 📊 bảng hiển thị
        cv2.rectangle(frame, (20, 20), (450, 220), (0, 0, 0), -1)

        cv2.putText(frame, "Left Lane:", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        y_left = 90
        for i, (k, v) in enumerate(count_left.items()):
            cv2.putText(frame, f"{k}: {v}",
                        (50, y_left + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

        cv2.putText(frame, "Right Lane:", (250, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        y_right = 90
        for i, (k, v) in enumerate(count_right.items()):
            cv2.putText(frame, f"{k}: {v}",
                        (270, y_right + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

        cv2.imshow('Car Counter ROI', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main('test_video.mp4')
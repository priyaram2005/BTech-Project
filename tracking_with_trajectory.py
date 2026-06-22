from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import torch
import time
import math
import csv
from datetime import datetime

MODEL_PATH = r"C:\Users\Priya\Desktop\SpaceDebris\runs\detect\SpaceDebris_YOLOv8m\weights\best.pt"
VIDEO_PATH = r"C:\Users\Priya\Desktop\SpaceDebris\input4.mp4"
OUTPUT_PATH = r"C:\Users\Priya\Desktop\SpaceDebris\tracked_trajectory.mp4"
CSV_PATH = r"C:\Users\Priya\Desktop\SpaceDebris\collision_warnings.csv"

# LOAD MODEL
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

model = YOLO(MODEL_PATH)

# INITIALIZE DEEPSORT
tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_cosine_distance=0.3,
    nms_max_overlap=1.0,
    embedder="mobilenet",
    half=True,
    bgr=True,
    embedder_gpu=True
)

# VIDEO SETUP
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (width, height)
)

# CSV SETUP
csv_file = open(CSV_PATH, mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
    "timestamp",
    "track_id",
    "risk_level",
    "relative_distance",
    "time_to_collision",
    "avoidance_action"
])

# STORAGE
prev_areas = {}
prev_times = {}

print("🚀 Tracking + Distance + TTC + Collision Avoidance Started... Press 'Q' to exit")

# MAIN LOOP
while True:
    ret, frame = cap.read()
    if not ret:
        print("Video processing completed.")
        break

    current_time = time.time()
    system_time = datetime.now().strftime("%H:%M:%S")

    # YOLO DETECTION
    results = model(frame, conf=0.45, device=device, verbose=False)
    detections = results[0].boxes.data

    if isinstance(detections, torch.Tensor):
        detections = detections.cpu().numpy()

    dets_for_tracker = []
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        dets_for_tracker.append(([x1, y1, x2, y2], conf, int(cls)))

    # TRACKING
    tracks = tracker.update_tracks(dets_for_tracker, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())

        area = max((x2 - x1) * (y2 - y1), 1)

        # RELATIVE DISTANCE (PROXY)
        K = 1000
        relative_distance = round(K / math.sqrt(area), 2)

        # TTC & RISK
        risk = "LOW"
        ttc_value = 0.0
        ttc_text = "TTC: 0s"

        if track_id in prev_areas:
            dt = current_time - prev_times[track_id]
            area_change = area - prev_areas[track_id]

            if dt > 0 and area_change > 0:
                approach_speed = area_change / dt
                ttc_value = area / approach_speed

                if ttc_value < 2:
                    risk = "HIGH"
                elif ttc_value < 5:
                    risk = "MEDIUM"

                ttc_text = f"TTC: {ttc_value:.2f}s"

        prev_areas[track_id] = area
        prev_times[track_id] = current_time

        # COLLISION AVOIDANCE LOGIC
        if risk == "HIGH":
            avoidance = "Evade Immediately"
        elif risk == "MEDIUM":
            avoidance = "Prepare Avoidance"
        else:
            avoidance = "No Risk"

        # CSV WRITE — ONLY MEDIUM & HIGH
        if risk != "LOW":
            csv_writer.writerow([
                system_time,
                track_id,
                risk,
                relative_distance,
                round(ttc_value, 2),
                avoidance
            ])

        # COLOR
        if risk == "HIGH":
            color = (0, 0, 255)
        elif risk == "MEDIUM":
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)

        # DRAW
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            f"ID:{track_id} Risk:{risk}",
            (x1, y1 - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Dist:{relative_distance}",
            (x1, y1 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        cv2.putText(
            frame,
            ttc_text,
            (x1, y1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Avoidance: {avoidance}",
            (x1, y2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # GLOBAL TIME
    cv2.putText(
        frame,
        f"Time: {system_time}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("🚀 Space Debris Collision Risk Analysis", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# CLEANUP
cap.release()
out.release()
csv_file.close()
cv2.destroyAllWindows()

print(f"\n✅ Video saved at: {OUTPUT_PATH}")
print(f"📄 CSV log saved at: {CSV_PATH}")

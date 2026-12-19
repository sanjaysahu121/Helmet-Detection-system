import os
import cv2
import time
import winsound
from datetime import datetime
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("model/best.pt")

# Sound alert configuration
ALERT_SOUND_PATH = "alert.wav"
ALERT_COOLDOWN_SEC = 5.0
last_alert_time = 0.0


def trigger_alert() -> None:
    """Trigger non-blocking Windows WAV alert with a cooldown to avoid audio spam."""
    global last_alert_time
    now = time.time()
    if (now - last_alert_time) >= ALERT_COOLDOWN_SEC:
        last_alert_time = now
        if os.path.exists(ALERT_SOUND_PATH):
            try:
                winsound.PlaySound(ALERT_SOUND_PATH, winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception as e:
                print(f"[Alert Warning] Could not play sound: {e}")
        else:
            print(f"[Alert Warning] Sound file not found: {ALERT_SOUND_PATH}")


# Initialize camera (0 = default webcam, 1/2 = external USB camera)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Could not open camera. Check index (0/1/2).")
    exit()

# Retrieve camera FPS and apply safe fallback if 0 or NaN
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps != fps:
    fps = 10.0

print("Camera FPS:", fps)

# Create output directory for recorded video streams
output_dir = "video_feed"
os.makedirs(output_dir, exist_ok=True)

# Configure video recording settings
save_output = True
if save_output:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"webcam_output_{timestamp}.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        frame_width, frame_height = 640, 480
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Set recording duration (15 seconds)
duration_sec = 15
start_time = time.time()
print("Recording started")
time.sleep(0.5)

while True:
    # Stop recording after 15 seconds
    if (time.time() - start_time) > duration_sec:
        print("15 seconds complete")
        break

    # Capture frame from camera
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera")
        break

    # Run YOLO prediction on the current frame
    results = model.predict(frame, conf=0.5)

    # Render bounding boxes and labels on the frame
    annotated_frame = results[0].plot()

    # Check if 'no helmet' is detected above confidence threshold
    for box in results[0].boxes:
        cls = int(box.cls[0])         # Class index
        conf = float(box.conf[0])      # Confidence score
        label = model.names[cls]       # Class label

        if label.lower() in ("no helmet", "no_helmet", "no-helmet") and conf > 0.7:
            trigger_alert()
            break

    # Show live video window
    cv2.imshow("YOLO Helmet detection", annotated_frame)

    # Write annotated frame to output video file
    if save_output:
        out.write(annotated_frame)

    # Exit early if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Exiting on window key press")
        break

# Clean up camera, video writer, and OpenCV windows
cap.release()
if save_output:
    out.release()
cv2.destroyAllWindows()
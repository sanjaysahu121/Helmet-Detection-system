import os
import cv2
import time
from datetime import datetime
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("model/best.pt")

# Initialize camera (0 = default webcam, 1/2 = external USB camera)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Change index (0, 1, 2) until your camera works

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
    fourcc = cv2.VideoWriter_fourcc(*"XVID")  # Widely supported AVI codec
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:  # Fallback resolution if camera reports 0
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
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame from camera")
        break

    # Run YOLO object detection on the current frame
    results = model.predict(frame)

    # Render bounding boxes and labels on the frame
    annotated_frame = results[0].plot()

    # Display live detection window
    cv2.imshow("YOLO Helmet detection", annotated_frame)

    # Write annotated frame to output video file
    if save_output:
        out.write(annotated_frame)

    # Exit early if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting on window key press")
        break

# Clean up camera, video writer, and OpenCV windows
cap.release()
if save_output:
    out.release()
cv2.destroyAllWindows()
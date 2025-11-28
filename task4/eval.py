import cv2
import time
from ultralytics import YOLO

# ---------------- Configuration ----------------
VIDEO_PATH = "input_video.mp4"   # Path to your video
OUTPUT_PATH = "output_video.mp4" # Path to save the result
MODEL_NAME = "yolo11n.pt"        # Options: yolo11n, yolov8n, yolo11x (n=nano, x=extra large)
CONF_THRESHOLD = 0.5             # Confidence threshold to filter weak detections

# ---------------- Load Model ----------------
# The first run will automatically download the model weights
print(f"Loading model: {MODEL_NAME}...")
model = YOLO(MODEL_NAME)

# ---------------- Setup Video ----------------
cap = cv2.VideoCapture(VIDEO_PATH)
assert cap.isOpened(), "Error reading video file"

# Get video properties for the writer
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, 
                                       cv2.CAP_PROP_FRAME_HEIGHT, 
                                       cv2.CAP_PROP_FPS))

# Initialize Video Writer
out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# ---------------- Inference Loop ----------------
print("Starting inference... Press 'q' to stop early.")
frame_count = 0
start_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    
    frame_count += 1
    
    # Run YOLO inference
    # stream=True uses a generator, which is more memory efficient for videos
    results = model(frame, conf=CONF_THRESHOLD, verbose=False, stream=True)

    # Process results (since stream=True, we iterate over the generator)
    for result in results:
        # Visualize the results on the frame
        annotated_frame = result.plot()
        
        # Display FPS on frame (Real-time performance check)
        curr_time = time.time()
        fps_curr = frame_count / (curr_time - start_time)
        cv2.putText(annotated_frame, f"FPS: {fps_curr:.2f}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Write to output file
        out.write(annotated_frame)

        # Optional: Show live window (comment out if running on headless server)
        cv2.imshow("YOLO Inference", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------- Cleanup ----------------
cap.release()
out.release()
cv2.destroyAllWindows()

total_time = time.time() - start_time
print(f"\nProcessed {frame_count} frames in {total_time:.2f}s")
print(f"Average FPS: {frame_count/total_time:.2f}")
print(f"Saved result to: {OUTPUT_PATH}")

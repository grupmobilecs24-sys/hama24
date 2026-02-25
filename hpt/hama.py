import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import cvzone
import time
from collections import defaultdict
from threading import Thread

# Thread for video capture to improve performance by separating video acquisition from processing
class VideoStream:
    def __init__(self, src=4):
        # Initialize the video capture from the specified source
        # Using a larger buffer size can sometimes help with frame drops
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False

    def start(self):
        # Start the video stream in a separate thread
        Thread(target=self.update, args=()).start()
        return self

    def update(self):
        # Continuously capture frames from the video source until stopped
        while not self.stopped:
            if self.cap.isOpened():
                self.ret, self.frame = self.cap.read()

    def read(self):
        # Return the latest frame captured
        return self.ret, self.frame

    def stop(self):
        # Stop the video stream and release the capture device
        self.stopped = True
        self.cap.release()

# Initialize YOLO model with the detection task
model = YOLO('best_full_integer_quant.tflite', task='detect')

# ===================================================================
# KEY CHANGE: Using camera index 0 as detected by rpicam-still
# ===================================================================
vs = VideoStream(src=0).start()
# ===================================================================

# Add a short delay to allow the camera to initialize
time.sleep(3)

# Load the class list from a text file, stripping any extra whitespace
try:
    with open("hama.txt", "r") as my_file:
        class_list = [line.strip() for line in my_file.read().split("\n") if line.strip()]
    print(f"📖 Classes loaded: {class_list}")
except FileNotFoundError:
    print("❌ Error: 'hama.txt' not found. Please create this file with your class names.")
    exit()


# Initialize variables for tracking frame count and time
frame_count = 0
start_time = time.time()

# Variables to track total inference time and the number of frames processed for inference
total_inference_time = 0
inference_frame_count = 0

while True:
    # Read the current frame from the video stream
    ret, frame = vs.read()
    if not ret or frame is None:
        print("Error: unable to capture frame. Check camera index or connection.")
        time.sleep(0.5) # Wait a moment before trying again
        continue

    frame_count += 1
    if frame_count % 6 != 0:
        continue  # Skip every 5 frames to improve performance (infer on every 6th frame)

    # Resize the frame to 240p (320x240) for faster processing
    resized_frame = cv2.resize(frame, (320, 240))

    # Start timer for the inference process
    inference_start = time.time()

    # Run YOLO prediction on the resized frame (240p)
    results = model.predict(resized_frame, imgsz=240, verbose=False)

    # End timer for the inference
    inference_end = time.time()
    total_inference_time += (inference_end - inference_start)
    inference_frame_count += 1

    # Dictionary to count detected objects by class
    label_count = defaultdict(int)

    # Check if there are any detection results
    if len(results) > 0:
        # Move tensor to CPU before converting to numpy for compatibility
        a = results[0].boxes.data.cpu().numpy()
        if a is not None and len(a) > 0:
            px = pd.DataFrame(a).astype("float")

            # Loop through the detection results and draw rectangles around detected objects
            for index, row in px.iterrows():
                x1_scaled, y1_scaled, x2_scaled, y2_scaled, conf, d_float = row
                
                if conf > 0.5: # Confidence threshold
                    # Convert the bounding box coordinates back to the original frame size
                    x1 = int(x1_scaled * (frame.shape[1] / 320))
                    y1 = int(y1_scaled * (frame.shape[0] / 240))
                    x2 = int(x2_scaled * (frame.shape[1] / 320))
                    y2 = int(y2_scaled * (frame.shape[0] / 240))
                    d = int(d_float)
                    
                    # Safety check: ensure the detected class index is valid
                    if d < len(class_list):
                        c = class_list[d]
                        # Draw rectangles around detected objects and display the class label
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cvzone.putTextRect(frame, f'{c} {conf:.2f}', (x1, y1 - 10), 1, 1)

                        # Increment the count for the detected class
                        label_count[c] += 1

    # Calculate and display FPS (frames per second) for the visual stream
    end_time = time.time()
    if end_time > start_time:
        elapsed_time = end_time - start_time
        fps = frame_count / elapsed_time
        cvzone.putTextRect(frame, f'FPS (visual): {round(fps, 2)}', (10, 30), 1, 1)

    # Calculate and display FPS for the inference process
    if inference_frame_count > 0:
        inference_fps = inference_frame_count / total_inference_time
        cvzone.putTextRect(frame, f'FPS (inference): {round(inference_fps, 2)}', (10, 60), 1, 1)

    # Display the count of detected objects per class on the frame
    y_offset = 100  # Initial position for the text
    for label, count in label_count.items():
        cvzone.putTextRect(frame, f'{count} {label}', (10, y_offset), 1, 1)
        y_offset += 30  # Move the text down for each new label

    # Show the frame with detections, FPS, and object counts
    cv2.imshow("FRAME", frame)

    # Exit the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Stop the video stream and close the display window
vs.stop()
cv2.destroyAllWindows()
print("🛑 Stream stopped and windows closed.")

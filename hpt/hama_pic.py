# main_tpu.py
import cv2
from ultralytics import YOLO
import time
from picamera2 import Picamera2 # Import the modern camera library

# --- Configuration ---
# Path to your custom trained and compiled Edge TPU model
MODEL_PATH = 'best_yolov12n_full_integer_quant_edgetpu.tflite'

# Path to the data.yaml file that contains your class names.
# This is crucial for the .plot() function to show correct labels.
DATA_PATH = 'data.yaml'

# --- Initialization ---
try:
    # Load the YOLO model. Ultralytics automatically detects the .tflite format
    # and will use the Edge TPU delegate if available.
    model = YOLO(MODEL_PATH)
    print("YOLO Edge TPU model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- Picamera2 Initialization ---
try:
    picam2 = Picamera2()
    # Configure the camera to a standard resolution for display
    # Note: After rotation, the display will be 480x640 (width x height)
    config = picam2.create_preview_configuration(main={"size": (640, 480)})
    picam2.configure(config)
    picam2.start()
    print("Camera feed opened successfully using picamera2.")
    time.sleep(1.0)
except Exception as e:
    print(f"Error initializing picamera2: {e}")
    exit()

# --- Trigger Autofocus ---
try:
    print("Attempting to trigger single autofocus with set_controls...")
    picam2.set_controls({"AfMode": 2, "AfTrigger": 1})
    print("Autofocus command sent successfully.")
    time.sleep(2.0)
except Exception as e:
    print(f"Could not perform autofocus: {e} (This is normal for fixed-focus cameras)")

print("Starting real-time inference on Edge TPU...")

# Variables for FPS calculation
prev_frame_time = 0
new_frame_time = 0

try:
    # --- Main Loop ---
    while True:
        # --- Capture a frame using picamera2 ---
        frame = picam2.capture_array()
        
        # *** ADDED: Rotate the frame 90 degrees clockwise ***
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # YOLO and OpenCV expect BGR format, so convert the color space
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # --- Perform Inference ---
        # Using model.predict() is the standard way for inference.
        # We pass the data path to ensure labels are mapped correctly.
        # *** KEY CHANGE HERE: `imgsz=128` tells the model to resize the input frame ***
        results = model.predict(source=frame_bgr, stream=True, imgsz=128, data=DATA_PATH)

        # --- Process and Display Results ---
        for r in results:
            # The 'plot()' method draws the bounding boxes and labels on the frame.
            # It automatically scales the boxes back to the original frame size.
            annotated_frame = r.plot()

            # --- FPS Calculation ---
            new_frame_time = time.time()
            fps = 1 / (new_frame_time - prev_frame_time + 1e-6)
            prev_frame_time = new_frame_time
            
            # Format the FPS string to display on the frame
            fps_text = f"FPS: {int(fps)}"
            
            # --- Display FPS on the frame ---
            cv2.putText(
                annotated_frame, 
                fps_text, 
                (10, 30), # Position
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, # Font scale
                (0, 255, 0), # Color (Green)
                2, # Thickness
                cv2.LINE_AA
            )

            # Display the annotated frame
            cv2.imshow("YOLO Edge TPU Inference", annotated_frame)

        # --- Exit Condition ---
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("'q' pressed, exiting...")
            break

finally:
    # --- Cleanup ---
    print("Releasing resources...")
    picam2.stop()
    cv2.destroyAllWindows()
    print("Cleanup complete. Exited.")

import cv2
from ultralytics import YOLO
import math

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # or use your trained .pt file

# Constants for estimation (these can be adjusted after calibration)
KNOWN_HEIGHT_CM = 170          # assumed average person height in cm
FOCAL_LENGTH = 700             # approximate focal length (can be calibrated)
REAL_HEIGHT = 170              # real-world object height in cm

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference
    results = model(frame, stream=True)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label.lower() in ['person', 'pedestrian', 'people', 'persons']:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_height = y2 - y1
    
                # Estimate distance (simple pinhole formula)
                distance_cm = (REAL_HEIGHT * FOCAL_LENGTH) / (box_height + 1e-5)

                # Estimate person's height in cm based on image ratio
                height_cm = (box_height * distance_cm) / FOCAL_LENGTH

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = f"{label} | Dist: {int(distance_cm)}cm | Height: {int(height_cm)}cm"
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Human Detection", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

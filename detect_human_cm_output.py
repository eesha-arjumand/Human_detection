
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# Constants 
KNOWN_HEIGHT_CM = 164  # Average human height in cm
FOCAL_LENGTH = 541.18  # Use the result from your calibration step

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # Class 0 usually represents 'person'
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                height_px = y2 - y1

                # Calculate estimated distance
                distance_cm = (KNOWN_HEIGHT_CM * FOCAL_LENGTH) / height_px if height_px != 0 else 0

                # Convert height in pixels to cm (rough approximation)
                height_cm = KNOWN_HEIGHT_CM

                # Draw bounding box and info
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Distance: {distance_cm:.2f} cm", (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Height: {height_cm:.2f} cm", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow("Person Detection - Height and Distance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

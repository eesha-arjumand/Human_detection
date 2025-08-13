import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("yolov8n.pt")
model.conf = 0.5 

#average height
KNOWN_HEIGHT_CM = 164

# Focal length from calibration
FOCAL_LENGTH = 452  

# Start video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # Class 0 = person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                height_px = y2 - y1

                # Estimate distance using triangle similarity
                if height_px != 0:
                    distance_cm = (KNOWN_HEIGHT_CM * FOCAL_LENGTH) / height_px
                else:
                    distance_cm = 0

                # Draw bounding box and text
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Distance: {int(distance_cm)}cm", (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"Height: {height_px}px", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Human Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

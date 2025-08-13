import cv2

# Constants - Change as per your setup
KNOWN_DISTANCE_CM = 200  # Person standing 200 cm away from the camera
KNOWN_HEIGHT_CM = 170    # Person's actual height in cm

# Open webcam
cap = cv2.VideoCapture(0)
print("[INFO] Starting webcam. Press 's' to capture image.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to capture frame.")
        break

    cv2.imshow("Calibration View", frame)
    key = cv2.waitKey(1) & 0xFF

    # Press 's' to save image
    if key == ord('s'):
        cv2.imwrite("calibration.jpg", frame)
        print("[INFO] Image saved as calibration.jpg")
        break

cap.release()
cv2.destroyAllWindows()

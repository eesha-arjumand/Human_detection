import cv2

ref_points = []

def click_event(event, x, y, flags, param):
    global ref_points, image
    if event == cv2.EVENT_LBUTTONDOWN:
        ref_points.append((x, y))
        cv2.circle(image, (x, y), 5, (0, 255, 0), -1)
        cv2.imshow("Calibration Image", image)

        # If 2 points selected, calculate height in pixels
        if len(ref_points) == 2:
            height_px = abs(ref_points[1][1] - ref_points[0][1])
            print(f"[RESULT] Height in pixels: {height_px}")
            # Compute focal length
            FOCAL_LENGTH = (height_px * KNOWN_DISTANCE_CM) / KNOWN_HEIGHT_CM
            print(f"[RESULT] Calculated FOCAL LENGTH: {FOCAL_LENGTH:.2f}")

# Use same constants from calibration
KNOWN_DISTANCE_CM = 200
KNOWN_HEIGHT_CM = 170

# Load image
image = cv2.imread("calibration.jpg")
cv2.imshow("Calibration Image", image)
cv2.setMouseCallback("Calibration Image", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

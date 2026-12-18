
import cv2
import numpy as np

cap = cv2.VideoCapture(0)

colors = {
    "RED DETECTED": [
        ([0, 120, 70], [10, 255, 255]),
        ([170, 120, 70], [179, 255, 255])
    ],

    "GREEN DETECTED": [
        ([35, 80, 70], [85, 255, 255])
    ],

    "BLUE DETECTED": [
        ([100, 100, 70], [130, 255, 255])
    ]
}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    for color_name, ranges in colors.items():

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:

            mask = cv2.bitwise_or(
                mask,
                cv2.inRange(hsv, np.array(lower), np.array(upper))
            )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            if cv2.contourArea(contour) > 500:

                x, y, w, h = cv2.boundingRect(contour)

                roi_mask = mask[y:y+h, x:x+w]

                total_pixels = roi_mask.size

                matching_pixels = cv2.countNonZero(roi_mask)

                accuracy = (matching_pixels / total_pixels) * 100

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (255, 255, 255),
                    2
                )

                label = f"{color_name}: {accuracy:.1f}%"

                cv2.putText(
                    frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2
                )

    cv2.imshow("Colour Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

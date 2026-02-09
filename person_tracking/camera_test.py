import cv2
import numpy as np

# CONFIG
INPUT_IMAGE_PATH = "person_tracking/input_image.jpeg"
OUTPUT_IMAGE_PATH = "person_tracking/output_image.jpg"

# Load cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_profileface.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Read image
frame = cv2.imread(INPUT_IMAGE_PATH)
if frame is None:
    raise FileNotFoundError("Could not read input image")

h_img, w_img = frame.shape[:2]
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Face detection
faces = face_cascade.detectMultiScale(gray, 1.1, 4)
profiles = profile_cascade.detectMultiScale(gray, 1.1, 4)

best_face = None
best_confidence = 0

for (x, y, w, h) in faces:
    confidence = w * h
    if confidence > best_confidence:
        best_confidence = confidence
        best_face = (x, y, w, h)

if best_face is None:
    for (x, y, w, h) in profiles:
        confidence = w * h
        if confidence > best_confidence:
            best_confidence = confidence
            best_face = (x, y, w, h)


# ListenerState extraction
if best_face is not None:
    x, y, w, h = best_face

    center_x = x + w // 2
    center_y = y + h // 2
    face_size = w * h

    # Yaw estimation
    face_roi = gray[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(face_roi)

    yaw_degrees = 0.0
    if len(eyes) >= 2:
        eye_centers = [(ex + ew//2, ey + eh//2) for ex, ey, ew, eh in eyes]
        left_eye_x = min(ec[0] for ec in eye_centers)
        right_eye_x = max(ec[0] for ec in eye_centers)
        eye_balance = (right_eye_x - left_eye_x) / w
        yaw_degrees = (0.5 - eye_balance) * 60  # approx -30° to +30°

    listener_state = {
        "x": center_x,
        "y": center_y,
        "theta": yaw_degrees,
        "distance_proxy": face_size,
        "confidence": best_confidence / (w_img * h_img)
    }

    # Draw visuals
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

    overlay_text = [
        f"x: {listener_state['x']:.1f}",
        f"y: {listener_state['y']:.1f}",
        f"yaw (θ): {listener_state['theta']:.1f}°",
        f"dist proxy: {listener_state['distance_proxy']:.0f}",
        f"confidence: {listener_state['confidence']:.2f}"
    ]

    y0 = 30
    for i, text in enumerate(overlay_text):
        cv2.putText(
            frame,
            text,
            (10, y0 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    # Print for DSP / logging
    print("ListenerState:", listener_state)

else:
    cv2.putText(
        frame,
        "No face detected",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )
    print("No face detected")

# Save output image
cv2.imwrite(OUTPUT_IMAGE_PATH, frame)
print(f"Output saved to {OUTPUT_IMAGE_PATH}")

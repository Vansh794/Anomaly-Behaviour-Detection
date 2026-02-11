import cv2
import time
import csv
import os

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

eye_missing_frames = 0
ANOMALY_THRESHOLD = 30   # frames

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_detected = False
    face_detected = False

    for (x, y, w, h) in faces:
        face_detected = True
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.3, 5)

        if len(eyes) > 0:
            eyes_detected = True
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(
                    frame[y:y+h, x:x+w],
                    (ex, ey),
                    (ex+ew, ey+eh),
                    (255, 0, 0),
                    2
                )
    if eyes_detected:
        eye_missing_frames = 0
        status = "ATTENTIVE"
        color = (0, 255, 0)
    else:
        eye_missing_frames += 1
        if eye_missing_frames > ANOMALY_THRESHOLD:
            status = "ANOMALY DETECTED"
            color = (0, 0, 255)
        else:
            status = "POSSIBLE DISTRACTION"
            color = (0, 255, 255)
   


    cv2.putText(frame, status, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Behavior Anomaly Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import numpy as np
import threading
import time
from playsound import playsound

# =======================
# إعداد YOLO
# =======================
net = cv2.dnn.readNet("yolov4-tiny.weights", "yolov4-tiny.cfg")
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
output_layers = net.getUnconnectedOutLayersNames()

# =======================
# إعداد الكاميرا
# =======================
cap = cv2.VideoCapture(0)
WIDTH, HEIGHT = 640, 480
cap.set(3, WIDTH)
cap.set(4, HEIGHT)

# =======================
# Video Writer
# =======================
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output.avi", fourcc, 20.0, (WIDTH, HEIGHT))

# =======================
# إعدادات الحركة
# =======================
MIN_CONTOUR_AREA = 1500
MOTION_RATIO_THRESHOLD = 0.25  # ≈ نصف جسم شخص

# =======================
# إعدادات الصوت
# =======================
ALERT_COOLDOWN = 5  # ثواني
last_alert_time = 0

def alert_sound():
    playsound("alert2.py")

# =======================
# قراءة أول إطارين
# =======================
ret, frame1 = cap.read()
ret, frame2 = cap.read()

while True:
    if not ret:
        break

    # =======================
    # كشف الحركة
    # =======================
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    frame_area = WIDTH * HEIGHT
    total_motion_area = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA:
            continue
        total_motion_area += area
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame1, (x,y), (x+w, y+h), (0,255,0), 2)

    motion_ratio = total_motion_area / frame_area
    motion_detected = motion_ratio > MOTION_RATIO_THRESHOLD

    # =======================
    # كشف الأشخاص (YOLO)
    # =======================
    blob = cv2.dnn.blobFromImage(
        frame1, 1/255.0, (416,416), swapRB=True, crop=False
    )
    net.setInput(blob)
    detections = net.forward(output_layers)

    person_detected = False
    person_count = 0

    for out_det in detections:
        for det in out_det:
            scores = det[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if classes[class_id] == "person" and confidence > 0.5:
                person_detected = True
                person_count += 1

                cx = int(det[0] * WIDTH)
                cy = int(det[1] * HEIGHT)
                w = int(det[2] * WIDTH)
                h = int(det[3] * HEIGHT)
                x = int(cx - w/2)
                y = int(cy - h/2)

                cv2.rectangle(frame1, (x,y), (x+w, y+h), (0,0,255), 2)

    # =======================
    # تسجيل الفيديو
    # =======================
    if motion_detected or person_detected:
        out.write(frame1)

    # =======================
    # تشغيل الصوت (فقط عند شخص)
    # =======================
    current_time = time.time()
    if person_detected and (current_time - last_alert_time > ALERT_COOLDOWN):
        threading.Thread(
    target=alert_sound
).start()
        last_alert_time = current_time

    # =======================
    # عرض معلومات
    # =======================
    cv2.putText(frame1, f"Persons: {person_count}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.putText(frame1, f"Motion Ratio: {motion_ratio:.2f}", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.imshow("Security System", frame1)

    # =======================
    # تحديث الإطارات
    # =======================
    frame1 = frame2
    ret, frame2 = cap.read()

    if cv2.waitKey(30) & 0xFF == 27:
        break

# =======================
# تنظيف
# =======================
cap.release()
out.release()
cv2.destroyAllWindows()

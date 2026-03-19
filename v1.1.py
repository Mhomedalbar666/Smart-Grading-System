from PyQt5 import QtWidgets, QtGui, QtCore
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
# إعداد الصوت
# =======================
ALERT_COOLDOWN = 5  # ثواني
last_alert_time = 0

def alert_sound():
    playsound("alert2.wav")

# =======================
# الواجهة الرئيسية
# =======================
class SecurityGUI(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("نظام الحراسة الذكي")
        self.setGeometry(100, 100, 950, 600)
        self.setStyleSheet("background-color: #f5f5f5;")

        # =======================
        # عنوان جذاب
        # =======================
        self.title_label = QtWidgets.QLabel(self)
        self.title_label.setGeometry(10, 0, 920, 50)
        self.title_label.setAlignment(QtCore.Qt.AlignCenter)
        self.title_label.setText(
            "<h1 style='color:#2E8B57;'>نظام الحراسة الذكي للمكان</h1>"
            "<p style='color:#555;'>كشف الحركة والأشخاص مع تسجيل الفيديو وإنذار صوتي</p>"
        )

        # =======================
        # QLabel لعرض الفيديو
        # =======================
        self.video_label = QtWidgets.QLabel(self)
        self.video_label.setGeometry(10, 60, 640, 480)
        self.video_label.setStyleSheet("border: 2px solid #2E8B57;")

        # =======================
        # زر Start / Stop
        # =======================
        self.start_btn = QtWidgets.QPushButton("تشغيل", self)
        self.start_btn.setGeometry(670, 80, 250, 50)
        self.start_btn.setStyleSheet("font-size:16px; background-color:#2E8B57; color:white;")
        self.start_btn.clicked.connect(self.toggle_camera)

        # =======================
        # Slider لضبط حساسية الحركة
        # =======================
        self.motion_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.motion_slider.setGeometry(670, 170, 250, 30)
        self.motion_slider.setMinimum(1000)
        self.motion_slider.setMaximum(10000)
        self.motion_slider.setValue(2000)
        self.motion_slider.valueChanged.connect(self.update_motion_label)
        self.motion_label = QtWidgets.QLabel(f"حساسية الحركة: {self.motion_slider.value()}", self)
        self.motion_label.setGeometry(670, 140, 250, 25)

        # =======================
        # Slider لضبط نسبة الحركة Threshold
        # =======================
        self.ratio_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.ratio_slider.setGeometry(670, 250, 250, 30)
        self.ratio_slider.setMinimum(1)
        self.ratio_slider.setMaximum(50)
        self.ratio_slider.setValue(2)
        self.ratio_slider.valueChanged.connect(self.update_ratio_label)
        self.ratio_label = QtWidgets.QLabel(f"نسبة الكشف: {self.ratio_slider.value()/100:.2f}", self)
        self.ratio_label.setGeometry(670, 220, 250, 25)

        # =======================
        # مؤقت لتحديث الفيديو
        # =======================
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)

        # =======================
        # إعدادات الكاميرا
        # =======================
        self.cap = cv2.VideoCapture(0)
        self.WIDTH, self.HEIGHT = 640, 480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.HEIGHT)

        # =======================
        # Video Writer
        # =======================
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.out = cv2.VideoWriter("output.avi", fourcc, 20.0, (self.WIDTH, self.HEIGHT))

        # =======================
        # إعدادات الحراسة
        # =======================
        self.MIN_CONTOUR_AREA = self.motion_slider.value()
        self.MOTION_RATIO_THRESHOLD = self.ratio_slider.value()/100
        self.running = False

        # =======================
        # قراءة أول إطارين
        # =======================
        ret, self.frame1 = self.cap.read()
        ret, self.frame2 = self.cap.read()

    # =======================
    # Start / Stop
    # =======================
    def toggle_camera(self):
        self.running = not self.running
        if self.running:
            self.start_btn.setText("إيقاف")
            self.timer.start(30)
        else:
            self.start_btn.setText("تشغيل")
            self.timer.stop()

    # =======================
    # تحديث Slider Labels
    # =======================
    def update_motion_label(self):
        self.MIN_CONTOUR_AREA = self.motion_slider.value()
        self.motion_label.setText(f"حساسية الحركة: {self.MIN_CONTOUR_AREA}")

    def update_ratio_label(self):
        self.MOTION_RATIO_THRESHOLD = self.ratio_slider.value()/100
        self.ratio_label.setText(f"نسبة الكشف: {self.MOTION_RATIO_THRESHOLD:.2f}")

    # =======================
    # تحديث الفيديو
    # =======================
    def update_frame(self):
        global last_alert_time
        ret, frame = self.cap.read()
        if not ret:
            return

        # كشف الحركة
        diff_gray = cv2.absdiff(cv2.cvtColor(self.frame1, cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(self.frame2, cv2.COLOR_BGR2GRAY))
        blur = cv2.GaussianBlur(diff_gray, (5,5), 0)
        _, thresh = cv2.threshold(blur, 25, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=3)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = self.WIDTH * self.HEIGHT
        total_motion_area = 0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.MIN_CONTOUR_AREA:
                continue
            total_motion_area += area
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        motion_ratio = total_motion_area / frame_area
        motion_detected = motion_ratio > self.MOTION_RATIO_THRESHOLD

        # كشف الأشخاص
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416,416), swapRB=True, crop=False)
        net.setInput(blob)
        detections = net.forward(output_layers)

        person_detected = False
        for out_det in detections:
            for det in out_det:
                scores = det[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if classes[class_id] == "person" and confidence > 0.5:
                    person_detected = True
                    cx = int(det[0]*self.WIDTH)
                    cy = int(det[1]*self.HEIGHT)
                    w = int(det[2]*self.WIDTH)
                    h = int(det[3]*self.HEIGHT)
                    x = int(cx - w/2)
                    y = int(cy - h/2)
                    cv2.rectangle(frame, (x,y), (x+w, y+h), (0,0,255), 2)

        # تسجيل الفيديو
        if motion_detected or person_detected:
            self.out.write(frame)

        # إنذار صوتي
        current_time = time.time()
        if person_detected and (current_time - last_alert_time > ALERT_COOLDOWN):
            threading.Thread(target=alert_sound, daemon=True).start()
            last_alert_time = current_time

        # عرض الفيديو
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qt_img = QtGui.QImage(frame_rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qt_img)
        self.video_label.setPixmap(pixmap)

        # تحديث الإطارات
        self.frame1 = self.frame2
        self.frame2 = frame

# =======================
# تشغيل التطبيق
# =======================
app = QtWidgets.QApplication([])
window = SecurityGUI()
window.show()
app.exec_()
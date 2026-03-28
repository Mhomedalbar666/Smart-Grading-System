from PyQt5 import QtWidgets, QtGui, QtCore
import cv2
import numpy as np
import threading
import time
from playsound import playsound
import os
import sys

# =======================
# إنشاء مجلد التسجيلات
# =======================
if not os.path.exists("recordings"):
    os.makedirs("recordings")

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
ALERT_COOLDOWN = 5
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

        # =======================
        # تصميم Dashboard داكن
        # =======================
        self.setStyleSheet("""
        QWidget {
            background-color: #121212;
            color: #ffffff;
            font-family: Arial;
        }
        QPushButton {
            background-color: #1f8ef1;
            border-radius: 8px;
            padding: 10px;
            font-size: 16px;
        }
        QPushButton:hover {
            background-color: #3fa9f5;
        }
        QLabel {
            font-size: 14px;
        }
        QSlider::groove:horizontal {
            height: 8px;
            background: #444;
            border-radius: 4px;
        }
        QSlider::handle:horizontal {
            background: #1f8ef1;
            width: 18px;
            margin: -5px 0;
            border-radius: 9px;
        }
        """)

        # =======================
        # العنوان
        # =======================
        self.title_label = QtWidgets.QLabel(self)
        self.title_label.setGeometry(10, 0, 920, 60)
        self.title_label.setAlignment(QtCore.Qt.AlignCenter)
        self.title_label.setText(
            "<h1 style='color:#1f8ef1;'>نظام الحراسة الذكي</h1>"
            "<p style='color:#aaa;'>كشف الحركة | كشف الأشخاص | تسجيل تلقائي</p>"
        )

        # =======================
        # عرض الفيديو
        # =======================
        self.video_label = QtWidgets.QLabel(self)
        self.video_label.setGeometry(10, 70, 640, 480)
        self.video_label.setStyleSheet("border:2px solid #1f8ef1;")

        # =======================
        # زر التشغيل
        # =======================
        self.start_btn = QtWidgets.QPushButton("تشغيل النظام", self)
        self.start_btn.setGeometry(670, 90, 250, 50)
        self.start_btn.clicked.connect(self.toggle_camera)

        # =======================
        # Slider الحساسية
        # =======================
        self.motion_label = QtWidgets.QLabel("حساسية الحركة:", self)
        self.motion_label.setGeometry(670, 150, 250, 25)

        self.motion_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.motion_slider.setGeometry(670, 180, 250, 30)
        self.motion_slider.setRange(1000, 10000)
        self.motion_slider.setValue(2000)

        # =======================
        # Slider نسبة الكشف
        # =======================
        self.ratio_label = QtWidgets.QLabel("نسبة الكشف:", self)
        self.ratio_label.setGeometry(670, 220, 250, 25)

        self.ratio_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.ratio_slider.setGeometry(670, 250, 250, 30)
        self.ratio_slider.setRange(1, 50)
        self.ratio_slider.setValue(2)

        # =======================
        # صندوق الحالة
        # =======================
        self.status_box = QtWidgets.QLabel("🟢 النظام آمن", self)
        self.status_box.setGeometry(670, 310, 250, 60)
        self.status_box.setAlignment(QtCore.Qt.AlignCenter)
        self.status_box.setStyleSheet("""
        background-color:#1e1e1e;
        border-radius:10px;
        font-size:16px;
        """)

        # =======================
        # زر فتح التسجيلات
        # =======================
        self.open_recordings_btn = QtWidgets.QPushButton("📂 فتح التسجيلات", self)
        self.open_recordings_btn.setGeometry(670, 390, 250, 45)
        self.open_recordings_btn.clicked.connect(self.open_recordings)

        # =======================
        # الكاميرا
        # =======================
        self.cap = cv2.VideoCapture(0)
        self.WIDTH, self.HEIGHT = 640, 480
        self.cap.set(3, self.WIDTH)
        self.cap.set(4, self.HEIGHT)

        # =======================
        # Video Writer
        # =======================
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        filename = f"recordings/حادثة_{time.strftime('%Y-%m-%d_%H-%M-%S')}.avi"
        self.out = cv2.VideoWriter(filename, fourcc, 20.0, (self.WIDTH, self.HEIGHT))

        # =======================
        # متغيرات
        # =======================
        self.running = False
        ret, self.frame1 = self.cap.read()
        ret, self.frame2 = self.cap.read()

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)

    def toggle_camera(self):
        self.running = not self.running
        if self.running:
            self.start_btn.setText("إيقاف النظام")
            self.timer.start(30)
        else:
            self.start_btn.setText("تشغيل النظام")
            self.timer.stop()

    def open_recordings(self):
        os.startfile("recordings")

    def update_frame(self):
        global last_alert_time
        ret, frame = self.cap.read()
        if not ret:
            return

        # كشف الحركة
        diff = cv2.absdiff(
            cv2.cvtColor(self.frame1, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(self.frame2, cv2.COLOR_BGR2GRAY)
        )
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        for c in contours:
            if cv2.contourArea(c) > self.motion_slider.value():
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                motion_detected = True

        # كشف الأشخاص
        blob = cv2.dnn.blobFromImage(frame, 1/255, (416,416), swapRB=True)
        net.setInput(blob)
        outs = net.forward(output_layers)

        person_detected = False
        for out in outs:
            for det in out:
                scores = det[5:]
                class_id = np.argmax(scores)
                if classes[class_id] == "person" and scores[class_id] > 0.5:
                    person_detected = True

        # تحديث الحالة
        if person_detected:
            self.status_box.setText("🔴 تم رصد شخص!")
            self.status_box.setStyleSheet("background-color:#8B0000; border-radius:10px;")
        elif motion_detected:
            self.status_box.setText("🟡 حركة غير طبيعية")
            self.status_box.setStyleSheet("background-color:#8B8000; border-radius:10px;")
        else:
            self.status_box.setText("🟢 النظام آمن")
            self.status_box.setStyleSheet("background-color:#1e1e1e; border-radius:10px;")

        # تسجيل + صوت
        if motion_detected or person_detected:
            self.out.write(frame)

        if person_detected  and time.time() - last_alert_time > ALERT_COOLDOWN:
            threading.Thread(target=alert_sound, daemon=True).start()
            last_alert_time = time.time()

        # ===== عرض الفيديو بالألوان RGB بشكل صحيح =====
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w

        qt_image = QtGui.QImage(
            frame_rgb.data,
            w,
            h,
            bytes_per_line,
            QtGui.QImage.Format_RGB888
        )
        self.video_label.setPixmap(QtGui.QPixmap.fromImage(qt_image))

        self.frame1 = self.frame2
        self.frame2 = frame

    def closeEvent(self, event):
        self.cap.release()
        self.out.release()
        event.accept()

# =======================
# تشغيل التطبيق
# =======================
app = QtWidgets.QApplication(sys.argv)
window = SecurityGUI()
window.show()
sys.exit(app.exec_())
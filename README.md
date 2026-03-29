# Smart Guardian System

An Intelligent Security System leveraging Computer Vision and Deep Learning for motion detection, person recognition, and automated incident recording, with audible alerts when suspicious activity is detected. The system is designed to focus on capturing movement rather than periods of inactivity.

---
## 🎥 Demo Video

🛡️ **Smart Guardian System – AI Surveillance System**

▶️ [Watch on YouTube](https://youtu.be/aT3ghSDqik0)

## Features
- Detect abnormal motion and focus on capturing movements, ignoring long periods of inactivity.
- Detect people using YOLOv4-tiny.
- Automatic video recording on motion or person detection.
- Audible alerts for suspicious activity.
- Adjustable motion sensitivity and detection threshold via a user-friendly GUI.
- Start/Stop system controls integrated in the GUI.
- Easy access to recorded incidents.

---

## Development History
- **Version 1:** Basic motion detection with alert sound only.
- **Version 2:** Added GUI with start/stop system control and motion recording.
- **Version 3 (Current):** Improved GUI, refined motion sensitivity, person detection via YOLOv4-tiny, automatic video recording, and audible alerts.

---

## Tools & Technologies
- Python 3.x
- OpenCV
- PyQt5
- NumPy
- threading
- playsound
- YOLOv4-tiny

---

## Theoretical Knowledge Applied
- **Deep Learning:** Object detection with YOLOv4-tiny.
- **Computer Vision:** Frame differencing, contour detection.
- **Reinforcement Learning (Basic Concepts):** Environment, Agent, Policies.
- **Cybersecurity Basics:** Early Intrusion Detection System concepts.

---

## How to Run
1. Install required libraries:
   ```bash
   pip install opencv-python PyQt5 numpy playsound

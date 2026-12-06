# SmartVision
YOLO-based person detection + face recognition + automated attendance.

## Modules
1. Face dataset collection
2. LBPH face-model training
3. YOLO person detection
4. Face recognition
5. Attendance logging
6. Streamlit dashboard

## Setup
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

Place `yolo11n.pt` (or another Ultralytics YOLO model) in `models/` or let Ultralytics download it.

## Run
```bash
python face_recognition/collect_faces.py
python face_recognition/train_faces.py
python main.py
streamlit run dashboard/dashboard.py
```

Press `Q` to stop the camera.


## AI Greeting Chatbot

The dashboard now includes a SmartVision AI Assistant. When you upload a picture or capture one with the camera, the LBPH face recognizer analyzes the face and the assistant responds with a personalized greeting.

Example:
- Recognized **harsh raj** → **"Hi Harsh Raj 👋 Welcome back! I recognized you."**
- Recognized another registered person → **"Hi <Name> 👋 I recognized you."**
- Unknown face → the assistant says it cannot identify the person.

### Important OpenCV dependency
LBPH uses `cv2.face`, which is provided by `opencv-contrib-python`. If another OpenCV package is already installed, replace it with the contrib package:

```bash
pip uninstall opencv-python opencv-python-headless -y
pip install opencv-contrib-python
```

Then run:

```bash
streamlit run dashboard/dashboard.py
```

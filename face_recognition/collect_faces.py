import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATASET = BASE / "dataset"
CASCADE = BASE / "models" / "haarcascade_frontalface_default.xml"

name = input("Enter person name: ").strip()
if not name:
    raise SystemExit("Name cannot be empty.")

person_dir = DATASET / name
person_dir.mkdir(parents=True, exist_ok=True)

cascade = cv2.CascadeClassifier(str(CASCADE))
if cascade.empty():
    raise FileNotFoundError(f"Cascade not found: {CASCADE}")

cap = cv2.VideoCapture(0)
count = 0
target = 30

while count < target:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces[:1]:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"Captured: {count}/{target}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Collect Face Dataset", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 32 and len(faces):
        x,y,w,h = faces[0]
        face = gray[y:y+h, x:x+w]
        count += 1
        cv2.imwrite(str(person_dir / f"{count}.jpg"), face)
        print("Saved", count)
    elif key in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
print("Dataset saved to:", person_dir) 

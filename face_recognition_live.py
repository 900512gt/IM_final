import cv2
import os

# ===== 載入模型 =====
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('face.yml')

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
if face_cascade.empty():
    print("Cascade XML not loaded!")
    exit()

# ===== 自動建立 ID → 名稱 對照表 =====
faces_dir = 'faces'
name = {}
id_counter = 1
for person_name in sorted(os.listdir(faces_dir)):
    if os.path.isdir(os.path.join(faces_dir, person_name)):
        name[str(id_counter)] = person_name
        id_counter += 1

print('ID mapping:', name)

# ===== 開啟攝影機 =====
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)

while True:
    ret, img = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    img = cv2.resize(img, (540, 300))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(80, 80))

    for (x, y, w, h) in faces:
        face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        idnum, confidence = recognizer.predict(face_img)
        if confidence < 85:
            text = name.get(str(idnum), "???")
        else:
            text = "???"
        print("Confidence:", confidence)
        # 畫矩形與文字
        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(img, text, (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)

    cv2.imshow("Face Recognition", img)

    # 監聽 ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

    # 監測視窗是否被關閉（按 X）
    if cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()

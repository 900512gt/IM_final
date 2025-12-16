import cv2
import numpy as np
import os

# 載入人臉偵測模型
detector = cv2.CascadeClassifier(
    'xml/haarcascade_frontalface_default.xml'
)

# 建立 LBPH 人臉辨識器
recog = cv2.face.LBPHFaceRecognizer_create(radius=1,neighbors=8,grid_x=8,grid_y=8)
faces = []   # 儲存人臉影像
ids = []     # 儲存對應的 id

faces_dir = 'faces'   # video_to_faces 產生的資料夾
current_id = 1

# ===== 自動讀取 faces 資料夾 =====
for person_name in sorted(os.listdir(faces_dir)):
    person_path = os.path.join(faces_dir, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f'Loading {person_name} → ID {current_id}')

    for file in os.listdir(person_path):
        if not file.lower().endswith('.jpg'):
            continue

        img_path = os.path.join(person_path, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_np = np.array(gray, 'uint8')

        faces.append(img_np)
        ids.append(current_id)

    current_id += 1

print('training...')
recog.train(faces, np.array(ids))
recog.save('face.yml')
print('ok!')

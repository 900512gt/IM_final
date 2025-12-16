import cv2
import os

# ===================== 設定區 =====================
VIDEOS_DIR = 'videos'     # 放影片的資料夾
os.makedirs(VIDEOS_DIR, exist_ok=True)  # 如果資料夾不存在就建立
FACES_DIR = 'faces'       # 輸出人臉圖片資料夾
CASCADE_PATH = 'haarcascade_frontalface_default.xml'
FACE_SIZE = (200, 200)
SAVE_EVERY_N_FRAMES = 2   # 每 N frame 存一張
MIN_FACE_SIZE = (80, 80)
MAX_IMAGES = 100
# =================================================

os.makedirs(FACES_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

print('=== Extracting faces from videos ===')

for video_file in sorted(os.listdir(VIDEOS_DIR)):
    if not video_file.lower().endswith(('.mp4', '.avi', '.mov')):
        continue

    video_path = os.path.join(VIDEOS_DIR, video_file)
    video_name = os.path.splitext(video_file)[0]

    print(f'\nProcessing {video_file}')

    person_dir = os.path.join(FACES_DIR, video_name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    img_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % SAVE_EVERY_N_FRAMES == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, 1.1, 5, minSize=MIN_FACE_SIZE
            )

            if len(faces) > 0:
                # 只取最大臉
                x, y, w, h = max(
                    faces, key=lambda f: f[2] * f[3]
                )

                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, FACE_SIZE)

                filename = f'{video_name}_{img_count}.jpg'
                save_path = os.path.join(person_dir, filename)
                cv2.imwrite(save_path, face)

                img_count += 1

        if img_count >= MAX_IMAGES:
            break
        frame_count += 1
        
    cap.release()
    print(f'Saved {img_count} face images')

print('\n=== DONE ===')

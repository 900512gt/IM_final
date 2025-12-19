import cv2
import os
import argparse
from pathlib import Path

# ===================== 預設設定 =====================
VIDEOS_DIR = "videos"        # 放影片的資料夾
FACES_DIR  = "faces"         # 輸出人臉圖片資料夾
CASCADE_PATH = "haarcascade_frontalface_default.xml"

FACE_SIZE = (200, 200)
MIN_FACE_SIZE = (80, 80)
MAX_IMAGES = 100

DEFAULT_SAVE_FPS = 2        
# ======================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--videos_dir", type=str, default=VIDEOS_DIR)
    p.add_argument("--faces_dir", type=str, default=FACES_DIR)
    p.add_argument("--cascade", type=str, default=CASCADE_PATH)

   
    p.add_argument("--save_fps", type=int, default=DEFAULT_SAVE_FPS,
                   help="max saved face images per second (default: 2)")


    p.add_argument("--save_every_n_frames", type=int, default=0,
                   help="override: save every N frames (if >0, it overrides save_fps)")

    p.add_argument("--max_images", type=int, default=MAX_IMAGES)
    p.add_argument("--min_face", type=int, default=MIN_FACE_SIZE[0],
                   help="min face size (square), default 80")
    return p.parse_args()

def load_cascade(path: str):
    # 先嘗試用使用者給的路徑/檔名
    cascade = cv2.CascadeClassifier(path)
    if not cascade.empty():
        return cascade

    # 若失敗，嘗試 OpenCV 內建 haarcascades
    try:
        fallback = str(Path(cv2.data.haarcascades) / Path(path).name)
        cascade = cv2.CascadeClassifier(fallback)
        if not cascade.empty():
            print(f"[INFO] cascade fallback to: {fallback}")
            return cascade
    except Exception:
        pass

    return cascade  # empty

def calc_save_every_n_frames(cap: cv2.VideoCapture, save_fps: int):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    save_fps = max(1, int(save_fps))
    n = max(1, int(round(fps / save_fps)))
    return fps, n

def main():
    args = parse_args()

    os.makedirs(args.videos_dir, exist_ok=True)
    os.makedirs(args.faces_dir, exist_ok=True)

    face_cascade = load_cascade(args.cascade)
    if face_cascade.empty():
        print(f"[ERROR] Cannot load cascade: {args.cascade}")
        print("建議：把 haarcascade_frontalface_default.xml 放在專案根目錄，或確保 OpenCV 安裝正常。")
        return

    print("=== Extracting faces from videos ===")

    video_files = sorted(os.listdir(args.videos_dir))
    found_any = False

    for video_file in video_files:
        if not video_file.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v")):
            continue

        found_any = True
        video_path = os.path.join(args.videos_dir, video_file)
        video_name = os.path.splitext(video_file)[0]

        print(f"\nProcessing {video_file}")

        person_dir = os.path.join(args.faces_dir, video_name)
        os.makedirs(person_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[WARN] Cannot open video: {video_path}")
            continue

        if args.save_every_n_frames and args.save_every_n_frames > 0:
            save_every_n_frames = int(args.save_every_n_frames)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30.0
            print(f"[INFO] override save_every_n_frames={save_every_n_frames} (video_fps≈{fps:.1f})")
        else:
            fps, save_every_n_frames = calc_save_every_n_frames(cap, args.save_fps)
            print(f"[INFO] video_fps~{fps:.1f}, save_fps={args.save_fps} => save_every_n_frames={save_every_n_frames}")


        frame_count = 0
        img_count = 0

        min_face = (int(args.min_face), int(args.min_face))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % save_every_n_frames == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=min_face)

                if len(faces) > 0:
                    # 只取最大臉
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

                    face = gray[y:y+h, x:x+w]
                    face = cv2.resize(face, FACE_SIZE)

                    filename = f"{video_name}_{img_count}.jpg"
                    save_path = os.path.join(person_dir, filename)
                    cv2.imwrite(save_path, face)
                    img_count += 1

            if img_count >= int(args.max_images):
                break

            frame_count += 1

        cap.release()
        print(f"Saved {img_count} face images -> {person_dir}")

    if not found_any:
        print(f"[WARN] No videos found in: {Path(args.videos_dir).resolve()}")

    print("\n=== DONE ===")

if __name__ == "__main__":
    main()


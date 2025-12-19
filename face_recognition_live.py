import cv2
import os
import argparse

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cam", type=int, default=0, help="camera index (default: 0)")
    p.add_argument("--video", type=str, default=None, help="mp4/mov path, e.g. videos/test.mp4")
    p.add_argument("--model", type=str, default="face.yml", help="LBPH model file")
    p.add_argument("--faces_dir", type=str, default="faces", help="faces folder for ID mapping")
    p.add_argument("--threshold", type=float, default=85.0, help="LBPH confidence threshold (lower is stricter)")
    p.add_argument("--display_width", type=int, default=900, help="resize display to this width if needed")
    return p.parse_args()

def clamp_box(x, y, w, h, W, H):
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    return x1, y1, x2, y2

def main():
    args = parse_args()

    # cv2.face needs opencv-contrib
    if not hasattr(cv2, "face"):
        print("[ERROR] cv2.face not found. Install opencv-contrib-python:")
        print("        py -m pip uninstall -y opencv-python opencv-python-headless")
        print("        py -m pip install -U opencv-contrib-python")
        return

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model} (run train_from_face.py first)")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(args.model)

    # load cascades
    front_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    if front_cascade.empty() or profile_cascade.empty():
        print("[ERROR] Cascade XML not loaded!")
        return

    # ID mapping
    if not os.path.isdir(args.faces_dir):
        print(f"[ERROR] faces_dir not found: {args.faces_dir}")
        return

    id2name = {}
    idx = 1
    for person_name in sorted(os.listdir(args.faces_dir)):
        if os.path.isdir(os.path.join(args.faces_dir, person_name)):
            id2name[str(idx)] = person_name
            idx += 1
    print("ID mapping:", id2name)

    # open source
    if args.video:
        cap = cv2.VideoCapture(args.video)
        src_label = args.video
    else:
        cap = cv2.VideoCapture(args.cam)
        src_label = f"camera {args.cam}"

    if not cap.isOpened():
        print(f"Cannot open {src_label}")
        return

    cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to grab frame")
            break

        # ---- Detect on ORIGINAL frame (no forced aspect distortion) ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # 1) try frontal first
        faces = front_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        # 2) only if no frontal found, try profile (and flipped profile)
        if len(faces) == 0:
            faces_prof = profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            gray_flip = cv2.flip(gray, 1)
            faces_prof_flip = profile_cascade.detectMultiScale(
                gray_flip, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            W = gray.shape[1]
            faces_prof_flip = [(W - x - w, y, w, h) for (x, y, w, h) in faces_prof_flip]

            faces = list(faces_prof) + list(faces_prof_flip)

        # 如果偵測到很多框：只取「最大臉」避免假框干擾
        best = None
        if len(faces) > 0:
            best = max(faces, key=lambda f: f[2] * f[3])

        # ---- draw & recognize ----
        show = frame.copy()
        if best is not None:
            x, y, w, h = best
            H, W = gray.shape[:2]
            x1, y1, x2, y2 = clamp_box(x, y, w, h, W, H)

            face_roi = gray[y1:y2, x1:x2]
            if face_roi.size > 0:
                face_img = cv2.resize(face_roi, (200, 200), interpolation=cv2.INTER_AREA)
                pred_id, conf = recognizer.predict(face_img)

                if conf < args.threshold:
                    label = id2name.get(str(pred_id), "???")
                else:
                    label = "???"

                cv2.rectangle(show, (x1, y1), (x2, y2), (0, 255, 0), 2)
                ty = y1 - 10 if y1 - 10 > 20 else y2 + 25
                cv2.putText(show, f"{label} ({conf:.1f})", (x1, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

        # display resize (keep aspect)
        h0, w0 = show.shape[:2]
        if w0 > args.display_width:
            s = args.display_width / w0
            show = cv2.resize(show, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)

        cv2.imshow("Face Recognition", show)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()



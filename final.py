from pathlib import Path
import csv
import sys

import cv2
from ultralytics import YOLO

# --- UI: folder picker (built-in tkinter) ---
import tkinter as tk
from tkinter import filedialog, messagebox


def pick_dir(title: str) -> Path:
    root = tk.Tk()
    root.withdraw()
    d = filedialog.askdirectory(title=title)
    root.destroy()
    return Path(d) if d else Path()


def is_image(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def main():
    input_dir = pick_dir("選擇輸入圖片資料夾（放教室照片）")
    if not input_dir or not input_dir.exists():
        messagebox.showerror("錯誤", "你沒有選擇有效的輸入資料夾")
        return

    out_dir = pick_dir("選擇輸出資料夾（輸出 counts.csv 與標註圖）")
    if not out_dir or not out_dir.exists():
        messagebox.showerror("錯誤", "你沒有選擇有效的輸出資料夾")
        return

    ann_dir = out_dir / "annotated"
    ann_dir.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in input_dir.iterdir() if p.is_file() and is_image(p)])
    if not images:
        messagebox.showwarning("沒有圖片", f"資料夾裡找不到圖片：\n{input_dir}")
        return

    # 載入 YOLO 預訓練模型
    model = YOLO("yolo11n.pt")

    csv_path = out_dir / "counts.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "people_count"])

        for img_path in images:
            # 只偵測 person（COCO: person=0）
            results = model.predict(source=str(img_path), classes=[0], conf=0.25, verbose=False)
            r = results[0]
            people = 0 if r.boxes is None else len(r.boxes)

            annotated = r.plot()
            cv2.imwrite(str(ann_dir / img_path.name), annotated)

            w.writerow([img_path.name, people])
            print(img_path.name, people)

    messagebox.showinfo(
        "完成",
        f"已完成！\n\nCSV：{csv_path}\n標註圖資料夾：{ann_dir}"
    )


if __name__ == "__main__":
    main()

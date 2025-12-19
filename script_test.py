import sys
import shutil
from pathlib import Path

from PyQt5.QtCore import Qt, QProcess
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QLineEdit, QTextEdit, QMessageBox, QCheckBox, QGroupBox,
    QProgressBar, QScrollArea, QGridLayout, QSpinBox
)

ROOT = Path(__file__).resolve().parent

SCRIPT_EXTRACT = ROOT / "video_to_faces.py"
SCRIPT_TRAIN   = ROOT / "train_from_face.py"
SCRIPT_TEST    = ROOT / "face_recognition_live.py"

VIDEOS_DIR = ROOT / "videos"
FACES_DIR  = ROOT / "faces"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_FILTER = "Video Files (*.mp4 *.mov *.avi *.mkv *.wmv *.m4v)"

def ensure_xml_for_original_scripts():
    """
    保險：把 OpenCV 內建 haarcascade 複製到專案（避免找不到 xml）
    """
    import cv2
    src = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not src.exists():
        raise RuntimeError("找不到 OpenCV 內建 haarcascade_frontalface_default.xml")

    dst1 = ROOT / "haarcascade_frontalface_default.xml"
    if not dst1.exists():
        shutil.copy2(src, dst1)

    xml_dir = ROOT / "xml"
    xml_dir.mkdir(exist_ok=True)
    dst2 = xml_dir / "haarcascade_frontalface_default.xml"
    if not dst2.exists():
        shutil.copy2(src, dst2)

def list_images(folder: Path):
    if not folder.exists():
        return []
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]

class PipelineUIPlus(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Training Pipeline UI（外部串接三支程式 + 預覽）")
        self.setMinimumSize(1200, 720)

        self.video_path = ""
        self.dst_video_path = ""
        self.current_label = ""

        self.proc = None
        self.steps = []
        self.step_idx = 0

        self._build_ui()
        self._check_scripts()

    def _build_ui(self):
        root = QHBoxLayout(self)

        # ---------------- Left: controls/log ----------------
        left = QVBoxLayout()

        g_in = QGroupBox("輸入")
        v_in = QVBoxLayout(g_in)

        rowv = QHBoxLayout()
        self.lbl_video = QLabel("影片：未選擇")
        btn_pick = QPushButton("選擇影片")
        btn_pick.clicked.connect(self.pick_video)
        rowv.addWidget(btn_pick)
        rowv.addWidget(self.lbl_video, 1)
        v_in.addLayout(rowv)

        rowl = QHBoxLayout()
        rowl.addWidget(QLabel("人名(label)："))
        self.ed_label = QLineEdit()
        self.ed_label.setPlaceholderText("例如：me / 小明（預設=影片檔名）")
        rowl.addWidget(self.ed_label, 1)
        v_in.addLayout(rowl)

        # ✅ 新增：每秒存幾張（控制擷取密度）
        rowfps = QHBoxLayout()
        rowfps.addWidget(QLabel("擷取密度（每秒最多存幾張臉）："))
        self.sp_save_fps = QSpinBox()
        self.sp_save_fps.setRange(1, 10)
        self.sp_save_fps.setValue(2)  # ✅ 預設每秒2張
        self.sp_save_fps.setToolTip("建議 1~3；越大存越密，可能更容易存到模糊/轉頭造成 ???")
        rowfps.addWidget(self.sp_save_fps)
        rowfps.addStretch(1)
        v_in.addLayout(rowfps)

        self.ck_test = QCheckBox("最後用影片測試辨識（執行 face_recognition_live.py --video ...）")
        self.ck_test.setChecked(True)
        v_in.addWidget(self.ck_test)

        left.addWidget(g_in)

        rowbtn = QHBoxLayout()
        self.btn_run = QPushButton("一鍵執行：擷取 → 訓練 →（測試）")
        self.btn_run.clicked.connect(self.run_pipeline)

        self.btn_refresh_preview = QPushButton("刷新預覽")
        self.btn_refresh_preview.clicked.connect(self.refresh_preview)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.clicked.connect(self.stop_pipeline)
        self.btn_stop.setEnabled(False)

        rowbtn.addWidget(self.btn_run)
        rowbtn.addWidget(self.btn_refresh_preview)
        rowbtn.addWidget(self.btn_stop)
        left.addLayout(rowbtn)

        self.pbar = QProgressBar()
        self.pbar.setValue(0)
        left.addWidget(self.pbar)

        self.status = QLabel("狀態：待命")
        left.addWidget(self.status)

        self.logbox = QTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setPlaceholderText("程式輸出（stdout/stderr）會顯示在這裡…")
        left.addWidget(self.logbox, 1)

        hint = QLabel(
            "說明：本 UI 只負責串流程與顯示結果，不會把三支程式碼合併。\n"
            "測試步驟會另外開 OpenCV 視窗；關掉/按 ESC 後才會回到 UI。"
        )
        hint.setStyleSheet("color: gray;")
        left.addWidget(hint)

        root.addLayout(left, 1)

        # ---------------- Right: preview ----------------
        right = QVBoxLayout()

        g_prev = QGroupBox("擷取結果預覽（faces/<label>/ 前 120 張）")
        v_prev = QVBoxLayout(g_prev)

        self.lbl_prev_path = QLabel("預覽資料夾：尚未產生")
        self.lbl_prev_path.setStyleSheet("color: gray;")
        v_prev.addWidget(self.lbl_prev_path)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.thumb_container = QWidget()
        self.grid = QGridLayout(self.thumb_container)
        self.grid.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.thumb_container)
        v_prev.addWidget(self.scroll, 1)

        right.addWidget(g_prev, 1)
        root.addLayout(right, 2)

    def _check_scripts(self):
        missing = []
        for p in (SCRIPT_EXTRACT, SCRIPT_TRAIN, SCRIPT_TEST):
            if not p.exists():
                missing.append(p.name)
        if missing:
            QMessageBox.critical(
                self, "缺少檔案",
                "找不到：" + ", ".join(missing) + "\n請把 pipeline_ui_plus.py 放在三支 .py 同一層。"
            )

    def log(self, s: str):
        self.logbox.append(s.rstrip("\n"))
        self.logbox.ensureCursorVisible()

    def set_status(self, s: str):
        self.status.setText("狀態：" + s)

    def clear_grid(self):
        while self.grid.count():
            it = self.grid.takeAt(0)
            w = it.widget()
            if w:
                w.deleteLater()

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇影片", str(ROOT), VID_FILTER)
        if path:
            self.video_path = path
            self.lbl_video.setText(f"影片：{path}")
            if not self.ed_label.text().strip():
                self.ed_label.setText(Path(path).stem)

    def build_steps(self):
        VIDEOS_DIR.mkdir(exist_ok=True)
        FACES_DIR.mkdir(exist_ok=True)

        label = self.ed_label.text().strip() or Path(self.video_path).stem
        self.current_label = label

        v = Path(self.video_path)
        self.dst_video_path = str(VIDEOS_DIR / f"{label}{v.suffix.lower()}")
        if Path(self.dst_video_path).resolve() != v.resolve():
            shutil.copy2(str(v), self.dst_video_path)

        self.log(f"[OK] 影片準備：{self.dst_video_path}")
        self.log(f"[OK] 預期輸出 faces：{FACES_DIR / label}")

        save_fps = int(self.sp_save_fps.value())

        steps = []
        # ✅ 把 UI 選的 save_fps 丟給 video_to_faces.py
        steps.append((SCRIPT_EXTRACT, ["--save_fps", str(save_fps)]))
        steps.append((SCRIPT_TRAIN, []))
        if self.ck_test.isChecked():
            steps.append((SCRIPT_TEST, ["--video", self.dst_video_path]))
        return steps

    def run_pipeline(self):
        if not self.video_path:
            QMessageBox.warning(self, "缺少影片", "請先選擇影片")
            return

        try:
            ensure_xml_for_original_scripts()
        except Exception as e:
            QMessageBox.critical(self, "XML 準備失敗", str(e))
            return

        try:
            self.steps = self.build_steps()
        except Exception as e:
            QMessageBox.critical(self, "準備失敗", str(e))
            return

        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.pbar.setValue(0)
        self.step_idx = 0

        self.log("\n===== 開始執行 Pipeline =====")
        self.start_next_step()

    def start_next_step(self):
        if self.step_idx >= len(self.steps):
            self.pbar.setValue(100)
            self.set_status("全部完成 ✅")
            self.log("===== Pipeline 完成 =====\n")
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.proc = None
            self.refresh_preview()
            return

        script, args = self.steps[self.step_idx]
        base = int(self.step_idx * 100 / max(1, len(self.steps)))
        self.pbar.setValue(base)

        self.set_status(f"執行中：{script.name} {' '.join(args)}")
        self.log(f"\n>> python {script.name} {' '.join(args)}")

        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.readyReadStandardOutput.connect(self.on_stdout)
        self.proc.readyReadStandardError.connect(self.on_stderr)
        self.proc.finished.connect(self.on_finished)

        self.proc.start(sys.executable, [str(script)] + args)
        if not self.proc.waitForStarted(3000):
            self.log("[ERROR] 無法啟動程序")
            self.stop_pipeline()

    def on_stdout(self):
        if not self.proc:
            return
        data = self.proc.readAllStandardOutput().data().decode(errors="ignore")
        if data.strip():
            self.log(data)

    def on_stderr(self):
        if not self.proc:
            return
        data = self.proc.readAllStandardError().data().decode(errors="ignore")
        if data.strip():
            self.log(data)

    def on_finished(self, code, status):
        script, _ = self.steps[self.step_idx]
        if code != 0:
            self.log(f"[FAILED] {script.name} 結束碼：{code}")
            self.set_status(f"失敗：{script.name}")
            QMessageBox.critical(self, "執行失敗", f"{script.name} 失敗（code={code}）\n請看下方 log。")
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.proc = None
            return

        self.log(f"[OK] {script.name} 完成")
        self.step_idx += 1
        self.start_next_step()

    def stop_pipeline(self):
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None
        self.set_status("已停止")
        self.log("===== Pipeline 已停止 =====\n")
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def refresh_preview(self):
        if not self.current_label:
            self.lbl_prev_path.setText("預覽資料夾：尚未產生")
            return

        folder = FACES_DIR / self.current_label
        self.lbl_prev_path.setText(f"預覽資料夾：{folder}")
        self.clear_grid()

        imgs = list_images(folder)[:120]
        if not imgs:
            note = QLabel("（目前沒有圖片：請先跑擷取）")
            note.setStyleSheet("color: gray;")
            self.grid.addWidget(note, 0, 0)
            return

        cols = 6
        for i, p in enumerate(imgs):
            pix = QPixmap(str(p))
            if pix.isNull():
                continue
            pix = pix.scaled(160, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation)

            lbl = QLabel()
            lbl.setPixmap(pix)
            lbl.setToolTip(str(p))

            r = i // cols
            c = i % cols
            self.grid.addWidget(lbl, r, c)

def main():
    app = QApplication(sys.argv)
    w = PipelineUIPlus()
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()

import sys
from collections import OrderedDict

import numpy as np
import av

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QHBoxLayout, QVBoxLayout, QSpinBox, QSlider, QCheckBox, QMessageBox
)


class ExactVideoReader:
    def __init__(self, path):
        self.path = path
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]

        self.total_frames = self.stream.frames if self.stream.frames and self.stream.frames > 0 else None
        self._frame_rate = float(self.stream.average_rate) if self.stream.average_rate else None
        self._time_base = float(self.stream.time_base) if self.stream.time_base else None
        self._cache = OrderedDict()
        self._cache_limit = 96
        self._decoder = None
        self._decoder_cursor = None

    def close(self):
        try:
            self.container.close()
        except Exception:
            pass

    def _store_cache(self, index, img):
        self._cache[index] = img
        self._cache.move_to_end(index)
        while len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    def _frame_index_from_frame(self, frame):
        if self._frame_rate and frame.time is not None:
            return int(round(frame.time * self._frame_rate))
        if self._frame_rate and self._time_base and frame.pts is not None:
            return int(round(frame.pts * self._time_base * self._frame_rate))
        return None

    def _seek_to_index(self, n):
        seek_index = max(0, n - 16)
        if self._frame_rate and self._time_base:
            seek_timestamp = int(max(0, seek_index / self._frame_rate / self._time_base))
            self.container.seek(seek_timestamp, any_frame=False, backward=True, stream=self.stream)
        else:
            self.container.seek(0, any_frame=False, backward=True, stream=self.stream)
            seek_index = 0

        self._decoder = self.container.decode(self.stream)
        self._decoder_cursor = seek_index

    def get_frame(self, n):
        if n < 0:
            return None
        if n in self._cache:
            self._cache.move_to_end(n)
            return self._cache[n]

        if self._decoder is None or self._decoder_cursor is None or n < self._decoder_cursor:
            self._seek_to_index(n)

        if self._decoder is None:
            return None

        for frame in self._decoder:
            frame_index = self._frame_index_from_frame(frame)
            if frame_index is None:
                frame_index = self._decoder_cursor if self._decoder_cursor is not None else n

            img = frame.to_ndarray(format="bgr24")
            self._store_cache(frame_index, img)
            self._decoder_cursor = frame_index + 1

            if frame_index >= n:
                return img

        return self._cache.get(n)


def bgr_to_qpixmap(img_bgr, target_w=640, target_h=360):
    img_rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    h, w, ch = img_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    pix = QPixmap.fromImage(qimg).scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix


class CompareWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("双视频精确帧对比工具")
        self.resize(1400, 800)

        self.reader_a = None
        self.reader_b = None
        self.max_index = 0

        self.label_a = QLabel("视频 A")
        self.label_b = QLabel("视频 B")
        self.label_diff = QLabel("差异图")
        for lb in (self.label_a, self.label_b, self.label_diff):
            lb.setAlignment(Qt.AlignCenter)
            lb.setMinimumSize(420, 260)
            lb.setStyleSheet("background: #111; color: #ddd; border: 1px solid #333;")

        self.btn_open_a = QPushButton("打开视频 A")
        self.btn_open_b = QPushButton("打开视频 B")
        self.btn_prev = QPushButton("上一帧")
        self.btn_next = QPushButton("下一帧")

        self.spin_idx = QSpinBox()
        self.spin_idx.setRange(0, 0)
        self.spin_idx.setPrefix("帧号: ")

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)

        self.chk_diff = QCheckBox("显示差异图")
        self.info = QLabel("未加载视频")
        self.info.setStyleSheet("color: #ddd;")

        top_btns = QHBoxLayout()
        top_btns.addWidget(self.btn_open_a)
        top_btns.addWidget(self.btn_open_b)
        top_btns.addStretch(1)
        top_btns.addWidget(self.btn_prev)
        top_btns.addWidget(self.btn_next)
        top_btns.addWidget(self.chk_diff)

        views = QHBoxLayout()
        views.addWidget(self.label_a)
        views.addWidget(self.label_b)
        views.addWidget(self.label_diff)

        ctrls = QHBoxLayout()
        ctrls.addWidget(self.spin_idx)
        ctrls.addWidget(self.slider)

        root = QVBoxLayout(self)
        root.addLayout(top_btns)
        root.addLayout(views)
        root.addLayout(ctrls)
        root.addWidget(self.info)

        self.btn_open_a.clicked.connect(self.open_a)
        self.btn_open_b.clicked.connect(self.open_b)
        self.btn_prev.clicked.connect(self.prev_frame)
        self.btn_next.clicked.connect(self.next_frame)
        self.spin_idx.valueChanged.connect(self.on_index_changed)
        self.slider.valueChanged.connect(self.on_slider_changed)

    def open_a(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频 A", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.webm)")
        if not path:
            return
        if self.reader_a:
            self.reader_a.close()
        self.reader_a = ExactVideoReader(path)
        self.update_range_and_refresh()

    def open_b(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频 B", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.webm)")
        if not path:
            return
        if self.reader_b:
            self.reader_b.close()
        self.reader_b = ExactVideoReader(path)
        self.update_range_and_refresh()

    def update_range_and_refresh(self):
        if not self.reader_a or not self.reader_b:
            return

        if self.reader_a.total_frames is None or self.reader_b.total_frames is None:
            # 若容器未给出总帧数，给一个较大上限，读取失败时会提示
            self.max_index = 200000
        else:
            self.max_index = max(0, min(self.reader_a.total_frames, self.reader_b.total_frames) - 1)

        self.spin_idx.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin_idx.setRange(0, self.max_index)
        self.slider.setRange(0, self.max_index)
        self.spin_idx.setValue(0)
        self.slider.setValue(0)
        self.spin_idx.blockSignals(False)
        self.slider.blockSignals(False)

        self.refresh_frame(0)

    def on_index_changed(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.refresh_frame(v)

    def on_slider_changed(self, v):
        self.spin_idx.blockSignals(True)
        self.spin_idx.setValue(v)
        self.spin_idx.blockSignals(False)
        self.refresh_frame(v)

    def prev_frame(self):
        v = max(0, self.spin_idx.value() - 1)
        self.spin_idx.setValue(v)

    def next_frame(self):
        v = min(self.max_index, self.spin_idx.value() + 1)
        self.spin_idx.setValue(v)

    def refresh_frame(self, idx):
        if not self.reader_a or not self.reader_b:
            return

        frame_a = self.reader_a.get_frame(idx)
        frame_b = self.reader_b.get_frame(idx)

        if frame_a is None or frame_b is None:
            QMessageBox.warning(self, "读取失败", f"无法读取第 {idx} 帧（可能超过视频末尾）")
            return

        self.label_a.setPixmap(bgr_to_qpixmap(frame_a))
        self.label_b.setPixmap(bgr_to_qpixmap(frame_b))

        if self.chk_diff.isChecked():
            h = min(frame_a.shape[0], frame_b.shape[0])
            w = min(frame_a.shape[1], frame_b.shape[1])
            a = frame_a[:h, :w]
            b = frame_b[:h, :w]
            diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)
            self.label_diff.setPixmap(bgr_to_qpixmap(diff))
        else:
            self.label_diff.setText("差异图已关闭")
            self.label_diff.setPixmap(QPixmap())

        self.info.setText(
            f"当前帧号: {idx} | A尺寸: {frame_a.shape[1]}x{frame_a.shape[0]} | B尺寸: {frame_b.shape[1]}x{frame_b.shape[0]}"
        )

    def closeEvent(self, event):
        if self.reader_a:
            self.reader_a.close()
        if self.reader_b:
            self.reader_b.close()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = CompareWindow()
    w.show()
    sys.exit(app.exec())
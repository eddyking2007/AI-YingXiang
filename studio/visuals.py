"""Native Qt widgets used for local monitoring."""

from __future__ import annotations
from math import cos, sin, pi
import cv2
from PySide6.QtCore import Qt, QRectF, QPointF, QSize
from PySide6.QtGui import (
    QColor,
    QBrush,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget, QLabel, QPushButton, QComboBox, QSizePolicy

MINT = "#76edcd"
MUTED = "#99a7b8"
WHITE = "#f1f5fa"


def brand(n=96):
    pix = QPixmap(n, n)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(n / 96, n / 96)
    path = QPainterPath()
    path.addRoundedRect(QRectF(1, 1, 94, 94), 24, 24)
    g = QLinearGradient(0, 0, 82, 92)
    g.setColorAt(0, QColor("#9efde0"))
    g.setColorAt(1, QColor("#4ac6b3"))
    p.fillPath(path, g)
    p.setPen(QPen(QColor("#0b3436"), 8, Qt.SolidLine, Qt.RoundCap))
    for i, h in enumerate([7, 17, 23, 14, 6]):
        x = 22 + 13 * i
        y = 48 + [-1, 2, -4, 3, -1][i]
        p.drawLine(QPointF(x, y - h), QPointF(x, y + h))
    p.end()
    return pix


def label(text="", kind="body", wrap=False):
    obj = QLabel(text)
    obj.setObjectName(kind)
    obj.setWordWrap(wrap)
    obj.setTextFormat(Qt.PlainText)
    obj.setTextInteractionFlags(Qt.NoTextInteraction)
    return obj


class StatusLabel(QLabel):
    """Leave room for the frame dimensions, even during long status messages."""

    def __init__(self, text):
        super().__init__()
        self.setObjectName("dim")
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        self.setToolTip(text)
        super().setText(self.fontMetrics().elidedText(text, Qt.ElideRight, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.toolTip())


def button(text, slot, kind="regular", height=40):
    w = QPushButton(text)
    w.setObjectName(kind)
    w.setMinimumHeight(height)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(slot)
    return w


class Picker(QComboBox):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#96a9b6"), 1.6, Qt.SolidLine, Qt.RoundCap))
        x, y = self.width() - 20, self.height() / 2
        p.drawLine(QPointF(x - 4, y - 2), QPointF(x, y + 2))
        p.drawLine(QPointF(x, y + 2), QPointF(x + 4, y - 2))


class Meter(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(86)
        self.setFixedHeight(27)
        self.db = -120

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        count = max(8, self.width() // 7)
        for i in range(count):
            on = i / count < (self.db + 58) / 58
            p.setBrush(QColor((MINT if i < count * 0.85 else "#ffe5a2") if on else "#33404e"))
            p.drawRoundedRect(QRectF(i * 7, 6, 4, 15), 1.8, 1.8)


class Screen(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(405, 256)
        self.source = None
        self.frame = QImage()
        self.idle = None
        self.title = "本地预览"
        self.note = "选择一张照片，开始预览换脸效果"
        self.setAccessibleName("画面预览")

    def show_frame(self, arr):
        # VideoSession publishes immutable finished frames. Keep the original
        # for window resizes and never resample from an earlier preview.
        self.source = arr
        self.frame = QImage()
        self.update()

    def _draw_frame(self, painter):
        # Fit in physical pixels so fractional scaling and odd widget sizes
        # don't add a second half-pixel blur on Retina / Windows HiDPI.
        dpr = self.devicePixelRatioF()
        area = QSize(round(self.width() * dpr), round(self.height() * dpr))
        h, w = self.source.shape[:2]
        size = QSize(w, h).scaled(area, Qt.KeepAspectRatio)
        if self.frame.size() != size:
            pixels = self.source
            if size != QSize(w, h):
                method = cv2.INTER_AREA if size.width() < w else cv2.INTER_CUBIC
                pixels = cv2.resize(pixels, size.toTuple(), interpolation=method)
            self.frame = QImage(pixels.data, size.width(), size.height(), int(pixels.strides[0]),
                                QImage.Format_BGR888).copy()
        x = (area.width() - size.width()) // 2
        y = (area.height() - size.height()) // 2
        painter.drawImage(QRectF(x / dpr, y / dpr, size.width() / dpr, size.height() / dpr), self.frame)

    def _paint_art(self):
        w, h = self.width(), self.height()
        pm = QPixmap(w, h)
        pm.fill(QColor("#10151e"))
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        cx, cy = w * 0.5, h * 0.42
        k = min(1.18, h / 376, w / 520)
        p.translate(cx, cy)
        p.scale(k, k)
        g = QRadialGradient(0, 0, 241)
        g.setColorAt(0, QColor("#19363e"))
        g.setColorAt(0.53, QColor("#13232e"))
        g.setColorAt(1, QColor("#10151e"))
        p.fillRect(QRectF(-w / k, -h / k, 2 * w / k, 2 * h / k), g)
        p.setPen(QColor("#2a3a46"))
        for x in range(-16, 17):
            for y in range(-14, 15):
                if abs(x) > 5 or abs(y) > 4:
                    p.drawPoint(QPointF(x * 25, y * 25))
        for i in range(28):
            t = i / 27
            path = QPainterPath()
            for j in range(221):
                a = j * 2 * pi / 220
                r = (86 - 45 * t) * (1 + 0.115 * cos(3 * a + 3.4 * t) + 0.09 * sin(2 * a + 4 * t))
                xx = r * cos(a)
                yy = r * sin(a)
                if j:
                    path.lineTo(xx, yy)
                else:
                    path.moveTo(xx, yy)
            hue = QLinearGradient(-70, -75, 48, 70)
            hue.setColorAt(0, QColor(112, 255, 213, 80 + int(t * 85)))
            hue.setColorAt(0.6, QColor(95, 211, 217, 190 - int(t * 100)))
            hue.setColorAt(1, QColor(106, 143, 255, 130))
            p.setPen(QPen(QBrush(hue), 1.05))
            p.drawPath(path)
        p.setPen(QPen(QColor("#b6fcef"), 4, Qt.SolidLine, Qt.RoundCap))
        for i, m in enumerate((5, 10, 18, 9, 5)):
            x = (i - 2) * 8
            p.drawLine(QPointF(x, -m), QPointF(x, m))
        p.end()
        return pm

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 14, 14)
        p.setClipPath(path)
        if self.source is not None:
            p.fillRect(self.rect(), QColor("#080c10"))
            self._draw_frame(p)
        else:
            if self.idle is None or self.idle.size() != self.size():
                self.idle = self._paint_art()
            p.drawPixmap(0, 0, self.idle)
            y = self.height() * 0.42 + 99 * min(1.18, self.height() / 376, self.width() / 520)
            f = p.font()
            for text, size, color, dy in [(self.title, 19, WHITE, 0), (self.note, 13, MUTED, 31)]:
                f.setPixelSize(size)
                f.setWeight(QFont.DemiBold if not dy else QFont.Normal)
                p.setFont(f)
                p.setPen(QColor(color))
                p.drawText(QRectF(0, y + dy, self.width(), 26), Qt.AlignCenter, text)
        p.setPen(QPen(QColor("#28333e"), 1))
        p.drawPath(path)


STYLE = """
QWidget { color:#ecf1f8; font-size:14px; }
QWidget#window, QDialog { background:#0c1016; }
QFrame#panel { background:#151b24; border:1px solid #242e3b; border-radius:18px; }
QFrame#tabs { background:#0d131b; border:1px solid #27323e; border-radius:11px; }
QFrame#line { background:#293442; max-height:1px; min-height:1px; }
QLabel { background:transparent; border:0; }
QLabel#main { font-size:23px; font-weight:700; }
QLabel#title { font-size:17px; font-weight:600; }
QLabel#key { font-size:13px; color:#bdc9d8; font-weight:500; }
QLabel#body { font-size:14px; }
QLabel#dim { color:#9eafc3; font-size:13px; }
QLabel#value { color:#77e6c9; font-size:13px; font-weight:600; }
QLabel#small { color:#a3b4c7; font-size:13px; }
QLabel#badge { background:#193330; color:#8be6cd; font-size:12px; border-radius:10px; padding:5px 10px; }
QLabel#warning { font-size:13px; color:#ffcd90; }
QPushButton { background:#232e3c; border:1px solid #344154; border-radius:9px; padding:0 13px; font-weight:500; }
QPushButton:hover { background:#303f52; }
QPushButton:pressed { background:#3a4e65; }
QPushButton#primary { background:#7ae7c9; color:#092921; border:1px solid #7ae7c9; font-weight:600; }
QPushButton#primary:hover { background:#a3f4dd; }
QPushButton#active { background:#163d37; border:1px solid #498c7d; color:#96fae1; }
QPushButton#quiet { background:transparent; color:#acbdd0; border:1px solid #2d3847; }
QPushButton#quiet:hover { background:#212c39; color:white; }
QPushButton#link { background:transparent; color:#7ce5ca; padding:0; border:none; font-size:13px; }
QPushButton#link:hover {color:#c7ffec;}
QPushButton#tab { background:transparent; border:none; color:#92a3b7; border-radius:7px; }
QPushButton#tab:checked { background:#25303d; color:#f6f8fb; font-weight:600; }
QPushButton#tab:hover {color:white;}
QPushButton#photo { border:1px dashed #486173; border-radius:12px; background:#111922; color:#a6f2df; }
QPushButton#photo:hover { background:#15292e; border:1px dashed #7ae7c9; }
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#link:disabled { color:#67778b; background:#171f29; border-color:#253141; }
QPushButton:focus,QComboBox:focus,QPushButton#tab:focus,QPushButton#link:focus,QPushButton#quiet:focus,QPushButton#photo:focus {border:2px solid #89e1cb;}
QPushButton#primary:focus {border:2px solid #ffffff;}
QCheckBox:focus {color:#ffffff; background:#243342; border-radius:3px;}
QSlider::groove:horizontal:focus {background:#76b4a9;}
QComboBox { background:#0f151d; border:1px solid #2c394a; border-radius:8px; padding:0 10px; }
QComboBox:disabled {color:#7d8b9a;}
QComboBox::drop-down { border:none; width:25px; }
QComboBox::down-arrow {image:none; width:0; height:0;}
QComboBox QAbstractItemView { background:#1c2634; color:#ecf1f8; border:1px solid #3a485e; outline:none; selection-background-color:#345660; selection-color:white; padding:4px;}
QComboBox QAbstractItemView::item {height:30px;}
QSlider::groove:horizontal { height:4px; border-radius:2px; background:#384454; }
QSlider::handle:horizontal { width:16px; margin:-6px 0; background:#83ebcf; border-radius:8px; }
QCheckBox { font-size:13px; color:#b3c3d1; spacing:8px; }
QCheckBox::indicator { width:14px; height:14px; background:#0f151d; border:1px solid #425267; border-radius:5px; }
QCheckBox::indicator:checked { background:#74e8c7; border:3px solid #367567; width:10px; height:10px; }
QToolTip { background:#192532; color:#e3ebf5; border:1px solid #3a4655; padding:6px; }
QMessageBox {background:#171f29;}
"""

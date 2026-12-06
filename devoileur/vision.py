"""Vision : détection ArUco, angle de la roue, caméra synthétique.

Principe
--------
La caméra voit la roue de face. Un marqueur ArUco (dictionnaire 4x4_50,
ID 0) est collé sur le rayon n°01. Connaissant le centre du moyeu dans
l'image et l'aplatissement de l'ellipse (roue légèrement de biais), l'angle
monde du marqueur vaut ``atan2(-(y − cy) / k, x − cx)``.

Quand le marqueur est masqué (fourche du banc, main de l'opérateur…),
l'angle sera extrapolé en comptant les rayons qui défilent : c'est l'objet
de la phase « Rotation » (comptage des rayons). Dans la maquette, l'angle
réel du simulateur sert de repli.

:class:`SyntheticCamera` dessine une image de banc crédible contenant un vrai
marqueur ArUco, que :class:`ArucoTracker` détecte réellement avec OpenCV :
la chaîne vision est donc déjà exercée de bout en bout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (QBrush, QColor, QConicalGradient, QImage, QLinearGradient,
                         QPainter, QPen, QRadialGradient)

try:
    import cv2
except ImportError:  # la maquette reste utilisable sans OpenCV
    cv2 = None

MARKER_ID = 0


@dataclass
class CameraCalibration:
    """Position de la roue dans l'image (sera réglée par l'opérateur)."""

    cx: float
    cy: float
    rim_radius_px: float
    squash: float = 1.0   # rapport petit axe / grand axe de l'ellipse de la jante

    def angle_of(self, x: float, y: float) -> float:
        """Angle monde (°) d'un point de l'image."""
        return math.degrees(math.atan2(-(y - self.cy) / self.squash, x - self.cx)) % 360.0

    def point_at(self, angle_deg: float, radius_px: float) -> tuple[float, float]:
        a = math.radians(angle_deg)
        return (self.cx + radius_px * math.cos(a),
                self.cy - radius_px * math.sin(a) * self.squash)


# --- OpenCV / Qt ----------------------------------------------------------------
def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def aruco_marker_image(marker_id: int, size_px: int) -> QImage:
    """Image Qt d'un marqueur ArUco (damier de secours sans OpenCV)."""
    if cv2 is not None:
        arr = cv2.aruco.generateImageMarker(_dictionary(), marker_id, size_px)
    else:
        cells = np.indices((6, 6)).sum(axis=0) % 2
        cells[0, :] = cells[-1, :] = cells[:, 0] = cells[:, -1] = 0
        arr = np.kron(cells * 255, np.ones((size_px // 6, size_px // 6))).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape
    return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()


def qimage_to_gray(img: QImage) -> np.ndarray:
    """Convertit une QImage en tableau NumPy niveaux de gris (copie)."""
    g = img.convertToFormat(QImage.Format_Grayscale8)
    w, h, bpl = g.width(), g.height(), g.bytesPerLine()
    ptr = g.constBits()
    ptr.setsize(h * bpl)
    return np.frombuffer(ptr, np.uint8).reshape(h, bpl)[:, :w].copy()


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class ArucoTracker:
    """Détecteur de marqueurs ArUco (OpenCV ≥ 4.7)."""

    def __init__(self):
        self._detector = None
        if cv2 is not None:
            params = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(_dictionary(), params)

    @property
    def available(self) -> bool:
        return self._detector is not None

    def detect(self, gray: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Liste de (id, coins 4×2 en pixels)."""
        if self._detector is None:
            return []
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return []
        return [(int(i), c.reshape(4, 2)) for i, c in zip(ids.flatten(), corners)]


class CameraSource:
    """Webcam réelle (``--camera N``)."""

    def __init__(self, index: int):
        if cv2 is None:
            raise RuntimeError("OpenCV n'est pas installé")
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


# --- Caméra synthétique -------------------------------------------------------------
class SyntheticCamera:
    """Dessine une vue webcam plausible du banc de dévoilage."""

    W, H = 640, 480

    def __init__(self, n_spokes: int, sensor_angle_deg: float):
        self.n_spokes = n_spokes
        self.sensor_angle = sensor_angle_deg
        self.calib = CameraCalibration(cx=322, cy=246, rim_radius_px=176, squash=0.93)
        self._marker = aruco_marker_image(MARKER_ID, 60)
        self._background = self._make_background()
        self._vignette = self._make_vignette()

    def _make_background(self) -> QImage:
        img = QImage(self.W, self.H, QImage.Format_RGB32)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, 0, self.H)
        g.setColorAt(0, QColor(46, 49, 55))
        g.setColorAt(0.72, QColor(30, 32, 36))
        g.setColorAt(0.73, QColor(52, 46, 40))   # établi en bois
        g.setColorAt(1, QColor(36, 31, 27))
        p.fillRect(img.rect(), g)
        spot = QRadialGradient(470, 90, 320)
        spot.setColorAt(0, QColor(255, 244, 220, 38))
        spot.setColorAt(1, QColor(255, 244, 220, 0))
        p.fillRect(img.rect(), spot)
        # pied du banc : deux bras qui montent jusqu'à l'axe
        cx, cy = self.calib.cx, self.calib.cy
        for dx in (-1, 1):
            arm = QLinearGradient(cx + dx * 70, 0, cx + dx * 90, 0)
            arm.setColorAt(0, QColor(70, 74, 82))
            arm.setColorAt(1, QColor(38, 40, 46))
            p.setPen(Qt.NoPen)
            p.setBrush(arm)
            p.drawPolygon(QPointF(cx + dx * 12, cy - 6), QPointF(cx + dx * 22, cy - 6),
                          QPointF(cx + dx * 120, self.H), QPointF(cx + dx * 92, self.H))
        p.setBrush(QColor(28, 29, 33))
        p.drawRoundedRect(QRectF(cx - 170, self.H - 26, 340, 30), 6, 6)
        p.end()
        # grain de capteur
        noise = np.random.default_rng(1).normal(0, 4.5, (self.H, self.W))
        ptr = img.bits()
        ptr.setsize(img.byteCount())
        px = np.frombuffer(ptr, np.uint8).reshape(self.H, self.W, 4)
        for c in range(3):
            px[:, :, c] = np.clip(px[:, :, c] + noise, 0, 255).astype(np.uint8)
        return img

    def _make_vignette(self) -> QImage:
        img = QImage(self.W, self.H, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        g = QRadialGradient(self.W / 2, self.H / 2, self.W * 0.62)
        g.setColorAt(0.55, QColor(0, 0, 0, 0))
        g.setColorAt(1, QColor(0, 0, 0, 150))
        p.fillRect(img.rect(), g)
        p.end()
        return img

    def render(self, rot_deg: float) -> QImage:
        """Image de la roue tournée de ``rot_deg`` (angle monde du rayon 01)."""
        c = self.calib
        r = c.rim_radius_px
        img = self._background.copy()
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(c.cx, c.cy)
        p.scale(1.0, c.squash)
        p.setBrush(Qt.NoBrush)

        # pneu
        p.setPen(QPen(QColor(17, 17, 19), 30))
        p.drawEllipse(QPointF(0, 0), r + 21, r + 21)
        p.setPen(QPen(QColor(40, 40, 44), 1.5))
        p.drawEllipse(QPointF(0, 0), r + 34, r + 34)

        # rayons (croisés : décalage tangentiel au moyeu)
        for i in range(self.n_spokes):
            a = math.radians(rot_deg + i * 360.0 / self.n_spokes)
            ha = a + math.radians(16 if i % 2 else -16)
            col = QColor(176, 181, 190) if i % 2 == 0 else QColor(138, 143, 151)
            p.setPen(QPen(col, 1.7))
            p.drawLine(QPointF(25 * math.cos(ha), -25 * math.sin(ha)),
                       QPointF((r - 6) * math.cos(a), -(r - 6) * math.sin(a)))

        # jante aluminium
        g = QConicalGradient(0, 0, 40)
        for t, v in ((0, 210), (0.18, 120), (0.35, 200), (0.55, 95), (0.75, 190), (1, 210)):
            g.setColorAt(t, QColor(v, v + 3, v + 8))
        p.setPen(QPen(QBrush(g), 13))
        p.drawEllipse(QPointF(0, 0), r, r)
        p.setPen(QPen(QColor(60, 62, 68), 1.2))
        p.drawEllipse(QPointF(0, 0), r - 7, r - 7)

        # moyeu
        hub = QRadialGradient(-8, -8, 40)
        hub.setColorAt(0, QColor(200, 204, 212))
        hub.setColorAt(1, QColor(70, 72, 80))
        p.setPen(QPen(QColor(40, 42, 48), 2))
        p.setBrush(hub)
        p.drawEllipse(QPointF(0, 0), 30, 30)
        p.setBrush(QColor(28, 29, 33))
        p.drawEllipse(QPointF(0, 0), 9, 9)

        # marqueur ArUco sur le rayon 01, orienté le long du rayon
        a = math.radians(rot_deg)
        rm = 0.58 * r
        p.save()
        p.translate(rm * math.cos(a), -rm * math.sin(a))
        p.rotate(90 - rot_deg)
        s = self._marker.width()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(245, 245, 240))
        p.drawRect(QRectF(-s / 2 - 9, -s / 2 - 9, s + 18, s + 18))
        p.drawImage(QRectF(-s / 2, -s / 2, s, s), self._marker)
        p.restore()

        # support des capteurs à cheval sur la jante
        p.save()
        p.rotate(-self.sensor_angle + 90)  # amène l'angle capteur à 12 h
        p.setPen(QPen(QColor(20, 26, 40), 1))
        p.setBrush(QColor(32, 52, 92))
        p.drawRoundedRect(QRectF(-20, -(r + 66), 40, 30), 4, 4)      # capteur de saut
        p.setBrush(QColor(38, 42, 52))
        p.drawRect(QRectF(-5, -(r + 40), 10, 32))                     # potence
        p.setBrush(QColor(32, 52, 92))
        p.drawRoundedRect(QRectF(-26, -(r + 14), 52, 12), 3, 3)       # capteurs latéraux
        p.setPen(Qt.NoPen)
        for x, y in ((0, -(r + 36)), (-15, -(r + 8)), (15, -(r + 8))):
            glow = QRadialGradient(x, y, 7)
            glow.setColorAt(0, QColor(220, 120, 255, 230))
            glow.setColorAt(1, QColor(220, 120, 255, 0))
            p.setBrush(glow)
            p.drawEllipse(QPointF(x, y), 7, 7)
        p.restore()

        p.resetTransform()
        p.drawImage(0, 0, self._vignette)
        p.end()
        return img

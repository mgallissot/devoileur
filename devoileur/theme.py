"""Palette, typographie et feuille de style Qt.

Thème sombre « atelier » : fond graphite, cartes légèrement surélevées,
une couleur par côté de la roue (bleu = gauche, ambre = droite) et une
couleur par action (vert = serrer, rose = desserrer). Ces conventions sont
utilisées partout (vue 3D, graphiques, liste d'actions) pour que l'opérateur
les assimile une fois pour toutes.
"""

from PyQt5.QtGui import QColor, QFont

# --- Couleurs -------------------------------------------------------------
BG = "#0b0d12"
SURFACE = "#12151d"
SURFACE_2 = "#181c26"
SURFACE_3 = "#232836"
BORDER = "#232937"
TEXT = "#e9edf5"
TEXT_DIM = "#8b94a8"
TEXT_FAINT = "#566074"

ACCENT = "#6ad7ff"      # repère, curseurs, éléments interactifs
LEFT = "#4f9dff"        # côté gauche de la roue
RIGHT = "#ffae42"       # côté droit de la roue
TIGHTEN = "#3fe0a0"     # serrer / OK
LOOSEN = "#ff6b8b"      # desserrer / erreur
WARN = "#ffd166"        # avertissement (vitesse...)
NEUTRAL_RIM = "#d5dbe7"  # jante sans écart
SLACK = "#a77bff"       # rayon trop mou
TAUT = "#ff7a45"        # rayon trop tendu

FONT_UI = "Segoe UI"
FONT_NUM = "Bahnschrift"  # chiffres lisibles de loin, présent sous Windows


def qc(hex_color: str, alpha: int = 255) -> QColor:
    """Couleur Qt depuis un code hexadécimal, avec transparence optionnelle."""
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def lerp_color(a: QColor, b: QColor, t: float) -> QColor:
    """Interpolation linéaire entre deux couleurs (t dans [0, 1])."""
    t = max(0.0, min(1.0, t))
    return QColor(
        int(a.red() + (b.red() - a.red()) * t),
        int(a.green() + (b.green() - a.green()) * t),
        int(a.blue() + (b.blue() - a.blue()) * t),
        int(a.alpha() + (b.alpha() - a.alpha()) * t),
    )


_NEUTRAL = QColor(NEUTRAL_RIM)
_LEFT = QColor(LEFT)
_RIGHT = QColor(RIGHT)


def diverging(value: float, vmax: float) -> QColor:
    """Couleur divergente pour un écart latéral : bleu (gauche) ↔ blanc ↔ ambre (droite)."""
    if vmax <= 0:
        return QColor(_NEUTRAL)
    t = max(-1.0, min(1.0, value / vmax))
    # légère courbe pour que les petits écarts soient déjà visibles
    s = abs(t) ** 0.7
    return lerp_color(_NEUTRAL, _LEFT if t < 0 else _RIGHT, s)


def font(size: float, weight: int = QFont.Normal, family: str = FONT_UI,
         spacing: float = 0.0) -> QFont:
    """Police en pixels (indépendante du DPI), avec interlettrage optionnel."""
    f = QFont(family)
    f.setPixelSize(int(round(size)))
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


def num_font(size: float, weight: int = QFont.DemiBold) -> QFont:
    """Police des valeurs numériques."""
    return font(size, weight, FONT_NUM)


def fr(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Formate un nombre à la française (virgule décimale, vrai signe moins)."""
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(value).replace(".", ",").replace("-", "−")


STYLESHEET = f"""
QMainWindow, QWidget#Root {{ background: {BG}; }}
QWidget {{ color: {TEXT}; }}
QLabel {{ background: transparent; }}
QFrame#Card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
}}
QFrame#Banner {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #13202b, stop:0.55 {SURFACE}, stop:1 {SURFACE});
    border: 1px solid #1f3443;
    border-radius: 18px;
}}
QPushButton {{ outline: none; }}
QPushButton#Primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #7fe0ff, stop:1 #45b8f0);
    color: #04131c; border: none; border-radius: 11px;
    padding: 11px 20px; font-weight: 600; font-size: 14px;
}}
QPushButton#Primary:hover {{ background: #9be8ff; }}
QPushButton#Primary:disabled {{ background: {SURFACE_3}; color: {TEXT_FAINT}; }}
QPushButton#Ghost {{
    background: transparent; color: {TEXT_DIM};
    border: 1px solid {BORDER}; border-radius: 11px; padding: 10px 16px;
}}
QPushButton#Ghost:hover {{ color: {TEXT}; border-color: {ACCENT}; }}
QPushButton#Seg {{
    background: {SURFACE_2}; color: {TEXT_DIM}; border: 1px solid {BORDER};
    padding: 3px 9px; border-radius: 7px; font-size: 11px; font-weight: 600;
}}
QPushButton#Seg:checked {{ background: #16323f; color: {ACCENT}; border-color: #275a70; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {SURFACE_3}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QToolTip {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
"""


def tension_color(dev: float, tol: float, alpha: int = 230) -> QColor:
    """Couleur d'un écart de tension : gris dans la tolérance, violet (mou) ↔ orange (tendu)."""
    t = min(abs(dev) / (2 * tol), 1.0) if tol > 0 else 1.0
    base = QColor("#8f9ab0")
    c = lerp_color(base, QColor(TAUT if dev > 0 else SLACK), t ** 0.8)
    c.setAlpha(alpha)
    return c

"""Liste des corrections rayon par rayon."""

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from .. import theme
from ..solver import SpokeAction


class ActionRow(QWidget):
    """Une ligne : n° de rayon (couleur du côté), verbe, quantité, jauge en 1/8."""

    def __init__(self, action: SpokeAction, parent=None):
        super().__init__(parent)
        self.a = action
        self.state = "pending"   # pending | current | done
        self.setFixedHeight(68)

    def set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 2, -1, -2)
        a = self.a
        act = QColor(theme.TIGHTEN if a.tighten else theme.LOOSEN)
        side = QColor(theme.LEFT if a.side < 0 else theme.RIGHT)
        done = self.state == "done"
        current = self.state == "current"

        bg = QColor(theme.SURFACE_2)
        if current:
            bg = QColor(act)
            bg.setAlpha(28)
        p.setPen(QPen(act if current else QColor(theme.BORDER), 1.3 if current else 1))
        p.setBrush(bg)
        p.drawRoundedRect(r, 11, 11)

        # pastille n° rayon
        c = QPointF(r.left() + 25, r.top() + 23)
        p.setPen(Qt.NoPen)
        fill = QColor(side)
        fill.setAlpha(45 if not done else 20)
        p.setBrush(fill)
        p.drawEllipse(c, 16, 16)
        p.setPen(QColor(theme.TEXT_FAINT) if done else side)
        p.setFont(theme.num_font(14))
        p.drawText(QRectF(c.x() - 16, c.y() - 16, 32, 32), Qt.AlignCenter, a.label or f"{a.spoke + 1:02d}")

        # verbe + côté
        x = r.left() + 52
        p.setFont(theme.font(14, QFont.DemiBold))
        p.setPen(QColor(theme.TEXT_FAINT) if done else act)
        verb = ("✓ " if done else "") + a.verb
        p.drawText(QRectF(x, r.top() + 6, 140, 20), Qt.AlignLeft | Qt.AlignVCenter, verb)
        if a.tension is not None:          # tension du rayon : avant → prévue après
            vx = x + p.fontMetrics().horizontalAdvance(verb) + 10
            txt = f"{a.tension * 100:+.0f}" +                 (f"→{a.tension_after * 100:+.0f}" if a.tension_after is not None else "") + " %"
            p.setFont(theme.font(11, QFont.DemiBold))
            p.setPen(QColor(theme.TEXT_FAINT) if done else
                     theme.tension_color(a.tension, 0.15, 255))
            p.drawText(QRectF(vx, r.top() + 6, r.right() - 150 - vx, 20),
                       Qt.AlignLeft | Qt.AlignVCenter, txt)
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT_FAINT))
        sub = f"côté {a.side_name}" + (f"  ·  {a.group}" if a.group else "") + \
            ("  ·  en cours" if current else "")
        if a.tension is not None:
            sub += "  ·  tension avant→après"
        p.drawText(QRectF(x, r.top() + 26, r.width() - x - 150, 16), Qt.AlignLeft | Qt.AlignVCenter, sub)
        p.setFont(theme.font(11, QFont.DemiBold))
        p.setPen(QColor(theme.TEXT_FAINT) if done else QColor(theme.TEXT_DIM))
        p.drawText(QRectF(x, r.top() + 44, r.right() - x - 8, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   a.effect)

        # quantité
        p.setFont(theme.num_font(16))
        p.setPen(QColor(theme.TEXT_FAINT) if done else QColor(theme.TEXT))
        p.drawText(QRectF(r.right() - 150, r.top(), 82, 46), Qt.AlignRight | Qt.AlignVCenter,
                   a.amount)

        # jauge en huitièmes (8 pastilles = 1 tour)
        eighths = int(round(abs(a.turns) * 8))
        for k in range(8):
            px = r.right() - 58 + (k % 4) * 11
            py = r.top() + 23 - 6 + (k // 4) * 11
            on = k < eighths
            col = QColor(act if on else theme.SURFACE_3)
            if done and on:
                col = QColor(theme.TEXT_FAINT)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(px, py, 8, 8), 2, 2)


class ActionsList(QScrollArea):
    """Liste défilante des actions, avec état vide explicite."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._inner = QWidget()
        self._lay = QVBoxLayout(self._inner)
        self._lay.setContentsMargins(0, 0, 4, 0)
        self._lay.setSpacing(6)
        self.setWidget(self._inner)
        self.rows: list[ActionRow] = []
        self._empty = QLabel()
        self._empty.setAlignment(Qt.AlignCenter)
        self._empty.setWordWrap(True)
        self._empty.setStyleSheet(f"color: {theme.TEXT_FAINT}; padding: 24px;")
        self._lay.addWidget(self._empty)
        self._lay.addStretch(1)
        self.set_actions([], "La liste des rayons à corriger apparaîtra\naprès la cartographie.")

    def set_actions(self, actions: list[SpokeAction], empty_text: str = "") -> None:
        for row in self.rows:
            row.deleteLater()
        self.rows = []
        for a in actions:
            row = ActionRow(a)
            self._lay.insertWidget(self._lay.count() - 1, row)
            self.rows.append(row)
        self._empty.setVisible(not actions)
        self._empty.setText(empty_text)

    def set_progress(self, done: set[int], current: int | None) -> None:
        for row in self.rows:
            if row.a.spoke in done:
                row.set_state("done")
            elif row.a.spoke == current:
                row.set_state("current")
                self.ensureWidgetVisible(row, 0, 60)
            else:
                row.set_state("pending")

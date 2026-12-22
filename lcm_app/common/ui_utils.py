from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication


def show_info(label, text: str, duration_ms: int = 4000, color: str = "green") -> None:
    """Set a temporary info message on a QLabel."""
    if label is None:
        return
    label.setStyleSheet(f"color: {color};")
    label.setText(text)
    QTimer.singleShot(duration_ms, label.clear)


def place_on_primary(widget, x: int, y: int, width: int, height: int) -> None:
    """setGeometry with x and y counted from the primary screen's corner, so windows open on the primary screen."""
    origin = QApplication.primaryScreen().geometry().topLeft()
    widget.setGeometry(origin.x() + x, origin.y() + y, width, height)

"""Colours, palette and style sheet: monochrome like the brand, with colour only where it carries meaning."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

INK = "#141414"
PAPER = "#F2F1EC"

DARK = {
    "window": "#17181A", "base": "#1E1F22", "alt": "#242528", "panel": "#202124", "text": "#E9E8E3",
    "muted": "#9A9A96", "border": "#34363A", "accent": "#C9C6BC", "button": "#2A2C30", "highlight": "#5B6B66",
}
LIGHT = {
    "window": "#F4F3EF", "base": "#FFFFFF", "alt": "#F7F6F2", "panel": "#ECEAE4", "text": "#1A1A1A",
    "muted": "#66655F", "border": "#CFCCC3", "accent": "#3A3A38", "button": "#E6E4DD", "highlight": "#9FB3AC",
}

BOARD = {"light": "#E6E2D9", "dark": "#9DA39A", "last": "#D8C66A", "select": "#7FA88F", "check": "#D2524A",
         "hint": "#2B2B2B", "arrow": "#2F7D6B", "arrow2": "#8C6BB1"}

# Classification colours (shared by the move list, the report and the board badges)
CLASS_COLORS = {
    "Brilliant": "#1FA39A", "Best": "#5C9E3A", "Excellent": "#7FB05A", "Good": "#8FA28A", "Book": "#A88865",
    "Inaccuracy": "#D9B32B", "Mistake": "#E0812F", "Blunder": "#D2453C", "Forced": "#8C8C8C",
}
CLASS_SYMBOLS = {"Brilliant": "!!", "Best": "★", "Excellent": "!", "Good": "✓", "Book": "Bk", "Inaccuracy": "?!",
                 "Mistake": "?", "Blunder": "??", "Forced": "□"}
KIND_LABELS = {"engine": "Engine line", "proven": "Verified on the board", "heuristic": "Heuristic (not a proof)"}


def apply(app: QApplication, mode: str = "dark") -> dict:
    c = DARK if mode == "dark" else LIGHT
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["window"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["base"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["alt"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["button"]))
    pal.setColor(QPalette.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.Highlight, QColor(c["highlight"]))
    pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ToolTipBase, QColor(c["panel"]))
    pal.setColor(QPalette.ToolTipText, QColor(c["text"]))
    pal.setColor(QPalette.PlaceholderText, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(c["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QWidget {{ font-size: 10pt; }}
        QListWidget#nav {{ background: {c['panel']}; border: none; padding-top: 6px; outline: 0; }}
        QListWidget#nav::item {{ padding: 9px 14px; border-left: 3px solid transparent; }}
        QListWidget#nav::item:selected {{ background: {c['alt']}; color: {c['text']}; border-left: 3px solid {c['accent']}; }}
        QGroupBox {{ border: 1px solid {c['border']}; border-radius: 6px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {c['muted']}; }}
        QPushButton {{ padding: 5px 12px; border: 1px solid {c['border']}; border-radius: 4px; background: {c['button']}; }}
        QPushButton:hover {{ border-color: {c['accent']}; }}
        QPushButton:disabled {{ color: {c['muted']}; }}
        QPushButton#primary {{ background: {c['accent']}; color: {c['window']}; font-weight: bold; }}
        QPushButton#danger {{ border-color: #B4463E; }}
        QLabel#title {{ font-size: 15pt; font-weight: 600; }}
        QLabel#muted, QLabel[muted="true"] {{ color: {c['muted']}; }}
        QLabel#big {{ font-size: 20pt; font-weight: 600; }}
        QTableView, QTableWidget, QListWidget, QPlainTextEdit, QTextBrowser {{ border: 1px solid {c['border']}; }}
        QHeaderView::section {{ background: {c['panel']}; padding: 4px; border: none; border-right: 1px solid {c['border']}; }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: 3px; text-align: center; height: 16px; }}
        QProgressBar::chunk {{ background: {c['highlight']}; }}
    """)
    return c

"""
app_desktop.py: desktop window for the DCA1 vessel segmentation models (PySide6 = Qt 6).

Run:   python app_desktop.py                       (starts with no models: add them in the app)
       python app_desktop.py PATH [PATH ...]       (any checkpoint files, run zips or folders)
Models can also be added and removed at any time in the "Models" tab.

All the real work (models, prediction, metrics, plots) is in vessel_core.py.
This file only builds the window and shows what the core returns.

Layout
    top bar   : open / paste image, open / paste GT mask, threshold, TTA
    tab 0     : Models                add / remove checkpoints from any folder
    tab 1     : Segment               one model, one image
    tab 2     : Compare on this image several models, same image
    tab 3     : Test-set results      the saved results next to each checkpoint (CSV / JSON files)

Drag and drop / paste (anywhere in the window)
    an image file          -> the input image (its *_gt mask is found next to it, as with "Open image")
    a *_gt / *_mask image  -> the ground-truth mask (if an image is open), or drop any image on the GT controls
    .pth/.pt/.zip, folder  -> added to the models
    Ctrl+V                 -> paste an image (screenshot, copied image or copied file) as the input
    Ctrl+Shift+V           -> paste it as the ground-truth mask
"""

import io
import os
import re
import sys
import argparse

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QBuffer, QByteArray, QIODevice, QTimer, QSize, QEvent, Signal
from PySide6.QtGui import QImage, QPixmap, QColor, QFont, QPalette, QKeySequence, QShortcut, QTransform
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QGroupBox, QLabel, QPushButton,
    QComboBox, QCheckBox, QSlider, QTableWidget, QTableWidgetItem, QHeaderView,
    QHBoxLayout, QVBoxLayout, QGridLayout, QFileDialog, QMessageBox, QScrollArea, QSplitter,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QProgressDialog,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

import vessel_core as core


PANEL = 260          # size (px) of each image on screen
ACCENT = "#2f6fde"
TEXT = "#1f2633"     # all text is dark: the window is light even when the system is in dark mode

IMAGE_EXTS = tuple(e.lstrip("*") for e in core.IMAGE_TYPES.split())          # (".pgm", ".png", ...)
MODEL_EXTS = (".pth", ".pt", ".ckpt", ".bin", ".zip")
GT_NAME = re.compile(r"[_\-. ](gt|mask|label|manual)\d*$", re.IGNORECASE)    # 12_gt.pgm, 12_mask.png, ...

STYLE = f"""
QMainWindow {{ background: #f5f6fa; }}
QWidget {{ color: {TEXT}; }}
QGroupBox {{
    background: white; border: 1px solid #dfe3eb; border-radius: 8px;
    margin-top: 12px; padding: 10px 8px 8px 8px; font-weight: 600; color: #34405a;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QPushButton {{
    background: {ACCENT}; color: white; border: none; border-radius: 6px;
    padding: 6px 14px; font-weight: 600;
}}
QPushButton:hover {{ background: #255bc0; }}
QPushButton:disabled {{ background: #b4c3e0; }}
QPushButton#light {{ background: #e9edf5; color: #34405a; }}
QPushButton#light:hover {{ background: #dce2ee; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ padding: 8px 18px; color: #5b6578; background: transparent; border: none; }}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QTableWidget {{
    background: white; alternate-background-color: #f4f6fb; color: {TEXT};
    border: 1px solid #dfe3eb; border-radius: 6px; gridline-color: #eef0f5;
    selection-background-color: #c9dafc; selection-color: {TEXT};
}}
QTableCornerButton::section {{ background: #eef1f7; border: none; }}
QHeaderView::section {{ background: #eef1f7; border: none; padding: 5px; font-weight: 600; color: #34405a; }}
QComboBox QAbstractItemView {{ background: white; color: {TEXT};
    selection-background-color: #c9dafc; selection-color: {TEXT}; }}
QToolTip {{ background: #ffffe8; color: {TEXT}; border: 1px solid #c8ccd6; }}
QLabel#hint {{ color: #6b7487; }}
QLabel#imgtitle {{ color: #34405a; font-weight: 600; }}
"""


def light_palette():
    """The window is designed light. Qt (Fusion) follows the system's dark mode on Windows/macOS/GNOME and then
    draws white text, which on our white tables was invisible. So every colour role is set explicitly here."""
    p = QPalette()
    roles = {
        QPalette.Window: "#f5f6fa", QPalette.WindowText: TEXT, QPalette.Base: "#ffffff",
        QPalette.AlternateBase: "#f4f6fb", QPalette.Text: TEXT, QPalette.Button: "#e9edf5",
        QPalette.ButtonText: TEXT, QPalette.BrightText: "#ffffff", QPalette.ToolTipBase: "#ffffe8",
        QPalette.ToolTipText: TEXT, QPalette.PlaceholderText: "#8a93a6", QPalette.Highlight: "#c9dafc",
        QPalette.HighlightedText: TEXT, QPalette.Link: ACCENT, QPalette.Light: "#ffffff",
        QPalette.Midlight: "#eef0f5", QPalette.Mid: "#c8ccd6", QPalette.Dark: "#9aa2b1", QPalette.Shadow: "#5b6578",
    }
    for role, colour in roles.items():
        p.setColor(role, QColor(colour))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#9aa2b1"))
    return p


def apply_style(app):
    app.setStyle("Fusion")          # same look on Windows, macOS and Linux
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):                 # Qt >= 6.8: also tell Qt itself to stay light
        hints.setColorScheme(Qt.ColorScheme.Light)
    app.setPalette(light_palette())
    app.setStyleSheet(STYLE)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

PANEL_MIN, PANEL_MAX, PANEL_STEP = 120, 1200, 40     # range of the "Image size" control


def rgb_to_qimage(rgb):
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def to_pixmap(rgb, size=PANEL):
    """RGB uint8 numpy array -> QPixmap scaled to fit a size x size box. Enlarged images keep sharp pixels
    (no blur of thin vessels); reduced images are smoothed."""
    h, w, _ = rgb.shape
    mode = Qt.FastTransformation if size > max(h, w) else Qt.SmoothTransformation
    return QPixmap.fromImage(rgb_to_qimage(rgb)).scaled(size, size, Qt.KeepAspectRatio, mode)


class ImagePanel(QWidget):
    """A title above an image. Click: open it in the zoom window. Ctrl + mouse wheel: make all images bigger/smaller."""
    clicked = Signal(object)
    ctrl_wheel = Signal(int)

    def __init__(self, title="", size=PANEL):
        super().__init__()
        self.rgb, self.size = None, size
        self.title = QLabel(title); self.title.setObjectName("imgtitle")
        self.title.setAlignment(Qt.AlignCenter)
        self.image = QLabel(); self.image.setFixedSize(size, size)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet("background: #e9ecf2; border-radius: 6px; color: #8a93a6;")
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title); layout.addWidget(self.image)
        self.clear()

    def set_image(self, rgb, title=None):
        self.rgb = rgb
        self.image.setPixmap(to_pixmap(rgb, self.size))
        self.image.setCursor(Qt.PointingHandCursor)
        self.image.setToolTip("Click to zoom (opens a zoom window)")
        if title is not None:
            self.title.setText(title)

    def set_size(self, size):
        self.size = size
        self.image.setFixedSize(size, size)
        if self.rgb is not None:
            self.image.setPixmap(to_pixmap(self.rgb, size))

    def clear(self, text="no image"):
        self.rgb = None
        self.image.clear(); self.image.setText(text)
        self.image.unsetCursor(); self.image.setToolTip("")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rgb is not None \
                and self.image.geometry().contains(event.position().toPoint()):
            self.clicked.emit(self)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            self.ctrl_wheel.emit(event.angleDelta().y())
            event.accept()
        else:
            event.ignore()                   # normal wheel: let the page scroll


class CheckList(QWidget):
    """A scrollable list of models with tick boxes and All / None buttons (fits any number of models)."""
    changed = Signal()

    def __init__(self, empty_text):
        super().__init__()
        self.checks, self.empty_text = {}, empty_text
        self.inner = QWidget(); self.inner_layout = QVBoxLayout(self.inner)
        self.inner_layout.setContentsMargins(2, 2, 2, 2); self.inner_layout.setSpacing(2)
        self.inner_layout.addStretch()
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(self.inner)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #e3e6ee; border-radius: 4px; background: white; }")
        self.inner.setStyleSheet("background: white;")
        all_b, none_b = QPushButton("All"), QPushButton("None")
        for b in (all_b, none_b):
            b.setObjectName("light")
        all_b.clicked.connect(lambda: self.set_all(True)); none_b.clicked.connect(lambda: self.set_all(False))
        self.count = QLabel(""); self.count.setObjectName("hint")
        buttons = QHBoxLayout(); buttons.addWidget(all_b); buttons.addWidget(none_b); buttons.addWidget(self.count)
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(buttons); layout.addWidget(scroll, stretch=1)
        self.set_names([])

    def set_names(self, names):
        """Show these models; the ones already ticked stay ticked, new ones are not ticked."""
        ticked = set(self.checked())
        while self.inner_layout.count() > 1:                     # keep the final stretch
            old = self.inner_layout.takeAt(0).widget()
            old.hide(); old.deleteLater()
        self.checks = {}
        for n in names:
            cb = QCheckBox(n); cb.setToolTip(n); cb.setChecked(n in ticked)
            cb.toggled.connect(self._toggled)
            self.inner_layout.insertWidget(self.inner_layout.count() - 1, cb); self.checks[n] = cb
        if not names:
            self.inner_layout.insertWidget(0, hint(self.empty_text))
        self._count()

    def checked(self):
        return [n for n, cb in self.checks.items() if cb.isChecked()]

    def set_all(self, on):
        for cb in self.checks.values():
            cb.blockSignals(True); cb.setChecked(on); cb.blockSignals(False)
        self._toggled()

    def _toggled(self):
        self._count(); self.changed.emit()

    def _count(self):
        self.count.setText(f"{len(self.checked())}/{len(self.checks)}" if self.checks else "")


class ZoomView(QGraphicsView):
    """Shows one image at any zoom: mouse wheel zooms around the pointer, drag pans, scroll bars when it is larger
    than the window. Pixels stay sharp when enlarged."""
    zoom_changed = Signal(float)
    hovered = Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem(); self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QColor("#3a3f4b"))
        self.setMouseTracking(True)
        self.zoom, self.fit_mode = 1.0, True

    def set_rgb(self, rgb):
        """Show a new image; the zoom and position are kept when it has the same size (flipping between images)."""
        same = not self.item.pixmap().isNull() and self.item.pixmap().size() == QSize(rgb.shape[1], rgb.shape[0])
        self.item.setPixmap(QPixmap.fromImage(rgb_to_qimage(rgb)))
        self.scene().setSceneRect(self.item.boundingRect())
        if not same or self.fit_mode:
            self.fit()

    def set_zoom(self, z, anchor_mouse=False):
        z = min(max(z, 0.05), 64.0)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse if anchor_mouse else QGraphicsView.AnchorViewCenter)
        self.setTransform(QTransform.fromScale(z, z))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.zoom, self.fit_mode = z, False
        self.zoom_changed.emit(z)

    def fit(self):
        if self.item.pixmap().isNull():
            return
        self.fitInView(self.item, Qt.KeepAspectRatio)
        self.zoom, self.fit_mode = self.transform().m11(), True
        self.zoom_changed.emit(self.zoom)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if steps:
            self.set_zoom(self.zoom * 1.25 ** steps, anchor_mouse=True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        p = self.mapToScene(event.position().toPoint())
        w, h = self.item.pixmap().width(), self.item.pixmap().height()
        x, y = int(p.x()), int(p.y())
        self.hovered.emit(f"x {x}, y {y}" if 0 <= p.x() < w and 0 <= p.y() < h else "")


class ZoomWindow(QWidget):
    """Separate window with free zoom. It holds every image of the tab it was opened from (switch with the list,
    the arrow buttons or PageUp/PageDown, the zoom and position stay), and follows that tab when results change."""
    def __init__(self, parent):
        super().__init__(parent, Qt.Window)
        self.resize(900, 820)
        self.source, self.items = None, []
        self.view = ZoomView()
        self.combo = QComboBox(); self.combo.setMinimumWidth(260)
        self.combo.currentIndexChanged.connect(self.show_current)
        prev_b, next_b = QPushButton("◀"), QPushButton("▶")
        out_b, in_b, fit_b, one_b = QPushButton("−"), QPushButton("+"), QPushButton("Fit"), QPushButton("1:1")
        for b in (prev_b, next_b, out_b, in_b, fit_b, one_b):
            b.setObjectName("light")
        prev_b.clicked.connect(lambda: self.step(-1)); next_b.clicked.connect(lambda: self.step(1))
        out_b.clicked.connect(lambda: self.view.set_zoom(self.view.zoom / 1.25))
        in_b.clicked.connect(lambda: self.view.set_zoom(self.view.zoom * 1.25))
        fit_b.clicked.connect(self.view.fit)
        one_b.clicked.connect(lambda: self.view.set_zoom(1.0))
        self.zoom_label, self.pos_label = QLabel("100 %"), QLabel("")
        self.zoom_label.setMinimumWidth(60); self.pos_label.setMinimumWidth(110)
        self.view.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f} %"))
        self.view.hovered.connect(self.pos_label.setText)
        bar = QHBoxLayout()
        for w in (prev_b, self.combo, next_b):
            bar.addWidget(w)
        bar.addStretch()
        for w in (out_b, self.zoom_label, in_b, fit_b, one_b, self.pos_label):
            bar.addWidget(w)
        layout = QVBoxLayout(self); layout.addLayout(bar); layout.addWidget(self.view)
        layout.addWidget(hint("Mouse wheel: zoom at the pointer.  Drag: move.  PageUp / PageDown: previous / next "
                              "image (same zoom and place, to compare them)."))
        QShortcut(QKeySequence(Qt.Key_PageUp), self, activated=lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key_PageDown), self, activated=lambda: self.step(1))
        shortcut(self, ["Ctrl++", "Ctrl+=", "+"], lambda: self.view.set_zoom(self.view.zoom * 1.25))
        shortcut(self, ["Ctrl+-", "-"], lambda: self.view.set_zoom(self.view.zoom / 1.25))
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self.view.fit)

    def set_images(self, source, items, current=None):
        """items: list of (title, rgb). current: index to show (default: keep the one shown)."""
        keep = self.combo.currentIndex()
        self.source, self.items = source, items
        self.setWindowTitle(f"Zoom: {source}")
        self.combo.blockSignals(True); self.combo.clear(); self.combo.addItems([t for t, _ in items])
        idx = current if current is not None else keep
        self.combo.setCurrentIndex(min(max(idx, 0), len(items) - 1) if items else -1)
        self.combo.blockSignals(False)
        self.show_current()

    def show_current(self):
        i = self.combo.currentIndex()
        if 0 <= i < len(self.items):
            self.view.set_rgb(self.items[i][1])
        else:                                            # the tab has no images any more (new input image)
            self.view.item.setPixmap(QPixmap()); self.view.fit_mode = True

    def step(self, d):
        if self.items:
            self.combo.setCurrentIndex((self.combo.currentIndex() + d) % len(self.items))


def make_table():
    t = QTableWidget()
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def fill_table(table, df, bold_cells=(), show_index=True):
    """Show a pandas DataFrame in a QTableWidget. bold_cells = set of (row label, column)."""
    table.clear()
    table.setRowCount(len(df)); table.setColumnCount(len(df.columns))
    table.setHorizontalHeaderLabels([str(c) for c in df.columns])
    table.setVerticalHeaderLabels([str(i) for i in df.index])
    table.verticalHeader().setVisible(show_index)
    for r, idx in enumerate(df.index):
        for c, col in enumerate(df.columns):
            v = df.loc[idx, col]
            if isinstance(v, (float, np.floating)):
                text = "-" if np.isnan(v) else f"{v:.4g}"      # 4 significant digits: 0.7971, 17.58, 5
            else:
                text = str(v)
            item = QTableWidgetItem(text)
            item.setForeground(QColor(TEXT))
            if (idx, col) in bold_cells:
                f = QFont(); f.setBold(True); item.setFont(f)
                item.setBackground(QColor("#dce8ff"))
            table.setItem(r, c, item)


def replace_plot(layout, fig):
    """Put a matplotlib Figure into a layout, removing the previous plot (fig=None: just remove)."""
    while layout.count():
        old = layout.takeAt(0).widget()
        if old is not None:
            old.hide(); old.deleteLater()
    if fig is not None:
        layout.addWidget(FigureCanvasQTAgg(fig))


def hint(text):
    label = QLabel(text); label.setObjectName("hint"); label.setWordWrap(True)
    return label


def qimage_to_file(qimg):
    """A QImage (pasted or dropped from another program) -> PNG in memory, so vessel_core reads it with PIL
    exactly like an image file (same grey-scale conversion)."""
    data = QByteArray(); buf = QBuffer(data)
    buf.open(QIODevice.WriteOnly); qimg.save(buf, "PNG"); buf.close()
    return io.BytesIO(bytes(data.data()))


def mime_contents(md):
    """What was dropped or pasted: (local paths, QImage or None). A local file is preferred over image data."""
    paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile()] if md.hasUrls() else []
    if not paths and md.hasText():                                 # a copied path, e.g. from a terminal
        lines = [l.strip().strip("'\"") for l in md.text().splitlines() if l.strip()]
        lines = [l[7:] if l.startswith("file://") else l for l in lines]
        if lines and all(os.path.exists(os.path.expanduser(l)) for l in lines):
            paths = [os.path.expanduser(l) for l in lines]
    image = None
    if not paths and md.hasImage():
        image = md.imageData()
        if isinstance(image, QPixmap):
            image = image.toImage()
        if not isinstance(image, QImage) or image.isNull():
            image = None
    return paths, image


def shortcut(parent, keys, slot):
    """One keyboard shortcut with several key combinations (in the window of parent)."""
    sc = QShortcut(parent)
    sc.setKeys([QKeySequence(k) for k in keys])
    sc.activated.connect(slot)
    return sc


def is_gt_name(path):
    return bool(GT_NAME.search(os.path.splitext(os.path.basename(path))[0]))


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DCA1 vessel segmentation: model viewer")
        self.resize(1480, 920)

        # what the user has loaded
        self.image = None          # grey image, uint8
        self.image_path = None
        self.gt = None             # ground-truth mask (bool) or None
        self.prob = None           # tab 1: probability map of the last run
        self.ms = None             # tab 1: inference time of the last run
        self.compare_probs = {}    # tab 2: {model name: probability map}
        self.compare_ms = {}       # tab 2: {model name: inference time}
        self.compare_panels = []   # tab 2: one ImagePanel per compared model
        self.panel_size = PANEL    # size of the images in tabs 1 and 2 ("Image size", Ctrl + wheel)
        self.zoom_win = None       # the zoom window, made at the first click on an image

        self.models = core.model_names()      # filled from the Models tab (or the command line)

        central = QWidget(); self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.addWidget(self.build_top_bar())
        self.tabs = QTabWidget()
        self.tabs.addTab(self.build_models_tab(), "Models")
        self.tabs.addTab(self.build_segment_tab(), "Segment")
        self.tabs.addTab(self.build_compare_tab(), "Compare on this image")
        self.tabs.addTab(self.build_results_tab(), "Test-set results")
        layout.addWidget(self.tabs)
        self.statusBar().showMessage(f"Device: {core.device} (selective scan: {core.SCAN_BACKEND})   "
                                     "Tip: drop or paste (Ctrl+V) an image anywhere in the window")
        self.refresh_model_lists()
        if self.models:
            self.tabs.setCurrentIndex(1)       # models already loaded: start on "Segment"

        # drag and drop anywhere in the window; Ctrl+V / Ctrl+Shift+V paste (Cmd on macOS)
        self.setAcceptDrops(True)
        # image size: Ctrl + / Ctrl - / Ctrl 0 (and Ctrl + mouse wheel over an image)
        shortcut(self, ["Ctrl++", "Ctrl+="], lambda: self.set_panel_size(self.panel_size + PANEL_STEP))   # "=": + without Shift
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self.set_panel_size(self.panel_size - PANEL_STEP))
        QShortcut(QKeySequence("Ctrl+0"), self, activated=lambda: self.set_panel_size(PANEL))
        self.seg_fitted = False
        self.tabs.currentChanged.connect(self.tab_changed)
        QTimer.singleShot(0, lambda: self.tab_changed(self.tabs.currentIndex()))

    def tab_changed(self, index):
        if index == 1 and not self.seg_fitted:        # first time "Segment" is shown: size the image row
            self.seg_fitted = True
            QTimer.singleShot(0, self.fit_segment_splitter)
        QShortcut(QKeySequence.Paste, self, activated=self.paste_image)
        QShortcut(QKeySequence("Ctrl+Shift+V"), self, activated=self.paste_gt)

    # ======================= top bar ========================================
    def build_top_bar(self):
        box = QGroupBox("Input   (drop or paste images here)")
        rows = QVBoxLayout(box); rows.setSpacing(4)
        row, row2 = QHBoxLayout(), QHBoxLayout()       # two rows, so the window also fits a laptop screen
        rows.addLayout(row); rows.addLayout(row2)

        open_img = QPushButton("Open image…"); open_img.clicked.connect(self.open_image)
        paste_img = QPushButton("Paste"); paste_img.setObjectName("light"); paste_img.clicked.connect(self.paste_image)
        paste_img.setToolTip("Paste an image from the clipboard as the input (Ctrl+V)")
        self.image_label = QLabel("no image loaded")
        open_gt = QPushButton("Open GT mask…"); open_gt.setObjectName("light")
        open_gt.clicked.connect(self.open_gt)
        paste_gt = QPushButton("Paste"); paste_gt.setObjectName("light"); paste_gt.clicked.connect(self.paste_gt)
        paste_gt.setToolTip("Paste an image from the clipboard as the ground-truth mask (Ctrl+Shift+V)")
        clear_gt = QPushButton("Clear mask"); clear_gt.setObjectName("light")
        clear_gt.clicked.connect(self.clear_gt)
        self.gt_label = QLabel("no ground truth")
        # the GT controls in one widget: an image dropped on it is always used as the mask
        self.gt_area = QWidget(); gt_row = QHBoxLayout(self.gt_area); gt_row.setContentsMargins(0, 0, 0, 0)
        self.gt_area.setToolTip("Drop a mask image here to use it as the ground truth")
        for w in [open_gt, paste_gt, clear_gt, self.gt_label]:
            gt_row.addWidget(w)

        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(5, 95)
        self.slider.setValue(int(core.THRESHOLD * 100)); self.slider.setFixedWidth(140)
        self.thr_label = QLabel(f"{core.THRESHOLD:.2f}")
        self.slider.valueChanged.connect(self.threshold_changed)
        self.slider.sliderReleased.connect(self.redraw_all)

        self.tta = QCheckBox("TTA (8 rotations/mirrors)")
        self.tta.setToolTip("Average the prediction over the 8 rotations/mirrors, as the notebooks' TTA. "
                            "Slower; needs Run / Compare again.")

        for w in [open_img, paste_img, self.image_label]:
            row.addWidget(w)
        row.addSpacing(20)
        row.addWidget(self.gt_area)
        row.addStretch()
        self.size_slider = QSlider(Qt.Horizontal); self.size_slider.setRange(PANEL_MIN, PANEL_MAX)
        self.size_slider.setSingleStep(PANEL_STEP); self.size_slider.setPageStep(PANEL_STEP)
        self.size_slider.setValue(PANEL); self.size_slider.setFixedWidth(110)
        self.size_slider.setToolTip("Size of the images in Segment and Compare (also Ctrl + mouse wheel over an "
                                    "image, Ctrl +/−, Ctrl 0 = reset). Click an image for free zoom.")
        self.size_label = QLabel(f"{PANEL} px"); self.size_label.setMinimumWidth(52)
        self.size_slider.valueChanged.connect(self.set_panel_size)

        for w in [QLabel("Threshold"), self.slider, self.thr_label]:
            row2.addWidget(w)
        row2.addSpacing(16)
        row2.addWidget(self.tta)
        row2.addSpacing(16)
        for w in [QLabel("Image size"), self.size_slider, self.size_label]:
            row2.addWidget(w)
        row2.addStretch()
        return box

    # ======================= image size and zoom window =====================
    def all_panels(self):
        return self.panels + self.compare_panels + [self.diff_panel]

    def connect_panel(self, panel, source):
        panel.clicked.connect(lambda p: self.open_zoom(source, p))
        panel.ctrl_wheel.connect(lambda d: self.set_panel_size(self.panel_size + (PANEL_STEP if d > 0 else -PANEL_STEP)))

    def set_panel_size(self, size):
        size = int(min(max(size, PANEL_MIN), PANEL_MAX))
        if size == self.panel_size and self.size_slider.value() == size:
            return
        self.panel_size = size
        self.size_slider.blockSignals(True); self.size_slider.setValue(size); self.size_slider.blockSignals(False)
        self.size_label.setText(f"{size} px")
        for p in self.all_panels():
            p.set_size(size)
        self.layout_compare_grid(force=True)
        self.fit_segment_splitter()

    def fit_segment_splitter(self):
        """Give the Segment images the height they need (the table gets the rest; the divider can be dragged).
        Images that do not fit scroll instead of being cut."""
        total = sum(self.seg_split.sizes())
        if total <= 0:
            return
        bar = self.seg_scroll.horizontalScrollBar().sizeHint().height()
        p = self.panels[0]                               # (size hints are only updated later, so add it up here)
        want = self.panel_size + p.title.sizeHint().height() + p.layout().spacing() + bar + 6
        top = min(want, max(total - 140, 120))           # keep at least ~4 table rows visible
        self.seg_split.setSizes([top, total - top])

    def zoom_items(self, source):
        if source == "Segment":
            panels = self.panels
        else:
            panels = self.compare_panels + [self.diff_panel]
        return [(p.title.text(), p.rgb) for p in panels if p.rgb is not None], panels

    def open_zoom(self, source, panel):
        if self.zoom_win is None:
            self.zoom_win = ZoomWindow(self)
        items, panels = self.zoom_items(source)
        shown = [p for p in panels if p.rgb is not None]
        self.zoom_win.set_images(source, items, shown.index(panel) if panel in shown else 0)
        self.zoom_win.show(); self.zoom_win.raise_(); self.zoom_win.activateWindow()

    def refresh_zoom(self, source):
        """Results changed: the zoom window, if it shows this tab, follows (same zoom and place)."""
        if self.zoom_win is not None and self.zoom_win.isVisible() and self.zoom_win.source == source:
            self.zoom_win.set_images(source, self.zoom_items(source)[0])

    def threshold(self):
        return self.slider.value() / 100

    def threshold_changed(self):
        self.thr_label.setText(f"{self.threshold():.2f}")
        if not self.slider.isSliderDown():          # keyboard / click: redraw now
            self.redraw_all()

    def redraw_all(self):
        if self.prob is not None:
            self.show_segment_result()
        if self.compare_probs:
            self.show_compare_result()

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open angiogram", "", f"Images ({core.IMAGE_TYPES})")
        if path:
            self.load_image_file(path)

    def load_image_file(self, path):
        try:
            img = core.load_gray(path)
        except Exception as e:
            QMessageBox.warning(self, "Cannot open image", f"{os.path.basename(path)}: {e}")
            return False
        self.set_input_image(img, path, os.path.basename(path))
        gt_path = core.find_gt(path)                 # DCA1: 12.pgm -> 12_gt.pgm
        if gt_path:
            self.set_gt(gt_path, auto=True)
        return True

    def set_input_image(self, img, path, label):
        """Use a grey uint8 image as the input. path=None for a pasted image."""
        self.image, self.image_path = img, path
        self.image_label.setText(f"{label}  ({img.shape[1]}×{img.shape[0]})")
        self.gt = None; self.gt_label.setText("no ground truth")
        # a new image makes all old results invalid
        self.prob = None; self.compare_probs = {}
        self.panels[0].set_image(core.gray_rgb(self.image), "Input")
        for p in self.panels[1:]:
            p.clear("press Run")
        self.seg_table.setRowCount(0)
        self.clear_compare()
        self.refresh_zoom("Segment"); self.refresh_zoom("Compare")

    def open_gt(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open ground-truth mask", "", f"Images ({core.IMAGE_TYPES})")
        if path:
            self.set_gt(path)
            self.redraw_all()

    def set_gt(self, path, auto=False):
        try:
            gt = core.load_mask(path)
        except Exception as e:
            QMessageBox.warning(self, "Cannot open mask", f"{os.path.basename(path)}: {e}")
            return False
        return self.set_gt_array(gt, ("found " if auto else "") + os.path.basename(path))

    def set_gt_array(self, gt, label):
        if self.image is not None and gt.shape != self.image.shape:
            QMessageBox.warning(self, "Size mismatch",
                                f"The mask is {gt.shape} but the image is {self.image.shape}. Mask ignored.")
            return False
        self.gt = gt
        self.gt_label.setText(label)
        return True

    def clear_gt(self):
        self.gt = None; self.gt_label.setText("no ground truth")
        self.redraw_all()

    # ======================= drag and drop / paste ==========================
    def dragEnterEvent(self, event):
        paths, image = mime_contents(event.mimeData())
        if paths or image is not None:
            event.acceptProposedAction()
            self.dragMoveEvent(event)

    def dragMoveEvent(self, event):
        event.acceptProposedAction()
        paths, image = mime_contents(event.mimeData())
        on_gt = self.over_gt_area(event.position().toPoint())
        if on_gt:
            what = "use it as the ground-truth mask"
        elif paths and all(os.path.isdir(p) or p.lower().endswith(MODEL_EXTS) for p in paths):
            what = "add the model(s)"
        else:
            what = "open it (image → input, *_gt image → mask, checkpoint / zip / folder → models)"
        self.statusBar().showMessage("Drop to " + what)

    def dragLeaveEvent(self, event):
        self.statusBar().clearMessage()

    def dropEvent(self, event):
        paths, image = mime_contents(event.mimeData())
        event.acceptProposedAction()
        self.activateWindow()
        as_gt = self.over_gt_area(event.position().toPoint())
        QTimer.singleShot(0, lambda: self.take_input(paths, image, as_gt))   # let the drag end first (no frozen cursor)

    def over_gt_area(self, pos):
        w = self.childAt(pos)
        while w is not None:
            if w is self.gt_area:
                return True
            w = w.parentWidget()
        return False

    def paste_image(self):
        self.take_input(*mime_contents(QApplication.clipboard().mimeData()), as_gt=False, pasted=True)

    def paste_gt(self):
        self.take_input(*mime_contents(QApplication.clipboard().mimeData()), as_gt=True, pasted=True)

    def take_input(self, paths, image, as_gt=False, pasted=False):
        """Dropped or pasted content: image data, image files, checkpoints / run zips / folders."""
        if as_gt and self.image is None and (image is not None or paths):
            QMessageBox.information(self, "No image", "Open (or drop / paste) the angiogram first, then its mask.")
            return
        if image is not None:                                   # raw image data (screenshot, copied from a browser)
            src = "pasted image" if pasted else "dropped image"
            if as_gt:
                if self.set_gt_array(core.load_mask(qimage_to_file(image)), src):
                    self.redraw_all()
            else:
                self.set_input_image(core.load_gray(qimage_to_file(image)), None, src)
                self.tabs.setCurrentIndex(1)
            return
        if not paths:
            QMessageBox.information(self, "Nothing to use",
                                    "The clipboard has no image. Copy an image (or an image file) first, "
                                    "or take a screenshot to the clipboard." if pasted else
                                    "Only local files and folders can be dropped.")
            return

        models = [p for p in paths if os.path.isdir(p) or p.lower().endswith(MODEL_EXTS)]
        images = [p for p in paths if p.lower().endswith(IMAGE_EXTS)]
        unknown = [os.path.basename(p) for p in paths if p not in models and p not in images]
        if models:
            self.add_paths(models)
            if not images:
                self.tabs.setCurrentIndex(0)
        if images:
            if as_gt:
                gts, inputs = images[:1], []
            else:
                gts = [p for p in images if is_gt_name(p)]
                inputs = [p for p in images if p not in gts]
                if not inputs and self.image is None:            # only a mask-like name and nothing open yet
                    inputs, gts = gts[:1], gts[1:]
            if inputs and self.load_image_file(inputs[0]):
                self.tabs.setCurrentIndex(1)
                if len(inputs) > 1:
                    unknown.append(f"{len(inputs) - 1} more image(s): one input image at a time")
            if gts and self.image is not None and self.set_gt(gts[0]):
                self.redraw_all()
        if unknown:
            self.statusBar().showMessage("Not used: " + ", ".join(unknown), 8000)

    def need_image(self):
        if self.image is None:
            QMessageBox.information(self, "No image", "Open an angiogram first (top left).")
            return True
        return False

    # ======================= tab 0: models ==================================
    def build_models_tab(self):
        page = QWidget(); row = QHBoxLayout(page)

        box = QGroupBox("Add models"); col = QVBoxLayout(box)
        add_files = QPushButton("Add model file(s)…"); add_files.clicked.connect(self.add_model_files)
        add_folder = QPushButton("Add folder…"); add_folder.clicked.connect(self.add_model_folder)
        remove = QPushButton("Remove selected"); remove.setObjectName("light"); remove.clicked.connect(self.remove_models)
        remove_all = QPushButton("Remove all"); remove_all.setObjectName("light"); remove_all.clicked.connect(self.remove_all)
        self.trust = QCheckBox("Trust pickled files")
        self.trust.setToolTip("Also open whole pickled models (torch.save(model)). Unpickling can run code: "
                              "only tick this for files you trust.")
        for w in [add_files, add_folder, remove, remove_all, self.trust]:
            col.addWidget(w)
        col.addSpacing(10)
        col.addWidget(hint("Any .pth / .pt checkpoint from any folder, an exported run zip (<run>.zip from the "
                           "notebooks), or a whole folder (searched with its sub-folders). "
                           "You can also drag them onto the window."))
        col.addWidget(hint("The network is read from the run's _meta.json, recognised from the weights, or "
                           "loaded as TorchScript. Test-set results are taken from the CSV files next to it."))
        col.addStretch()
        box.setFixedWidth(230)
        row.addWidget(box)

        right = QVBoxLayout()
        right.addWidget(QLabel("Loaded models (select rows to remove them)"))
        self.models_table = make_table()
        self.models_table.setSelectionBehavior(QTableWidget.SelectRows)
        right.addWidget(self.models_table)
        self.problems = hint("")
        right.addWidget(self.problems)
        row.addLayout(right)
        return page

    def add_paths(self, paths):
        """Add files / folders, with a progress window that can be cancelled (a folder can hold dozens of models)."""
        dialog = QProgressDialog("Reading models…", "Stop", 0, 0, self)
        dialog.setWindowTitle("Adding models"); dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(400); dialog.setMinimumWidth(420)
        added, problems = [], []

        def progress(done, total, name):
            dialog.setMaximum(max(total, 1)); dialog.setValue(done)
            if name:
                dialog.setLabelText(f"Reading {done + 1} of {total}: {name}")
            QApplication.processEvents()
            return not dialog.wasCanceled()

        try:
            for p in paths:
                if dialog.wasCanceled():
                    break
                a, b = core.add_path(p, trust=self.trust.isChecked(), progress=progress)
                added += a; problems += b
        finally:
            dialog.close()
        self.refresh_model_lists()
        self.problems.setText(("Could not use:\n" + "\n".join(problems)) if problems else "")
        self.statusBar().showMessage(f"{len(added)} model(s) added, {len(problems)} file(s) skipped")

    def add_model_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add model files", "",
                                                "Checkpoints or run zips (*.pth *.pt *.ckpt *.bin *.zip);;All files (*)")
        if paths:
            self.add_paths(paths)

    def add_model_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Add every checkpoint in a folder")
        if path:
            self.add_paths([path])

    def remove_models(self):
        rows = sorted({i.row() for i in self.models_table.selectedIndexes()})
        for r in rows:
            core.remove_model(self.models_table.item(r, 0).text())
        self.refresh_model_lists()

    def remove_all(self):
        core.clear_models()
        self.refresh_model_lists()

    def refresh_model_lists(self):
        """Fill every model list of the window from vessel_core.MODELS (after adding or removing models)."""
        self.models = core.model_names()
        fill_table(self.models_table, core.model_info_table(), show_index=False)
        current = self.model_combo.currentText()
        self.model_combo.clear(); self.model_combo.addItems(self.models)
        if current in self.models:
            self.model_combo.setCurrentText(current)
        self.build_compare_checks()
        self.build_result_checks()
        self.refresh_results()

    # ======================= tab 1: segment =================================
    def build_segment_tab(self):
        page = QWidget(); row = QHBoxLayout(page)

        # left: controls
        box = QGroupBox("Model"); col = QVBoxLayout(box)
        self.model_combo = QComboBox()
        run = QPushButton("Run"); run.clicked.connect(self.run_segment)
        save = QPushButton("Save mask…"); save.setObjectName("light"); save.clicked.connect(self.save_mask)
        col.addWidget(self.model_combo); col.addWidget(run); col.addWidget(save)
        col.addSpacing(10)
        col.addWidget(hint("The image is zero-padded to 320×320, segmented and cropped back, "
                           "as in the notebook. The protocol threshold is 0.50."))
        col.addWidget(hint("Error map colours:\nwhite = correct vessel\nred = false positive\n"
                           "blue = missed vessel"))
        col.addStretch()
        box.setFixedWidth(230)
        row.addWidget(box)

        col.addWidget(hint("Click an image to zoom freely. Ctrl + mouse wheel over the images (or "
                           "\"Image size\" at the top) makes them bigger or smaller."))
        # right: four images (scrollable when they are large) above the metrics table, with a movable divider
        self.seg_images = QWidget(); images = QHBoxLayout(self.seg_images)
        images.setContentsMargins(0, 0, 0, 0)
        self.panels = [ImagePanel(t, self.panel_size) for t in ["Input", "Probability", "Mask", "Error map / overlay"]]
        self.panels[0].clear("drop an image here\nor paste one (Ctrl+V)")
        for p in self.panels:
            images.addWidget(p)
            self.connect_panel(p, "Segment")
        images.addStretch()
        self.seg_scroll = QScrollArea(); self.seg_scroll.setWidgetResizable(True); self.seg_scroll.setWidget(self.seg_images)
        self.seg_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.seg_images.setStyleSheet("background: transparent;")
        self.seg_table = make_table()
        self.seg_split = QSplitter(Qt.Vertical); self.seg_split.setChildrenCollapsible(False)
        self.seg_split.addWidget(self.seg_scroll); self.seg_split.addWidget(self.seg_table)
        self.seg_split.setStretchFactor(1, 1)
        row.addWidget(self.seg_split)
        return page

    def need_model(self):
        if not self.models:
            QMessageBox.information(self, "No models", "Add a model first (tab \"Models\").")
            return True
        return False

    def run_segment(self):
        if self.need_image() or self.need_model():
            return
        name = self.model_combo.currentText()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.statusBar().showMessage(f"Running {name}…"); QApplication.processEvents()
            self.prob, self.ms = core.predict(name, self.image, tta=self.tta.isChecked())
            self.show_segment_result()
            self.statusBar().showMessage(f"{name}: {self.ms:.1f} ms on {core.device}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def show_segment_result(self):
        thr = self.threshold()
        pred = self.prob > thr
        self.panels[1].set_image(core.prob_rgb(self.prob), "Probability")
        self.panels[2].set_image(core.mask_rgb(pred), f"Mask (threshold {thr:.2f})")

        if self.gt is not None:
            self.panels[3].set_image(core.err_rgb(pred, self.gt), "Error map vs ground truth")
            table = core.metrics_table(core.image_metrics(self.prob, self.gt, thr))
        else:
            self.panels[3].set_image(core.overlay_rgb(self.image, pred), "Overlay (no ground truth)")
            stats = core.basic_stats(self.prob, thr)
            table = pd.DataFrame([(k, v, "") for k, v in stats.items()], columns=["Metric", "Value", "Better"])

        name = self.model_combo.currentText()
        extra = [("Inference time (ms)", self.ms, "lower"),
                 ("Parameters (M)", core.count_params(name) / 1e6, "")]
        table = pd.concat([table, pd.DataFrame(extra, columns=table.columns)], ignore_index=True)
        fill_table(self.seg_table, table, show_index=False)
        self.refresh_zoom("Segment")

    def save_mask(self):
        if self.prob is None:
            QMessageBox.information(self, "Nothing to save", "Press Run first.")
            return
        stem = os.path.splitext(os.path.basename(self.image_path))[0] if self.image_path else "pasted"
        default = f"{stem}_pred_{''.join(c for c in self.model_combo.currentText() if c.isalnum() or c in '-_+')}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save mask", default, "PNG (*.png)")
        if path:
            core.save_mask(self.prob > self.threshold(), path)
            self.statusBar().showMessage(f"Saved {path}")

    # ======================= tab 2: compare on this image ===================
    def build_compare_tab(self):
        page = QWidget(); row = QHBoxLayout(page)

        # left: which models, and the A/B disagreement controls
        left = QVBoxLayout()
        box = QGroupBox("Models to compare"); col = QVBoxLayout(box)
        self.compare_list = CheckList("No models yet: add them in the Models tab (or drop them on the window).")
        col.addWidget(self.compare_list, stretch=1)
        go = QPushButton("Compare"); go.clicked.connect(self.run_compare)
        col.addWidget(go)                                    # always visible: only the list scrolls
        left.addWidget(box, stretch=1)

        box2 = QGroupBox("Disagreement A vs B"); col2 = QVBoxLayout(box2)
        self.combo_a, self.combo_b = QComboBox(), QComboBox()
        self.combo_a.currentTextChanged.connect(self.show_disagreement)
        self.combo_b.currentTextChanged.connect(self.show_disagreement)
        col2.addWidget(QLabel("Model A")); col2.addWidget(self.combo_a)
        col2.addWidget(QLabel("Model B")); col2.addWidget(self.combo_b)
        col2.addWidget(hint("white = both say vessel\ngreen = only A\nmagenta = only B"))
        left.addWidget(box2)
        left.addWidget(hint("Click an image to zoom freely (PageUp/PageDown in the zoom window flips between the "
                            "models at the same place). Ctrl + mouse wheel: bigger / smaller images."))
        left.addStretch()
        holder = QWidget(); holder.setLayout(left); holder.setFixedWidth(230)
        row.addWidget(holder)

        # right (scrollable): one image per model, table, bar chart, disagreement map
        content = QWidget(); right = QVBoxLayout(content)
        self.compare_grid = QGridLayout()
        self.compare_grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        right.addLayout(self.compare_grid)
        self.compare_table = make_table(); self.compare_table.setMinimumHeight(220)
        right.addWidget(QLabel("Metrics on this image (best value of each column highlighted)"))
        right.addWidget(self.compare_table)

        bottom = QHBoxLayout()
        self.bars_layout = QVBoxLayout()
        bars_holder = QWidget(); bars_holder.setLayout(self.bars_layout); bars_holder.setMinimumHeight(340)
        bottom.addWidget(bars_holder, stretch=1)
        self.diff_panel = ImagePanel("Disagreement A vs B", self.panel_size)
        self.connect_panel(self.diff_panel, "Compare")
        self.diff_label = QLabel(""); self.diff_label.setAlignment(Qt.AlignCenter)
        diff_col = QVBoxLayout(); diff_col.addWidget(self.diff_panel); diff_col.addWidget(self.diff_label)
        bottom.addLayout(diff_col)
        right.addLayout(bottom)
        right.addStretch()

        self.compare_scroll = QScrollArea(); self.compare_scroll.setWidgetResizable(True)
        self.compare_scroll.setWidget(content)
        self.compare_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.compare_scroll.installEventFilter(self)          # re-flow the image grid when the window is resized
        self.compare_cols = 0
        row.addWidget(self.compare_scroll)
        return page

    def layout_compare_grid(self, force=False):
        """As many image columns as fit the width (bigger images: fewer columns, more rows; never cut off)."""
        if not hasattr(self, "compare_scroll"):
            return
        width = self.compare_scroll.width() - self.compare_scroll.verticalScrollBar().sizeHint().width() - 24
        cols = max(1, width // (self.panel_size + self.compare_grid.horizontalSpacing() + 6))
        if cols == self.compare_cols and not force:
            return
        self.compare_cols = cols
        for p in self.compare_panels:
            self.compare_grid.removeWidget(p)
        for i, p in enumerate(self.compare_panels):
            self.compare_grid.addWidget(p, i // cols, i % cols)

    def eventFilter(self, obj, event):
        if obj is getattr(self, "compare_scroll", None) and event.type() == QEvent.Resize:
            self.layout_compare_grid()
        return super().eventFilter(obj, event)

    def build_compare_checks(self):
        """One tick box per loaded model (ticks are kept for models that stay; new models start unticked)."""
        self.compare_list.set_names(self.models)
        self.compare_probs = {k: v for k, v in self.compare_probs.items() if k in self.models}

    def clear_compare(self):
        while self.compare_grid.count():
            old = self.compare_grid.takeAt(0).widget()
            old.hide(); old.deleteLater()
        self.compare_panels = []
        self.compare_table.setRowCount(0)
        self.diff_panel.clear(); self.diff_label.setText("")

    def run_compare(self):
        if self.need_image() or self.need_model():
            return
        names = self.compare_list.checked()
        if not names:
            QMessageBox.information(self, "No models", "Tick at least one model.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.compare_probs, self.compare_ms = {}, {}
            for n in names:
                self.statusBar().showMessage(f"Running {n}…"); QApplication.processEvents()
                self.compare_probs[n], self.compare_ms[n] = core.predict(n, self.image, tta=self.tta.isChecked())
            # fill the A/B boxes with the models just compared
            for combo, pick in [(self.combo_a, -1), (self.combo_b, 0)]:
                combo.blockSignals(True); combo.clear(); combo.addItems(names)
                combo.setCurrentIndex(pick if pick >= 0 else len(names) - 1); combo.blockSignals(False)
            self.show_compare_result()
            self.statusBar().showMessage(f"Compared {len(names)} models")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def show_compare_result(self):
        thr = self.threshold()
        self.clear_compare()

        metrics = {}
        for i, (n, prob) in enumerate(self.compare_probs.items()):
            pred = prob > thr
            if self.gt is not None:
                m = core.image_metrics(prob, self.gt, thr)
                rgb, title = core.err_rgb(pred, self.gt), f"{n}  (Dice {m['Dice']:.3f})"
            else:
                m = core.basic_stats(prob, thr)
                rgb, title = core.mask_rgb(pred), n
            m["ms"] = self.compare_ms[n]
            metrics[n] = m
            panel = ImagePanel(size=self.panel_size); panel.set_image(rgb, title)
            self.connect_panel(panel, "Compare")
            self.compare_panels.append(panel)
        self.layout_compare_grid(force=True)

        if self.gt is not None:
            table = core.compare_table(metrics)
            replace_plot(self.bars_layout, core.plot_bars(table))
            best = core.best_index(table)
            bold = {(best[c], core.SHORT_NAMES.get(c, c)) for c in table.columns if best[c] is not None}
            fill_table(self.compare_table, table.rename(columns=core.SHORT_NAMES), bold)
        else:                                   # no ground truth: only simple statistics, no chart
            fill_table(self.compare_table, pd.DataFrame(metrics).T.rename(columns=core.SHORT_NAMES))
            replace_plot(self.bars_layout, None)
        self.show_disagreement()
        self.refresh_zoom("Compare")

    def show_disagreement(self):
        a, b = self.combo_a.currentText(), self.combo_b.currentText()
        if a not in self.compare_probs or b not in self.compare_probs:
            return
        thr = self.threshold()
        pa, pb = self.compare_probs[a] > thr, self.compare_probs[b] > thr
        self.diff_panel.set_image(core.diff_rgb(pa, pb), f"A = {a}   B = {b}")
        self.diff_label.setText(f"Agreement (Dice between A and B): {core.agreement(pa, pb):.3f}\n"
                                f"only A: {(pa & ~pb).sum()} px    only B: {(~pa & pb).sum()} px")
        self.refresh_zoom("Compare")

    # ======================= tab 3: saved test-set results ==================
    def build_results_tab(self):
        page = QWidget(); row = QHBoxLayout(page)

        left = QVBoxLayout()
        box = QGroupBox("Models with saved results"); col = QVBoxLayout(box)
        self.result_list = CheckList("None of the loaded models has a _test_metrics.csv next to it.")
        col.addWidget(self.result_list)
        left.addWidget(box, stretch=1)
        # ticking several boxes quickly recomputes the tables and plots once, not at every tick
        self.results_timer = QTimer(self); self.results_timer.setSingleShot(True); self.results_timer.setInterval(250)
        self.results_timer.timeout.connect(self.refresh_results)
        self.result_list.changed.connect(self.results_timer.start)

        box2 = QGroupBox("Options"); col2 = QVBoxLayout(box2)
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(core.METRIC_COLUMNS)
        self.res_a, self.res_b = QComboBox(), QComboBox()
        for w in [self.metric_combo, self.res_a, self.res_b]:
            w.currentTextChanged.connect(self.refresh_results)
        col2.addWidget(QLabel("Metric for the plots")); col2.addWidget(self.metric_combo)
        col2.addWidget(QLabel("Paired test: model A")); col2.addWidget(self.res_a)
        col2.addWidget(QLabel("against model B")); col2.addWidget(self.res_b)
        left.addWidget(box2)
        left.addWidget(hint("Read from the per-image CSV file saved next to each checkpoint "
                            "(<run>_test_metrics.csv: the 30 test images, threshold 0.5, no TTA). "
                            "Nothing is recomputed here."))
        left.addWidget(hint("Holm corrects over the metrics both CSVs have. The first notebook's CSVs have "
                            "no AUC/AP/MCC columns, so with them its p-values are slightly smaller than in 03."))
        holder = QWidget(); holder.setLayout(left); holder.setFixedWidth(230)
        row.addWidget(holder)

        sub = QTabWidget()
        self.summary_table = make_table()
        self.published_table = make_table()
        self.paired_table = make_table()
        self.paired_plot = QVBoxLayout()
        paired_page = QWidget(); pl = QHBoxLayout(paired_page)
        pl.addWidget(self.paired_table, stretch=3)
        plot_holder = QWidget(); plot_holder.setLayout(self.paired_plot); pl.addWidget(plot_holder, stretch=2)
        self.box_plot, self.curve_plot = QVBoxLayout(), QVBoxLayout()
        box_page, curve_page = QWidget(), QWidget()
        box_page.setLayout(self.box_plot); curve_page.setLayout(self.curve_plot)

        sub.addTab(self.summary_table, "Summary (mean ± std)")
        sub.addTab(self.published_table, "Published values")
        sub.addTab(paired_page, "Paired test A vs B")
        sub.addTab(box_page, "Distribution")
        sub.addTab(curve_page, "Training curves")
        row.addWidget(sub)
        return page

    def build_result_checks(self):
        """One checkbox per loaded model that has saved test results; A/B lists to match."""
        saved = core.models_with_csv()
        self.result_list.set_names(saved)
        for combo, pick in [(self.res_a, -1), (self.res_b, 0)]:
            old = combo.currentText()
            combo.blockSignals(True); combo.clear(); combo.addItems(saved)
            if old in saved:
                combo.setCurrentText(old)
            elif saved:
                combo.setCurrentIndex(pick % len(saved))
            combo.blockSignals(False)

    def refresh_results(self):
        names = self.result_list.checked()
        if not names:                         # nothing ticked: empty summary / plots (the paired test still works)
            for t in (self.summary_table, self.published_table):
                t.setRowCount(0); t.setColumnCount(0)
            for lay in (self.box_plot, self.curve_plot):
                replace_plot(lay, None)
            a, b = self.res_a.currentText(), self.res_b.currentText()
            if a and b:
                self.refresh_paired(a, b, self.metric_combo.currentText())
            else:
                self.paired_table.setRowCount(0); self.paired_table.setColumnCount(0)
                replace_plot(self.paired_plot, None)
            return
        metric = self.metric_combo.currentText()
        a, b = self.res_a.currentText(), self.res_b.currentText()

        best = core.summary_best(names)
        fill_table(self.summary_table, core.summary_table(names), {(lab, n) for lab, n in best.items()})
        fill_table(self.published_table, core.published_table(names))

        if a and b:
            self.refresh_paired(a, b, metric)
        replace_plot(self.box_plot, core.plot_box([n for n in names if self._has(n, metric=metric)], metric)
                     if any(self._has(n, metric=metric) for n in names) else None)
        replace_plot(self.curve_plot, core.plot_curves(names))

    def refresh_paired(self, a, b, metric):
        paired = core.paired_table(a, b)
        significant = {(i, "p (Holm)") for i in paired.index if paired.loc[i, "p (Holm)"] < 0.05}
        fill_table(self.paired_table, paired, significant, show_index=False)
        replace_plot(self.paired_plot, core.plot_paired(a, b, metric) if self._has(a, b, metric=metric) else None)

    @staticmethod
    def _has(*names, metric):
        """True if every named model's saved CSV has this metric column (the first notebook's lack AUC/AP/MCC)."""
        return all(metric in core.load_test_csv(n).columns for n in names)


# ----------------------------------------------------------------------------

def smoke_test(window):
    """--smoke-test: checks that a packaged build really works (PyTorch, the models, metrics, plots, Qt), without
    any dialog, then quits. Exit code 0 = OK. Used by packaging/build.py and the CI workflow."""
    import tempfile, traceback
    try:
        if not core.model_names():          # no checkpoint available (CI): a fresh U-Net, saved and re-read
            path = os.path.join(tempfile.mkdtemp(prefix="dca1_smoke_"), "smoke_unet_best.pth")
            core.torch.save(core.UNet().state_dict(), path)
            core.add_path(path)
            window.refresh_model_lists()
        rng = np.random.default_rng(0)
        img = (rng.random((300, 300)) * 255).astype(np.uint8)
        window.set_input_image(img, None, "smoke test")
        window.set_gt_array(img > 127, "smoke test")
        for name in core.model_names()[:3]:
            window.model_combo.setCurrentText(name)
            window.prob, window.ms = core.predict(name, img)
            window.show_segment_result()
            print(f"  {name}: {window.ms:.0f} ms", flush=True)
        window.refresh_results()
        print(f"smoke test OK ({len(core.model_names())} model(s), device {core.device})", flush=True)
        code = 0
    except Exception:
        traceback.print_exc()
        code = 1
    QApplication.exit(code)


def main():
    if getattr(sys, "frozen", False):      # packaged app without a console (Windows): give libraries a stdout
        for stream in ("stdout", "stderr"):
            if getattr(sys, stream) is None:
                setattr(sys, stream, open(os.devnull, "w"))
    parser = argparse.ArgumentParser(description="Desktop viewer for the DCA1 segmentation models")
    parser.add_argument("paths", nargs="*", help="checkpoint files, run zips or folders to open (any location)")
    parser.add_argument("--results", action="append", default=[], help="same as a path (kept from the old version)")
    parser.add_argument("--trust", action="store_true", help="also open whole pickled models (only trusted files)")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    args, _ = parser.parse_known_args()      # known_args: macOS can add its own arguments to an app

    app = QApplication(sys.argv)
    apply_style(app)
    paths = args.paths + args.results
    added, problems = [], []
    for p in paths:
        a, b = core.add_path(p, trust=args.trust)
        added += a; problems += b
    if not paths:
        added, problems = core.load_defaults()
    window = MainWindow()
    window.trust.setChecked(args.trust)
    if problems:
        window.problems.setText("Could not use:\n" + "\n".join(problems))
    window.show()
    if args.smoke_test:
        QTimer.singleShot(0, lambda: smoke_test(window))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

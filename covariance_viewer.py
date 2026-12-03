"""ROS 2 Covariance Visualizer (PyQt5, Humble / Jazzy).

Modes:
- Live        : discover topics on the running ROS 2 graph and plot them live
- ROS 2 Bag   : open a ROS 2 bag (folder / metadata.yaml / .db3 / .mcap), select topics, play
- ROS 1 Bag   : open a ROS 1 .bag (needs ``pip install rosbags``), select topics, play
- Record      : plot live topics and record the selected ones with ``ros2 bag record``

Recommended topics (ekf, robot_localization, cartographer, amcl, nav2, imu, odom, ...)
are highlighted. Plots are shown only after the user selects topics. Each selected
topic gets a dynamic histogram and a unit-circle plot
(see ``covariance_to_unit_circle_points``, algorithm pending).

Usage:
    source /opt/ros/humble/setup.bash   # or /opt/ros/jazzy/setup.bash
    python3 covariance_viewer.py [--mode live|ros2bag|ros1bag|record] [--bag PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import threading
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

warnings.filterwarnings("ignore", message="Unable to import Axes3D")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rosidl_runtime_py.utilities import get_message  # noqa: E402

from bag_tools import BagPlayer, BagRecorder, BagSource, open_bag  # noqa: E402
from covariance_topic_checker import (  # noqa: E402
    CovarianceField,
    CovarianceTopic,
    classify_topics,
    extract_covariance,
    is_covariance_provided,
)
from topic_checker import discover_topics, ros_distro  # noqa: E402

# ----------------------------------------------------------------------------- theme
BG = "#0B1120"
PANEL = "#0E1628"
CARD = "#111B2F"
CARD_HOVER = "#16223A"
BORDER = "#1F2A40"
TEXT = "#E2E8F0"
MUTED = "#8A97AD"
CYAN = "#22D3EE"
CYAN_DARK = "#0E7490"
CYAN_BG = "#0B2A35"
YELLOW = "#FBBF24"
YELLOW_BG = "#2E230A"
GREEN = "#34D399"
GREEN_BG = "#0B2A22"
RED = "#F87171"
RED_BG = "#3A1212"
MONO = "DejaVu Sans Mono"
SANS = "Ubuntu"
FIELD_COLORS = ("#22D3EE", "#F472B6", "#FBBF24", "#34D399", "#A78BFA", "#FB923C")

REFRESH_MS = 200
MODES = (("live", "Live"), ("ros2bag", "ROS 2 Bag"), ("ros1bag", "ROS 1 Bag"), ("record", "Record"))
BAG_KIND = {"ros2bag": "ros2", "ros1bag": "ros1"}

STYLE = f"""
* {{ font-family: "{SANS}"; color: {TEXT}; }}
QMainWindow, #root {{ background: {BG}; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
#header {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
#sidebar {{ background: {PANEL}; border-right: 1px solid {BORDER}; }}
#sidebarSection {{ border-bottom: 1px solid {BORDER}; }}
#sidebarFoot {{ border-top: 1px solid {BORDER}; }}
#logo {{ background: {CYAN_BG}; border: 1px solid {CYAN_DARK}; border-radius: 10px; color: {CYAN};
         font-size: 22px; }}
#title {{ font-size: 19px; font-weight: 700; }}
#subtitle {{ color: {MUTED}; font-size: 13px; }}
#badge {{ background: {CYAN_BG}; color: {CYAN}; border: 1px solid {CYAN_DARK}; border-radius: 5px;
          font-family: "{MONO}"; font-size: 12px; padding: 4px 10px; }}
#pill {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 9px; font-family: "{MONO}";
         font-size: 13px; padding: 7px 14px; }}
#sectionTitle {{ font-size: 15px; font-weight: 700; }}
#caption {{ color: {MUTED}; font-size: 12px; font-weight: 600; letter-spacing: 0.5px; }}
#muted {{ color: {MUTED}; }}
QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 9px 18px;
               font-size: 14px; }}
QPushButton:hover {{ background: {CARD_HOVER}; }}
QPushButton:disabled {{ color: {MUTED}; background: {PANEL}; }}
QPushButton#primary {{ background: {CYAN_DARK}; border: 1px solid {CYAN}; font-weight: 700; padding: 11px 24px; }}
QPushButton#primary:hover {{ background: #0891B2; }}
QPushButton#primary:disabled {{ background: {CARD}; border-color: {BORDER}; }}
QPushButton#green {{ background: {GREEN_BG}; border: 1px solid #047857; color: {GREEN}; }}
QPushButton#green:hover {{ background: #0F3A2E; }}
QPushButton#green:disabled, QPushButton#outline:disabled {{ background: {PANEL}; border-color: {BORDER}; color: {MUTED}; }}
QPushButton#outline {{ background: {CYAN_BG}; border: 1px solid {CYAN_DARK}; color: {TEXT}; }}
QPushButton#outline:hover {{ background: #0F3644; }}
QPushButton#danger {{ background: {RED_BG}; border: 1px solid #B91C1C; color: {RED}; font-weight: 700; }}
QPushButton#icon {{ background: transparent; border: none; font-size: 18px; padding: 4px 8px; color: {MUTED}; }}
QPushButton#icon:hover {{ color: {CYAN}; }}
QPushButton#chip {{ padding: 6px 12px; font-size: 13px; border-radius: 6px; }}
QPushButton#chip:checked {{ background: #1E293B; border-color: #475569; }}
QPushButton#chipRec {{ padding: 6px 12px; font-size: 13px; border-radius: 6px; color: {YELLOW};
                       background: {YELLOW_BG}; border: 1px solid #78350F; }}
QPushButton#chipRec:checked {{ border-color: {YELLOW}; }}
QPushButton#chipCov {{ padding: 6px 12px; font-size: 13px; border-radius: 6px; color: {CYAN};
                       background: {CYAN_BG}; border: 1px solid {CYAN_DARK}; }}
QPushButton#chipCov:checked {{ border-color: {CYAN}; }}
QPushButton#mode {{ background: transparent; border: none; border-radius: 7px; padding: 8px 16px; color: {MUTED};
                    font-weight: 600; }}
QPushButton#mode:checked {{ background: {CYAN_BG}; color: {CYAN}; }}
#modeBar {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLineEdit {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 10px 12px;
             font-family: "{MONO}"; font-size: 13px; }}
QLineEdit:focus {{ border-color: {CYAN_DARK}; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 12px; }}
QComboBox QAbstractItemView {{ background: {CARD}; selection-background-color: {CYAN_DARK}; }}
#topicCard {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 9px; }}
#topicCard:hover {{ background: {CARD_HOVER}; }}
#topicCard[selected="true"] {{ border: 2px solid {CYAN}; background: #10243A; }}
#topicCard[nocov="true"] {{ background: {PANEL}; }}
#topicName {{ font-family: "{MONO}"; font-size: 14px; font-weight: 700; }}
#topicName[nocov="true"] {{ color: {MUTED}; }}
#topicType {{ font-family: "{MONO}"; font-size: 12px; color: {MUTED}; }}
#topicCov {{ font-family: "{MONO}"; font-size: 12px; font-weight: 700; color: {CYAN}; }}
#topicCov[nocov="true"] {{ color: {MUTED}; font-weight: 400; }}
#recBadge {{ color: {YELLOW}; background: {YELLOW_BG}; border: 1px solid #78350F; border-radius: 11px;
             font-size: 11px; font-weight: 700; padding: 3px 10px; }}
#toolbar {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
#emptyIcon {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 18px; color: {CYAN}; font-size: 38px; }}
#emptyTitle {{ font-size: 24px; font-weight: 700; }}
#emptyText {{ color: {MUTED}; font-size: 15px; }}
#plotCard {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
#plotTitle {{ font-family: "{MONO}"; font-size: 15px; font-weight: 700; }}
#liveChip {{ color: {GREEN}; background: {GREEN_BG}; border: 1px solid #047857; border-radius: 6px;
             font-size: 11px; font-weight: 700; padding: 3px 8px; }}
#recChip {{ color: {RED}; background: {RED_BG}; border: 1px solid #B91C1C; border-radius: 6px;
            font-size: 12px; font-weight: 700; padding: 4px 10px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QSlider::groove:horizontal {{ height: 6px; background: {BORDER}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {CYAN_DARK}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {CYAN}; width: 16px; margin: -6px 0; border-radius: 8px; }}
QDialog, QMessageBox {{ background: {PANEL}; }}
QPlainTextEdit {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 8px; font-family: "{MONO}";
                  font-size: 13px; padding: 10px; }}
"""


def covariance_to_unit_circle_points(cov: np.ndarray) -> Optional[np.ndarray]:
    """Map a covariance matrix to normalized (x, y) dots inside the unit circle.

    Placeholder: the algorithm will be provided later. Return an ``(N, 2)``
    array with ``hypot(x, y) <= 1`` to draw dots, or ``None`` to leave it blank.
    """
    return None


# ----------------------------------------------------------------------------- data
class CovarianceBuffer:
    """Thread-safe rolling history of covariance matrices for one topic."""

    def __init__(self, fields: List[CovarianceField], history: int):
        self._lock = threading.Lock()
        self._history = history
        self.fields = fields
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self.msg_count = 0
            self.stamps: Deque[float] = deque(maxlen=50)
            self.diagonals: Dict[str, Deque[np.ndarray]] = {f.path: deque(maxlen=self._history) for f in self.fields}
            self.latest: Dict[str, np.ndarray] = {}
            self.not_provided: Dict[str, bool] = {f.path: False for f in self.fields}

    def push(self, msg: Any) -> None:
        matrices = [(f.path, extract_covariance(msg, f)) for f in self.fields]
        with self._lock:
            self.msg_count += 1
            self.stamps.append(time.monotonic())
            for path, matrix in matrices:
                if is_covariance_provided(matrix):
                    self.diagonals[path].append(np.diag(matrix).copy())
                    self.latest[path] = matrix
                    self.not_provided[path] = False
                else:
                    self.not_provided[path] = True

    def snapshot(self):
        with self._lock:
            diags = {p: np.array(d) for p, d in self.diagonals.items() if d}
            span = self.stamps[-1] - self.stamps[0] if len(self.stamps) > 1 else 0.0
            rate = (len(self.stamps) - 1) / span if span > 0 else 0.0
            return self.msg_count, rate, diags, dict(self.latest), dict(self.not_provided)


class BufferStore:
    """Buffers of the selected topics; fed by ROS callbacks or the bag player."""

    def __init__(self, history: int):
        self.history = history
        self.paused = False
        self._lock = threading.Lock()
        self._buffers: Dict[str, CovarianceBuffer] = {}

    def sync(self, topics: List[CovarianceTopic]) -> None:
        with self._lock:
            wanted = {t.name: t for t in topics}
            for name in list(self._buffers):
                if name not in wanted:
                    del self._buffers[name]
            for name, topic in wanted.items():
                self._buffers.setdefault(name, CovarianceBuffer(topic.fields, self.history))

    def get(self, name: str) -> Optional[CovarianceBuffer]:
        with self._lock:
            return self._buffers.get(name)

    def push(self, topic: str, msg: Any) -> None:
        if self.paused:
            return
        buffer = self.get(topic)
        if buffer is not None:
            buffer.push(msg)

    def clear_data(self) -> None:
        with self._lock:
            buffers = list(self._buffers.values())
        for buffer in buffers:
            buffer.clear()


class RosBridge:
    """rclpy nodes for discovery and live subscriptions (spun in a thread)."""

    def __init__(self, store: BufferStore):
        self.store = store
        self._own_init = not rclpy.ok()
        if self._own_init:
            rclpy.init()
        self.discovery_node = rclpy.create_node("rom_covariance_discovery", start_parameter_services=False)
        self.sub_node = rclpy.create_node("rom_covariance_viewer", start_parameter_services=False)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.sub_node)
        self._subs: Dict[str, Any] = {}
        self._discover_lock = threading.Lock()
        threading.Thread(target=self._spin, name="ros_spin", daemon=True).start()

    def _spin(self) -> None:
        try:
            self.executor.spin()
        except Exception:  # executor shut down while waiting
            pass

    def discover(self, timeout_sec: float) -> List[CovarianceTopic]:
        with self._discover_lock:
            return classify_topics(discover_topics(timeout_sec=timeout_sec, node=self.discovery_node))

    def sync(self, topics: List[CovarianceTopic]) -> None:
        wanted = {t.name: t for t in topics}
        for name in list(self._subs):
            if name not in wanted:
                self.sub_node.destroy_subscription(self._subs.pop(name))
        for name, topic in wanted.items():
            if name not in self._subs:
                self._subs[name] = self.sub_node.create_subscription(
                    get_message(topic.msg_type), name,
                    lambda msg, n=name: self.store.push(n, msg), qos_profile_sensor_data,
                )

    def shutdown(self) -> None:
        self.sync([])
        self.executor.shutdown()
        self.sub_node.destroy_node()
        self.discovery_node.destroy_node()
        if self._own_init:
            rclpy.try_shutdown()


class Worker(QtCore.QObject):
    """Runs a callable in a Python thread and returns the result on the GUI thread."""

    done = QtCore.pyqtSignal(object, object)  # (result, error)

    def run(self, fn: Callable[[], Any], callback: Callable[[Any, Optional[Exception]], None]) -> None:
        self.done.connect(callback)

        def target() -> None:
            try:
                self.done.emit(fn(), None)
            except Exception as exc:  # reported on the GUI thread
                self.done.emit(None, exc)

        threading.Thread(target=target, daemon=True).start()


# ----------------------------------------------------------------------------- helpers
def label(text: str = "", name: str = "", wrap: bool = False) -> QtWidgets.QLabel:
    widget = QtWidgets.QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def button(text: str, name: str = "", slot: Optional[Callable] = None, checkable: bool = False) -> QtWidgets.QPushButton:
    widget = QtWidgets.QPushButton(text)
    if name:
        widget.setObjectName(name)
    widget.setCursor(Qt.PointingHandCursor)
    widget.setCheckable(checkable)
    if slot is not None:
        widget.clicked.connect(slot)
    return widget


def repolish(widget: QtWidgets.QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def short_type(msg_type: str) -> str:
    return msg_type.split("/")[-1]


def covariance_summary(topic: CovarianceTopic) -> str:
    if not topic.has_covariance:
        return "No Cov"
    dims = sorted({f.dim for f in topic.fields})
    if len(dims) == 1:
        prefix = f"{len(topic.fields)}× " if len(topic.fields) > 1 else ""
        return f"{prefix}{dims[0]}x{dims[0]} Covariance"
    return " + ".join(f"{f.dim}x{f.dim}" for f in topic.fields) + " Cov"


def fmt_seconds(sec: float) -> str:
    sec = max(sec, 0.0)
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} B"


# ----------------------------------------------------------------------------- widgets
class TopicCard(QtWidgets.QFrame):
    clicked = QtCore.pyqtSignal(str)

    def __init__(self, topic: CovarianceTopic, count_text: str = ""):
        super().__init__()
        self.topic = topic
        self.setObjectName("topicCard")
        self.setProperty("nocov", not topic.has_covariance)
        self.setProperty("selected", False)
        self.setCursor(Qt.PointingHandCursor if topic.has_covariance else Qt.ForbiddenCursor)
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setHorizontalSpacing(12)
        lay.setVerticalSpacing(8)

        name = label(topic.name, "topicName")
        name.setProperty("nocov", not topic.has_covariance)
        lay.addWidget(name, 0, 0)
        if topic.recommended:
            rec = label("☆ REC", "recBadge")
            rec.setToolTip("Recommended: " + ", ".join(topic.matched_keywords))
            lay.addWidget(rec, 0, 1, Qt.AlignRight)
        type_text = short_type(topic.msg_type) + (f"  ·  {count_text}" if count_text else "")
        typ = label(type_text, "topicType")
        typ.setToolTip(topic.msg_type)
        lay.addWidget(typ, 1, 0)
        cov = label(covariance_summary(topic), "topicCov")
        cov.setProperty("nocov", not topic.has_covariance)
        cov.setToolTip("\n".join(f"{f.path}  [{f.dim}x{f.dim}]" for f in topic.fields) or "No covariance field")
        lay.addWidget(cov, 1, 1, Qt.AlignRight)
        lay.setColumnStretch(0, 1)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", selected)
        repolish(self)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self.topic.has_covariance:
            self.clicked.emit(self.topic.name)
        super().mouseReleaseEvent(event)


class Sidebar(QtWidgets.QFrame):
    selection_changed = QtCore.pyqtSignal()
    refresh_requested = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self.setFixedWidth(410)
        self.topics: List[CovarianceTopic] = []
        self.counts: Dict[str, int] = {}
        self.selected: List[str] = []
        self.cards: Dict[str, TopicCard] = {}
        self.filter_mode = "all"

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = self._section(lay, (24, 20, 18, 20))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("((•))", "muted"))
        row.addSpacing(6)
        self.title = label("Discovered Topics", "sectionTitle")
        row.addWidget(self.title)
        row.addStretch(1)
        self.refresh_btn = button("⟳", "icon", self.refresh_requested.emit)
        self.refresh_btn.setToolTip("Re-discover topics")
        row.addWidget(self.refresh_btn)
        head.addLayout(row)

        chips = self._section(lay, (24, 18, 24, 18))
        chips.addWidget(label("☆  HIGHLIGHT RECOMMENDATIONS", "caption"))
        chips.addSpacing(10)
        chip_row = QtWidgets.QHBoxLayout()
        chip_row.setSpacing(8)
        self.chip_group = QtWidgets.QButtonGroup(self)
        for key, text, name in (("all", "All", "chip"), ("rec", "Recommended", "chipRec"), ("cov", "Covariance Only", "chipCov")):
            chip = button(text, name, checkable=True)
            chip.setProperty("filter", key)
            chip.setChecked(key == "all")
            self.chip_group.addButton(chip)
            chip_row.addWidget(chip)
        chip_row.addStretch(1)
        self.chip_group.buttonClicked.connect(self._on_chip)
        chips.addLayout(chip_row)

        search = self._section(lay, (20, 16, 20, 16))
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("⌕  Filter topic name or type...")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        search.addWidget(self.search)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        holder = QtWidgets.QWidget()
        self.list_layout = QtWidgets.QVBoxLayout(holder)
        self.list_layout.setContentsMargins(20, 16, 16, 16)
        self.list_layout.setSpacing(12)
        self.list_layout.addStretch(1)
        self.scroll.setWidget(holder)
        lay.addWidget(self.scroll, 1)

        foot = QtWidgets.QFrame()
        foot.setObjectName("sidebarFoot")
        foot_lay = QtWidgets.QHBoxLayout(foot)
        foot_lay.setContentsMargins(24, 14, 24, 14)
        self.footer = label("", "muted")
        foot_lay.addWidget(self.footer)
        foot_lay.addStretch(1)
        foot_lay.addWidget(button("Clear", "chip", self.clear_selection))
        lay.addWidget(foot)

    def _section(self, parent: QtWidgets.QVBoxLayout, margins) -> QtWidgets.QVBoxLayout:
        frame = QtWidgets.QFrame()
        frame.setObjectName("sidebarSection")
        inner = QtWidgets.QVBoxLayout(frame)
        inner.setContentsMargins(*margins)
        inner.setSpacing(0)
        parent.addWidget(frame)
        return inner

    def set_title(self, text: str, refresh_visible: bool) -> None:
        self.title.setText(text)
        self.refresh_btn.setVisible(refresh_visible)

    def set_topics(self, topics: List[CovarianceTopic], counts: Optional[Dict[str, int]] = None) -> None:
        self.topics, self.counts = topics, counts or {}
        names = {t.name for t in topics if t.has_covariance}
        self.selected = [n for n in self.selected if n in names]
        for card in self.cards.values():
            card.hide()
            self.list_layout.removeWidget(card)
            card.deleteLater()
        self.cards.clear()
        for topic in topics:
            count = self.counts.get(topic.name)
            card = TopicCard(topic, f"{count} msgs" if count is not None else "")
            card.clicked.connect(self.toggle)
            card.set_selected(topic.name in self.selected)
            self.list_layout.insertWidget(self.list_layout.count() - 1, card)
            self.cards[topic.name] = card
        self._apply_filter()

    def _on_chip(self, chip: QtWidgets.QAbstractButton) -> None:
        self.filter_mode = chip.property("filter")
        self._apply_filter()

    def _apply_filter(self) -> None:
        needle = self.search.text().strip().lower()
        shown = 0
        for topic in self.topics:
            visible = (
                (self.filter_mode == "all")
                or (self.filter_mode == "rec" and topic.recommended)
                or (self.filter_mode == "cov" and topic.has_covariance)
            ) and (not needle or needle in topic.name.lower() or needle in topic.msg_type.lower())
            self.cards[topic.name].setVisible(visible)
            shown += visible
        n_cov = sum(t.has_covariance for t in self.topics)
        n_rec = sum(t.recommended for t in self.topics)
        self.footer.setText(f"{shown}/{len(self.topics)} shown · {n_cov} cov · {n_rec} rec · {len(self.selected)} selected")

    def toggle(self, name: str) -> None:
        if name in self.selected:
            self.selected.remove(name)
        else:
            self.selected.append(name)
        self._sync_cards()

    def select(self, names: List[str]) -> None:
        self.selected = [n for n in names if n in self.cards]
        self._sync_cards()

    def clear_selection(self) -> None:
        self.select([])

    def _sync_cards(self) -> None:
        for name, card in self.cards.items():
            card.set_selected(name in self.selected)
        self._apply_filter()
        self.selection_changed.emit()

    def selected_topics(self) -> List[CovarianceTopic]:
        by_name = {t.name: t for t in self.topics}
        return [by_name[n] for n in self.selected if n in by_name]


class PlotCard(QtWidgets.QFrame):
    """Dynamic histogram + unit-circle plot for one topic."""

    def __init__(self, topic: CovarianceTopic, buffer: CovarianceBuffer, source_label: str):
        super().__init__()
        self.topic = topic
        self.buffer = buffer
        self.setObjectName("plotCard")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        head = QtWidgets.QHBoxLayout()
        head.setSpacing(12)
        if topic.recommended:
            head.addWidget(label("☆ REC", "recBadge"))
        head.addWidget(label(topic.name, "plotTitle"))
        head.addWidget(label(topic.msg_type, "topicType"))
        head.addStretch(1)
        self.stats = label("", "topicType")
        head.addWidget(self.stats)
        head.addWidget(label(source_label, "liveChip"))
        lay.addLayout(head)

        self.figure = Figure(figsize=(10, 3.8), facecolor=PANEL)
        grid = self.figure.add_gridspec(1, 2, width_ratios=(2.2, 1))
        self.ax_hist = self.figure.add_subplot(grid[0, 0])
        self.ax_circle = self.figure.add_subplot(grid[0, 1])
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(380)
        self.canvas.setStyleSheet("background: transparent;")
        lay.addWidget(self.canvas)
        self.refresh()

    def refresh(self) -> None:
        count, rate, diags, latest, not_provided = self.buffer.snapshot()
        self.stats.setText(f"{count} msgs  ·  {rate:5.1f} Hz")
        self._draw_histogram(count, diags, not_provided)
        self._draw_circle(latest)
        self.figure.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.14, wspace=0.12)
        self.canvas.draw_idle()

    @staticmethod
    def _style(ax) -> None:
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.grid(color=BORDER, linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)

    def _draw_histogram(self, count, diags, not_provided) -> None:
        ax = self.ax_hist
        ax.cla()
        self._style(ax)
        ax.set_title("variance histogram (rolling window)", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("log10(variance)  [covariance diagonal]", color=MUTED, fontsize=9)
        ax.set_ylabel("count", color=MUTED, fontsize=9)
        notes = []
        for i, f in enumerate(self.topic.fields):
            values = diags.get(f.path)
            positive = values[values > 0] if values is not None else np.empty(0)
            if positive.size:
                ax.hist(np.log10(positive), bins=30, alpha=0.65, color=FIELD_COLORS[i % len(FIELD_COLORS)],
                        label=f"{f.path} (n={len(values)})")
            elif not_provided.get(f.path):
                notes.append(f"{f.path}: not provided")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.85, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
        if count == 0:
            notes.append("waiting for messages...")
        if notes:
            has_data = bool(ax.patches)
            ax.text(0.01 if has_data else 0.5, 0.97 if has_data else 0.5, "\n".join(notes), transform=ax.transAxes,
                    ha="left" if has_data else "center", va="top" if has_data else "center", color=MUTED, fontsize=8)

    def _draw_circle(self, latest) -> None:
        ax = self.ax_circle
        ax.cla()
        self._style(ax)
        ax.set_title("normalized covariance (unit circle)", color=TEXT, fontsize=10, loc="left")
        theta = np.linspace(0.0, 2.0 * np.pi, 256)
        ax.plot(np.cos(theta), np.sin(theta), color=CYAN_DARK, linewidth=1.5)
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.set_aspect("equal")
        drawn = False
        for i, f in enumerate(self.topic.fields):
            if f.path not in latest:
                continue
            points = covariance_to_unit_circle_points(latest[f.path])
            if points is not None and len(points):
                ax.scatter(points[:, 0], points[:, 1], s=12, color=FIELD_COLORS[i % len(FIELD_COLORS)], label=f.path)
                drawn = True
        if not drawn:
            ax.text(0, 0, "algorithm pending", ha="center", va="center", color=MUTED, fontsize=9)


class EmptyState(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(80, 40, 80, 40)
        lay.addStretch(1)
        icon = label("📈", "emptyIcon")
        icon.setFixedSize(84, 84)
        icon.setAlignment(Qt.AlignCenter)
        lay.addWidget(icon, 0, Qt.AlignHCenter)
        lay.addSpacing(26)
        self.title = label("", "emptyTitle")
        self.title.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.title)
        lay.addSpacing(14)
        self.text = label("", "emptyText", wrap=True)
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setTextFormat(Qt.RichText)
        self.text.setFixedWidth(720)
        lay.addWidget(self.text, 0, Qt.AlignHCenter)
        lay.addSpacing(30)
        self.action = button("", "primary")
        lay.addWidget(self.action, 0, Qt.AlignHCenter)
        lay.addStretch(1)
        self._slot: Optional[Callable] = None

    def configure(self, title: str, text: str, action_text: str, slot: Callable) -> None:
        self.title.setText(title)
        self.text.setText(text)
        self.text.setMinimumHeight(self.text.heightForWidth(self.text.width()) + 8)
        self.action.setText(action_text)
        if self._slot is not None:
            self.action.clicked.disconnect(self._slot)
        self.action.clicked.connect(slot)
        self._slot = slot


def code(text: str) -> str:
    return f'<span style="font-family:{MONO}; color:{CYAN};">{text}</span>'


# ----------------------------------------------------------------------------- main window
class CovarianceVisualizer(QtWidgets.QMainWindow):
    def __init__(self, timeout_sec: float = 2.0, history: int = 200, mode: str = "live", bag: Optional[str] = None):
        super().__init__()
        self.timeout_sec = timeout_sec
        self.store = BufferStore(history)
        self.bridge = RosBridge(self.store)
        self.recorder = BagRecorder()
        self.mode = ""
        self.bags: Dict[str, BagSource] = {}
        self.player: Optional[BagPlayer] = None
        self.plot_cards: Dict[str, PlotCard] = {}
        self._discovering = False
        self._slider_dragging = False

        self.setWindowTitle("ROS 2 Covariance Visualizer")
        root = QtWidgets.QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        lay = QtWidgets.QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_header())

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(0)
        self.sidebar = Sidebar()
        self.sidebar.selection_changed.connect(self._on_selection)
        self.sidebar.refresh_requested.connect(self.discover)
        body.addWidget(self.sidebar)
        body.addWidget(self._build_main(), 1)
        lay.addLayout(body, 1)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(REFRESH_MS)

        self.set_mode(mode)
        if bag and mode in BAG_KIND:
            QtCore.QTimer.singleShot(300, lambda: self.load_bag(bag))

    # ---------------------------------------------------------------- layout
    def _build_header(self) -> QtWidgets.QWidget:
        header = QtWidgets.QFrame()
        header.setObjectName("header")
        lay = QtWidgets.QHBoxLayout(header)
        lay.setContentsMargins(28, 18, 28, 18)
        lay.setSpacing(16)

        logo = label("∿", "logo")
        logo.setFixedSize(48, 48)
        logo.setAlignment(Qt.AlignCenter)
        lay.addWidget(logo)

        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(label("ROS 2 Covariance Visualizer", "title"))
        badge = label("Humble & Jazzy", "badge")
        badge.setToolTip(f"ROS_DISTRO = {ros_distro() or 'unknown'}")
        row.addWidget(badge)
        row.addStretch(1)
        titles.addLayout(row)
        titles.addWidget(label("Real-time Matrix Diagnostics & Dynamic Geometry Analysis", "subtitle"))
        lay.addLayout(titles)
        lay.addStretch(1)

        mode_bar = QtWidgets.QFrame()
        mode_bar.setObjectName("modeBar")
        mode_lay = QtWidgets.QHBoxLayout(mode_bar)
        mode_lay.setContentsMargins(5, 5, 5, 5)
        mode_lay.setSpacing(4)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_buttons: Dict[str, QtWidgets.QPushButton] = {}
        for key, text in MODES:
            btn = button(text, "mode", lambda _c=False, k=key: self.set_mode(k), checkable=True)
            self.mode_group.addButton(btn)
            self.mode_buttons[key] = btn
            mode_lay.addWidget(btn)
        lay.addWidget(mode_bar)
        lay.addSpacing(12)

        domain = os.environ.get("ROS_DOMAIN_ID", "0") or "0"
        pill = label(f'<span style="color:{GREEN};">●</span>&nbsp; ROS_DOMAIN_ID: {domain}', "pill")
        pill.setTextFormat(Qt.RichText)
        lay.addWidget(pill)
        self.pause_btn = button("❚❚  Pause Stream", "green", self.toggle_pause)
        lay.addWidget(self.pause_btn)
        lay.addWidget(button("</>  Python Scripts", "outline", self.show_scripts))
        return header

    def _build_main(self) -> QtWidgets.QWidget:
        main = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(main)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(20)

        self.toolbar = QtWidgets.QFrame()
        self.toolbar.setObjectName("toolbar")
        bar = QtWidgets.QHBoxLayout(self.toolbar)
        bar.setContentsMargins(20, 14, 20, 14)
        bar.setSpacing(14)
        self.tool_stack = QtWidgets.QStackedWidget()
        self.tool_stack.addWidget(self._build_live_tools())
        self.tool_stack.addWidget(self._build_bag_tools())
        self.tool_stack.addWidget(self._build_record_tools())
        bar.addWidget(self.tool_stack)
        lay.addWidget(self.toolbar)

        self.content = QtWidgets.QStackedWidget()
        self.empty = EmptyState()
        self.content.addWidget(self.empty)

        self.plots_scroll = QtWidgets.QScrollArea()
        self.plots_scroll.setWidgetResizable(True)
        holder = QtWidgets.QWidget()
        self.plots_layout = QtWidgets.QVBoxLayout(holder)
        self.plots_layout.setContentsMargins(0, 0, 8, 0)
        self.plots_layout.setSpacing(20)
        self.plots_layout.addStretch(1)
        self.plots_scroll.setWidget(holder)
        self.content.addWidget(self.plots_scroll)
        lay.addWidget(self.content, 1)
        return main

    def _build_live_tools(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        self.live_status = label("", "muted")
        self.live_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lay.addWidget(self.live_status, 1)
        lay.addWidget(button("☆  Select Recommended", "chipRec", self.auto_select))
        return w

    def _build_bag_tools(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        lay.addWidget(button("📂  Open Bag…", "outline", self.open_bag_dialog))
        self.bag_label = label("No bag loaded", "topicType")
        self.bag_label.setMinimumWidth(160)
        self.bag_label.setMaximumWidth(380)
        lay.addWidget(self.bag_label)
        lay.addSpacing(8)
        self.play_btn = button("▶  Play", "primary", self.toggle_play)
        self.play_btn.setMinimumWidth(120)
        lay.addWidget(self.play_btn)
        lay.addWidget(button("⟲", "chip", self.restart_bag))
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_slider_dragging", True))
        self.slider.sliderReleased.connect(self._on_slider_released)
        lay.addWidget(self.slider, 1)
        self.time_label = label("00:00.0 / 00:00.0", "topicType")
        lay.addWidget(self.time_label)
        self.speed = QtWidgets.QComboBox()
        for s in ("0.25x", "0.5x", "1x", "2x", "4x", "8x", "16x"):
            self.speed.addItem(s, float(s[:-1]))
        self.speed.setCurrentText("1x")
        self.speed.currentIndexChanged.connect(lambda: self.player and self.player.set_speed(self.speed.currentData()))
        lay.addWidget(self.speed)
        return w

    def _build_record_tools(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        lay.addWidget(label("Output", "caption"))
        self.record_path = QtWidgets.QLineEdit()
        self.record_path.setMinimumWidth(240)
        lay.addWidget(self.record_path, 1)
        lay.addWidget(button("Browse…", "chip", self.browse_record_dir))
        self.record_btn = button("●  Start Recording", "danger", self.toggle_record)
        self.record_btn.setMinimumWidth(190)
        lay.addWidget(self.record_btn)
        self.rec_chip = label("", "recChip")
        self.rec_chip.hide()
        lay.addWidget(self.rec_chip)
        self.record_status = label("Records the selected topics with ros2 bag record.", "muted")
        self.record_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        lay.addWidget(self.record_status, 1)
        return w

    # ---------------------------------------------------------------- modes
    def set_mode(self, mode: str) -> None:
        if mode == self.mode:
            self.mode_buttons[mode].setChecked(True)
            return
        if self.recorder.running:
            answer = QtWidgets.QMessageBox.question(self, "Recording", "Stop the running recording and switch mode?")
            if answer != QtWidgets.QMessageBox.Yes:
                self.mode_buttons[self.mode].setChecked(True)
                return
            self.toggle_record()
        self._stop_player()
        self.bridge.sync([])
        self.sidebar.clear_selection()
        self.sidebar.set_topics([])
        self.mode = mode
        self.mode_buttons[mode].setChecked(True)
        self.store.paused = False
        self._update_pause_button()

        if mode in BAG_KIND:
            self.tool_stack.setCurrentIndex(1)
            self.sidebar.set_title("Bag Topics", refresh_visible=False)
            if mode in self.bags:
                self._show_bag(self.bags[mode])
            else:
                self.bag_label.setText("No bag loaded")
                self._update_bag_controls()
        else:
            self.tool_stack.setCurrentIndex(2 if mode == "record" else 0)
            self.sidebar.set_title("Discovered Topics", refresh_visible=True)
            if mode == "record" and not self.recorder.running:
                stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.record_path.setText(str(Path.home() / "rosbags" / f"covariance_{stamp}"))
            self.discover()
        self._on_selection()

    def _is_live(self) -> bool:
        return self.mode in ("live", "record")

    # ---------------------------------------------------------------- live discovery
    def discover(self) -> None:
        if not self._is_live() or self._discovering:
            return
        self._discovering = True
        self.sidebar.refresh_btn.setEnabled(False)
        self.live_status.setText(f"Discovering ROS 2 graph ({self.timeout_sec:.1f}s)…")
        mode = self.mode
        self._worker = Worker()
        self._worker.run(lambda: self.bridge.discover(self.timeout_sec), lambda r, e: self._on_discovered(mode, r, e))

    def _on_discovered(self, mode: str, topics, error) -> None:
        self._discovering = False
        self.sidebar.refresh_btn.setEnabled(True)
        if mode != self.mode:
            return
        if error is not None:
            self.live_status.setText(f"Discovery failed: {error}")
            return
        self.sidebar.set_topics(topics)
        n_cov = sum(t.has_covariance for t in topics)
        n_rec = sum(t.recommended for t in topics)
        self.live_status.setText(
            f"{len(topics)} topics on ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0') or '0'}  ·  "
            f"{n_cov} with covariance  ·  {n_rec} recommended"
        )
        self._on_selection()

    # ---------------------------------------------------------------- bag mode
    def open_bag_dialog(self) -> None:
        if self.mode == "ros1bag":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open ROS 1 bag", str(Path.home()), "ROS 1 bag (*.bag)")
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open ROS 2 bag (select metadata.yaml, .db3 or .mcap)", str(Path.home()),
                "ROS 2 bag (metadata.yaml *.db3 *.mcap);;All files (*)",
            )
        if path:
            self.load_bag(path)

    def load_bag(self, path: str) -> None:
        if self.mode not in BAG_KIND:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            source = open_bag(Path(path), BAG_KIND[self.mode])
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Cannot open bag", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._stop_player()
        self.sidebar.clear_selection()
        self.bags[self.mode] = source
        self._show_bag(source)

    def _show_bag(self, source: BagSource) -> None:
        self.bag_label.setText(source.path.name)
        self.bag_label.setToolTip(str(source.path))
        self.sidebar.set_topics(source.classified_topics(), {t.name: t.message_count for t in source.topics})
        self.player = BagPlayer(source, [], self.store.push, on_reset=self.store.clear_data)
        self.player.set_speed(self.speed.currentData())
        self._update_bag_controls()
        self._on_selection()

    def _stop_player(self) -> None:
        if self.player is not None:
            self.player.stop()
            self.player = None

    def toggle_play(self) -> None:
        if self.player is None:
            return
        if self.player.playing:
            self.player.pause()
        elif self.sidebar.selected:
            self.player.play()
        else:
            QtWidgets.QMessageBox.information(self, "No topic selected", "Select at least one covariance topic first.")
        self._update_bag_controls()

    def restart_bag(self) -> None:
        if self.player is not None:
            self.player.seek(self.player.source.start_ns)

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        if self.player is not None:
            src = self.player.source
            self.player.seek(src.start_ns + int(src.duration_ns * self.slider.value() / 1000))

    def _update_bag_controls(self) -> None:
        player = self.player
        has_bag = player is not None
        for widget in (self.play_btn, self.slider, self.speed):
            widget.setEnabled(has_bag)
        if not has_bag:
            self.time_label.setText("00:00.0 / 00:00.0")
            self.slider.setValue(0)
            self.play_btn.setText("▶  Play")
            return
        src = player.source
        elapsed = (player.position_ns - src.start_ns) / 1e9
        self.time_label.setText(f"{fmt_seconds(elapsed)} / {fmt_seconds(src.duration_ns / 1e9)}")
        if not self._slider_dragging and src.duration_ns:
            self.slider.setValue(int(1000 * (player.position_ns - src.start_ns) / src.duration_ns))
        self.play_btn.setText("❚❚  Pause" if player.playing else ("⟲  Replay" if player.finished else "▶  Play"))
        if player.error:
            self.bag_label.setText(f"Error: {player.error}")

    # ---------------------------------------------------------------- record mode
    def browse_record_dir(self) -> None:
        parent = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose parent folder", str(Path.home()))
        if parent:
            self.record_path.setText(str(Path(parent) / Path(self.record_path.text()).name))

    def toggle_record(self) -> None:
        if self.recorder.running:
            self._finish_record(self.recorder.stop())
            return
        topics = self.sidebar.selected
        if not topics:
            QtWidgets.QMessageBox.information(self, "No topic selected", "Select the topics to record first.")
            return
        try:
            self.recorder.start(topics, Path(self.record_path.text()))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Cannot start recording", str(exc))
            return
        self.record_btn.setText("■  Stop Recording")
        self.record_btn.setObjectName("primary")
        repolish(self.record_btn)
        self.record_path.setEnabled(False)
        self.rec_chip.show()

    def _finish_record(self, exit_code: Optional[int]) -> None:
        self.record_btn.setText("●  Start Recording")
        self.record_btn.setObjectName("danger")
        repolish(self.record_btn)
        self.rec_chip.hide()
        self.record_path.setEnabled(True)
        if exit_code == 0:
            msg = f"Saved {self.recorder.output} ({fmt_bytes(self.recorder.size_bytes())})"
        else:
            msg = f"Recorder exited with code {exit_code}: " + " | ".join(self.recorder.log[-2:])
        self.record_status.setText(msg)
        self.record_status.setToolTip("\n".join(self.recorder.log[-20:]))
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.record_path.setText(str(Path(self.record_path.text()).parent / f"covariance_{stamp}"))

    def _update_record_status(self) -> None:
        if not self.recorder.running:
            if self.recorder.process is not None and self.rec_chip.isVisible():
                self._finish_record(self.recorder.process.returncode)  # exited by itself
            return
        self.rec_chip.setText(f"● REC  {fmt_seconds(self.recorder.elapsed_sec)}")
        self.record_status.setText(f"{len(self.recorder.topics)} topic(s) · {fmt_bytes(self.recorder.size_bytes())}")

    # ---------------------------------------------------------------- selection / plots
    def auto_select(self) -> None:
        recommended = [t.name for t in self.sidebar.topics if t.recommended]
        if not recommended:
            recommended = [t.name for t in self.sidebar.topics if t.has_covariance][:1]
        self.sidebar.select(recommended)

    def _on_selection(self) -> None:
        topics = self.sidebar.selected_topics()
        self.store.sync(topics)
        if self._is_live():
            self.bridge.sync(topics)
        elif self.player is not None:
            self.player.set_topics([t.name for t in topics])

        source_label = {"live": "LIVE", "record": "LIVE", "ros2bag": "ROS 2 BAG", "ros1bag": "ROS 1 BAG"}.get(self.mode, "")
        wanted = [t.name for t in topics]
        for name in list(self.plot_cards):
            if name not in wanted:
                card = self.plot_cards.pop(name)
                card.hide()
                self.plots_layout.removeWidget(card)
                card.deleteLater()
        for topic in topics:
            if topic.name not in self.plot_cards:
                card = PlotCard(topic, self.store.get(topic.name), source_label)
                self.plots_layout.insertWidget(self.plots_layout.count() - 1, card)
                self.plot_cards[topic.name] = card

        if topics:
            self.content.setCurrentWidget(self.plots_scroll)
        else:
            self._configure_empty_state()
            self.content.setCurrentWidget(self.empty)

    def _configure_empty_state(self) -> None:
        types = (f"({code('geometry_msgs/msg/PoseWithCovarianceStamped')}, {code('nav_msgs/msg/Odometry')}, "
                 f"or {code('sensor_msgs/msg/Imu')})")
        hint = "Highlighting automatically targets recommended EKF, Cartographer, IMU, AMCL and Nav2 topics."
        if self.mode in BAG_KIND and self.mode not in self.bags:
            kind = "ROS 1 .bag file" if self.mode == "ros1bag" else "ROS 2 bag (folder, .db3 or .mcap)"
            self.empty.configure(
                "Open a Bag to Start Visualizing",
                f"Load a {kind}. Its topics containing covariance data {types} are listed in the sidebar. {hint}",
                "Open Bag…", self.open_bag_dialog,
            )
            return
        title = "Select Topics to Record" if self.mode == "record" else "Select a Topic to Start Visualizing"
        self.empty.configure(
            title,
            f"Choose a ROS 2 topic containing covariance data {types} from the sidebar. {hint}",
            "Auto-Select Recommended Topic", self.auto_select,
        )

    # ---------------------------------------------------------------- header actions
    def toggle_pause(self) -> None:
        if self.mode in BAG_KIND:
            self.toggle_play()
        else:
            self.store.paused = not self.store.paused
        self._update_pause_button()

    def _update_pause_button(self) -> None:
        if self.mode in BAG_KIND:
            paused = self.player is None or not self.player.playing
            self.pause_btn.setEnabled(self.player is not None)
        else:
            paused = self.store.paused
            self.pause_btn.setEnabled(True)
        self.pause_btn.setText("▶  Resume Stream" if paused else "❚❚  Pause Stream")

    def show_scripts(self) -> None:
        here = Path(__file__).resolve().parent
        text = f"""# Folder: {here}
source /opt/ros/{ros_distro() or 'humble'}/setup.bash

# GUI
python3 covariance_viewer.py                      # live mode
python3 covariance_viewer.py --mode ros2bag --bag <bag_folder>
python3 covariance_viewer.py --mode ros1bag --bag <file.bag>
python3 covariance_viewer.py --mode record

# CLI
python3 topic_checker.py -v
python3 covariance_topic_checker.py --recommended

# Python modules
from topic_checker import discover_topics, find_topics_by_type
from covariance_topic_checker import discover_covariance_topics, extract_covariance
from bag_tools import open_bag, BagPlayer, BagRecorder

# Unit-circle algorithm hook (covariance_viewer.py)
covariance_to_unit_circle_points(cov) -> np.ndarray (N, 2) | None
"""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Python Scripts")
        dialog.resize(820, 560)
        lay = QtWidgets.QVBoxLayout(dialog)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.setSpacing(16)
        edit = QtWidgets.QPlainTextEdit(text)
        edit.setReadOnly(True)
        lay.addWidget(edit)
        lay.addWidget(button("Close", "outline", dialog.accept), 0, Qt.AlignRight)
        dialog.exec_()

    # ---------------------------------------------------------------- timer / close
    def _tick(self) -> None:
        if self.mode in BAG_KIND:
            self._update_bag_controls()
            self._update_pause_button()
        if self.mode == "record":
            self._update_record_status()
        if self.store.paused:
            return
        for card in self.plot_cards.values():
            if not card.visibleRegion().isEmpty():
                card.refresh()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.recorder.running:
            self.recorder.stop()
        self._stop_player()
        self.timer.stop()
        self.bridge.shutdown()
        super().closeEvent(event)


def create_app() -> QtWidgets.QApplication:
    # Scale px-based styles on HiDPI screens (e.g. Xft.dpi 192 on 4K/3K panels).
    QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    return app


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ROS 2 covariance visualizer (live / ROS 2 bag / ROS 1 bag / record).")
    parser.add_argument("--mode", choices=[m for m, _ in MODES], default="live")
    parser.add_argument("--bag", help="bag to open in ros2bag / ros1bag mode")
    parser.add_argument("--timeout", type=float, default=2.0, help="topic discovery wait in seconds")
    parser.add_argument("--history", type=int, default=200, help="messages kept per topic for the histogram")
    args = parser.parse_args(argv)

    app = create_app()
    window = CovarianceVisualizer(args.timeout, args.history, args.mode, args.bag)
    window.showMaximized()
    # Let Ctrl+C in the terminal close the window.
    import signal

    signal.signal(signal.SIGINT, lambda *_: window.close())
    keepalive = QtCore.QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(250)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

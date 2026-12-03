"""Bag sources, a real-time bag player and a ``ros2 bag record`` wrapper.

- ``Ros2BagSource``: ROS 2 bag folder / ``metadata.yaml`` / ``.db3`` / ``.mcap`` (rosbag2_py)
- ``Ros1BagSource``: ROS 1 ``.bag`` file (pure Python ``rosbags``: ``pip install rosbags``)
- ``BagPlayer``: replays selected topics at bag time x speed in a background thread
- ``BagRecorder``: records topics to a ROS 2 bag via ``ros2 bag record``

Importable module:
    from bag_tools import open_bag, BagPlayer, BagRecorder
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import yaml

from covariance_topic_checker import CovarianceTopic, classify_topics
from topic_checker import TopicInfo

BagMessage = Tuple[str, int, Any]  # (topic, timestamp_ns, deserialized message)


@dataclass
class BagTopic:
    name: str
    msg_type: str
    message_count: int


class BagSource(ABC):
    kind = "bag"

    def __init__(self, path: Path):
        self.path = path
        self.topics: List[BagTopic] = []
        self.start_ns = 0
        self.end_ns = 0

    @property
    def duration_ns(self) -> int:
        return max(self.end_ns - self.start_ns, 0)

    def message_count(self, topic: str) -> int:
        return next((t.message_count for t in self.topics if t.name == topic), 0)

    def classified_topics(self) -> List[CovarianceTopic]:
        infos = [TopicInfo(name=t.name, types=[t.msg_type], publisher_count=0) for t in self.topics]
        return classify_topics(infos)

    @abstractmethod
    def messages(self, topic_names: Sequence[str], start_ns: Optional[int] = None) -> Iterator[BagMessage]:
        """Yield messages of ``topic_names`` in time order from ``start_ns``."""


class Ros2BagSource(BagSource):
    kind = "ros2"

    def __init__(self, path: Path):
        import rosbag2_py

        self._rosbag2 = rosbag2_py
        path = Path(path).expanduser().resolve()
        if path.is_file() and (path.name == "metadata.yaml" or (path.parent / "metadata.yaml").exists()):
            path = path.parent
        super().__init__(path)
        self.storage_id = self._detect_storage_id(path)
        meta = rosbag2_py.Info().read_metadata(str(path), self.storage_id)
        self.start_ns = _to_ns(meta.starting_time)
        self.end_ns = self.start_ns + _to_ns(meta.duration)
        self.topics = [
            BagTopic(t.topic_metadata.name, t.topic_metadata.type, t.message_count)
            for t in meta.topics_with_message_count
        ]

    @staticmethod
    def _detect_storage_id(path: Path) -> str:
        if path.is_dir():
            meta_file = path / "metadata.yaml"
            if not meta_file.exists():
                raise FileNotFoundError(f"{path} has no metadata.yaml (not a ROS 2 bag folder)")
            with open(meta_file, "r", encoding="utf-8") as stream:
                info = yaml.safe_load(stream)["rosbag2_bagfile_information"]
            return info.get("storage_identifier", "sqlite3")
        if path.suffix == ".mcap":
            return "mcap"
        if path.suffix == ".db3":
            return "sqlite3"
        raise ValueError(f"Unsupported ROS 2 bag: {path}")

    def messages(self, topic_names: Sequence[str], start_ns: Optional[int] = None) -> Iterator[BagMessage]:
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        rb = self._rosbag2
        reader = rb.SequentialReader()
        reader.open(rb.StorageOptions(uri=str(self.path), storage_id=self.storage_id), rb.ConverterOptions("cdr", "cdr"))
        types = {t.name: t.type for t in reader.get_all_topics_and_types()}
        classes = {name: get_message(types[name]) for name in topic_names if name in types}
        if not classes:
            return
        reader.set_filter(rb.StorageFilter(topics=list(classes)))
        if start_ns is not None and start_ns > self.start_ns:
            reader.seek(int(start_ns))
        while reader.has_next():
            topic, data, stamp = reader.read_next()
            if topic in classes:
                yield topic, stamp, deserialize_message(data, classes[topic])


class Ros1BagSource(BagSource):
    kind = "ros1"

    def __init__(self, path: Path):
        try:
            from rosbags.highlevel import AnyReader
        except ImportError as exc:
            raise ImportError("ROS 1 bag mode needs the 'rosbags' package: pip install rosbags") from exc
        self._any_reader = AnyReader
        super().__init__(Path(path).expanduser().resolve())
        with AnyReader([self.path]) as reader:
            self.start_ns = reader.start_time
            self.end_ns = reader.end_time
            counts: Dict[Tuple[str, str], int] = {}
            for conn in reader.connections:
                key = (conn.topic, conn.msgtype)
                counts[key] = counts.get(key, 0) + conn.msgcount
        self.topics = [BagTopic(name, msg_type, n) for (name, msg_type), n in sorted(counts.items())]

    def messages(self, topic_names: Sequence[str], start_ns: Optional[int] = None) -> Iterator[BagMessage]:
        wanted = set(topic_names)
        with self._any_reader([self.path]) as reader:
            conns = [c for c in reader.connections if c.topic in wanted]
            if not conns:
                return
            for conn, stamp, raw in reader.messages(connections=conns, start=start_ns):
                yield conn.topic, stamp, reader.deserialize(raw, conn.msgtype)


def open_bag(path: Path, kind: str) -> BagSource:
    return Ros1BagSource(path) if kind == "ros1" else Ros2BagSource(path)


def _to_ns(value: Any) -> int:
    """rosbag2_py returns datetime / timedelta (Humble) or plain ns (newer)."""
    if hasattr(value, "nanoseconds"):
        return int(value.nanoseconds)
    if hasattr(value, "total_seconds"):
        if hasattr(value, "days"):  # timedelta
            return (value.days * 86400 + value.seconds) * 10**9 + value.microseconds * 1000
        return int(round(value.timestamp() * 1e6)) * 1000  # datetime
    return int(value)


class BagPlayer:
    """Replays topics of a ``BagSource`` at ``speed`` x bag time in a thread.

    ``on_message(topic, msg)`` is called from the player thread.
    ``on_reset()`` is called after a seek so consumers can drop old data.
    """

    def __init__(
        self,
        source: BagSource,
        topic_names: Sequence[str],
        on_message: Callable[[str, Any], None],
        on_reset: Optional[Callable[[], None]] = None,
    ):
        self.source = source
        self.on_message = on_message
        self.on_reset = on_reset
        self.position_ns = source.start_ns
        self.speed = 1.0
        self.finished = False
        self.error: Optional[str] = None
        self._topics = list(topic_names)
        self._cond = threading.Condition()
        self._playing = False
        self._stop = False
        self._seek_to: Optional[int] = None
        self._regen = False
        self._reanchor = True
        self._thread = threading.Thread(target=self._run, name="bag_player", daemon=True)
        self._thread.start()

    @property
    def playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        with self._cond:
            if self.finished:
                self._seek_to = self.source.start_ns
            self._playing = True
            self._reanchor = True
            self._cond.notify_all()

    def pause(self) -> None:
        with self._cond:
            self._playing = False
            self._cond.notify_all()

    def seek(self, t_ns: int) -> None:
        with self._cond:
            self._seek_to = min(max(int(t_ns), self.source.start_ns), self.source.end_ns)
            self._cond.notify_all()

    def set_speed(self, speed: float) -> None:
        with self._cond:
            self.speed = max(float(speed), 1e-3)
            self._reanchor = True
            self._cond.notify_all()

    def set_topics(self, topic_names: Sequence[str]) -> None:
        with self._cond:
            self._topics = list(topic_names)
            self._regen = True
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        gen: Optional[Iterator[BagMessage]] = None
        pending: Optional[BagMessage] = None
        delivered = False  # a message at ``position_ns`` was already delivered
        anchor_wall = anchor_bag = 0.0
        while True:
            with self._cond:
                while not self._stop and self._seek_to is None and not self._playing:
                    self._cond.wait()
                if self._stop:
                    return
                if self._seek_to is not None:
                    self.position_ns, self._seek_to = self._seek_to, None
                    gen, pending, self.finished, self._reanchor = None, None, False, True
                    delivered = False
                    if self.on_reset:
                        self.on_reset()
                    if not self._playing:
                        continue
                if self._regen:
                    gen, pending, self._regen, self._reanchor = None, None, False, True
                if self._reanchor:
                    anchor_wall, anchor_bag, self._reanchor = time.monotonic(), self.position_ns, False
                speed, topics = self.speed, self._topics

            try:
                if gen is None:
                    gen = self.source.messages(topics, self.position_ns + (1 if delivered else 0))
                if pending is None:
                    pending = next(gen)
            except StopIteration:
                with self._cond:
                    self._playing, self.finished, gen = False, True, None
                    self.position_ns = self.source.end_ns
                continue
            except Exception as exc:  # surfaced to the GUI via ``error``
                with self._cond:
                    self.error, self._playing, gen, pending = str(exc), False, None, None
                continue

            topic, stamp, msg = pending
            delay = anchor_wall + (stamp - anchor_bag) / 1e9 / speed - time.monotonic()
            if delay > 0:
                with self._cond:
                    self._cond.wait(min(delay, 0.05))
                continue
            self.on_message(topic, msg)
            self.position_ns = stamp
            pending, delivered = None, True


class BagRecorder:
    """Thin wrapper around ``ros2 bag record -o <output> <topics...>``."""

    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.output: Optional[Path] = None
        self.topics: List[str] = []
        self.started_at = 0.0
        self.log: List[str] = []

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self.started_at if self.running else 0.0

    def start(self, topics: Sequence[str], output: Path, extra_args: Sequence[str] = ()) -> None:
        if self.running:
            raise RuntimeError("Recorder is already running")
        if not topics:
            raise ValueError("Select at least one topic to record")
        if shutil.which("ros2") is None:
            raise FileNotFoundError("'ros2' not found. Source ROS 2 first.")
        output = Path(output).expanduser()
        if output.exists():
            raise FileExistsError(f"{output} already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.output, self.topics, self.log = output, list(topics), []
        self.process = subprocess.Popen(
            ["ros2", "bag", "record", "-o", str(output), *extra_args, *self.topics],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.started_at = time.monotonic()
        threading.Thread(target=self._read_log, daemon=True).start()

    def _read_log(self) -> None:
        proc = self.process
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.log.append(line.rstrip())
            del self.log[:-200]

    def stop(self, timeout_sec: float = 10.0) -> Optional[int]:
        """Stop with SIGINT so the bag metadata is written. Returns exit code."""
        proc = self.process
        if proc is None:
            return None
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5.0)
        return proc.returncode

    def size_bytes(self) -> int:
        if self.output is None or not self.output.exists():
            return 0
        return sum(f.stat().st_size for f in self.output.rglob("*") if f.is_file())

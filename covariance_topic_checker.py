"""Find ROS 2 topics whose messages carry covariance matrices (Humble / Jazzy).

Built on top of ``topic_checker``. Covariance fields are found by message
introspection, so any type with a ``*covariance`` ``double[N*N]`` field works
(``nav_msgs/msg/Odometry``, ``sensor_msgs/msg/Imu``,
``geometry_msgs/msg/PoseWithCovarianceStamped``, ``sensor_msgs/msg/NavSatFix``...).

Importable module:
    from covariance_topic_checker import discover_covariance_topics, extract_covariance

CLI:
    source /opt/ros/humble/setup.bash   # or /opt/ros/jazzy/setup.bash
    python3 covariance_topic_checker.py [--timeout 2.0] [--recommended]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from rosidl_runtime_py.utilities import get_message

from topic_checker import TopicInfo, check_distro, discover_topics, ros_distro

RECOMMENDED_KEYWORDS: Tuple[str, ...] = (
    "robot_localization",
    "ekf",
    "ukf",
    "filtered",
    "cartographer",
    "amcl",
    "nav2",
    "localization",
    "imu",
    "odom",
    "gps",
    "navsat",
)

_FLOAT_ARRAY = re.compile(r"^(?:double|float|float64|float32)\[(\d+)\]$")
_MAX_DEPTH = 4


@dataclass(frozen=True)
class CovarianceField:
    path: str  # attribute path inside the message, e.g. "pose.covariance"
    dim: int  # matrix is dim x dim


@dataclass
class CovarianceTopic:
    topic: TopicInfo
    msg_type: str
    fields: List[CovarianceField]
    matched_keywords: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.topic.name

    @property
    def recommended(self) -> bool:
        return bool(self.matched_keywords)

    @property
    def has_covariance(self) -> bool:
        return bool(self.fields)


@lru_cache(maxsize=None)
def covariance_fields(msg_type: str) -> Tuple[CovarianceField, ...]:
    """Return all covariance matrix fields of ``msg_type`` (recursive)."""
    return tuple(_collect_fields(msg_type, "", 0))


def _collect_fields(msg_type: str, prefix: str, depth: int) -> List[CovarianceField]:
    if depth > _MAX_DEPTH:
        return []
    try:
        cls = get_message(msg_type)
    except (AttributeError, ModuleNotFoundError, ValueError):
        return []
    found: List[CovarianceField] = []
    for name, ftype in cls.get_fields_and_field_types().items():
        path = f"{prefix}{name}"
        match = _FLOAT_ARRAY.match(ftype)
        if match:
            size = int(match.group(1))
            dim = math.isqrt(size)
            if "covariance" in name.lower() and dim * dim == size:
                found.append(CovarianceField(path, dim))
        elif "/" in ftype and "<" not in ftype and "[" not in ftype:
            found.extend(_collect_fields(ftype, f"{path}.", depth + 1))
    return found


def match_recommended(topic: TopicInfo, keywords: Sequence[str] = RECOMMENDED_KEYWORDS) -> List[str]:
    """Keywords found in the topic name or in its publisher node names."""
    haystack = " ".join([topic.name, *topic.publisher_nodes]).lower()
    return [k for k in keywords if k in haystack]


def classify_topics(
    topics: Sequence[TopicInfo], keywords: Sequence[str] = RECOMMENDED_KEYWORDS
) -> List[CovarianceTopic]:
    """Classify every topic. Only covariance topics can be recommended.

    Order: recommended, other covariance topics, topics without covariance.
    """
    result: List[CovarianceTopic] = []
    for topic in topics:
        msg_type = topic.types[0] if topic.types else ""
        fields: Tuple[CovarianceField, ...] = ()
        for candidate in topic.types:
            fields = covariance_fields(candidate)
            if fields:
                msg_type = candidate
                break
        matched = match_recommended(topic, keywords) if fields else []
        result.append(CovarianceTopic(topic, msg_type, list(fields), matched))
    result.sort(key=lambda c: (not c.recommended, not c.has_covariance, c.name))
    return result


def to_covariance_topics(
    topics: Sequence[TopicInfo], keywords: Sequence[str] = RECOMMENDED_KEYWORDS
) -> List[CovarianceTopic]:
    """Keep topics with covariance fields. Recommended topics come first."""
    return [c for c in classify_topics(topics, keywords) if c.has_covariance]


def discover_covariance_topics(
    timeout_sec: float = 2.0,
    node: Optional[Any] = None,
    keywords: Sequence[str] = RECOMMENDED_KEYWORDS,
) -> List[CovarianceTopic]:
    topics = discover_topics(timeout_sec=timeout_sec, node=node)
    return to_covariance_topics(topics, keywords)


def extract_covariance(msg: Any, cov_field: CovarianceField) -> np.ndarray:
    obj = msg
    for part in cov_field.path.split("."):
        obj = getattr(obj, part)
    return np.asarray(obj, dtype=float).reshape(cov_field.dim, cov_field.dim)


def is_covariance_provided(matrix: np.ndarray) -> bool:
    """ROS convention: all zeros = unknown, ``[0, 0] == -1`` = not provided."""
    return bool(np.any(matrix)) and matrix[0, 0] != -1


def format_covariance_topics(topics: Sequence[CovarianceTopic]) -> str:
    if not topics:
        return "No covariance topics found."
    width = max(len(t.name) for t in topics)
    lines = [f"   {'TOPIC':<{width}}  PUB  TYPE / COVARIANCE FIELDS"]
    for t in topics:
        mark = " * " if t.recommended else "   "
        fields = ", ".join(f"{f.path}[{f.dim}x{f.dim}]" for f in t.fields)
        lines.append(f"{mark}{t.name:<{width}}  {t.topic.publisher_count:>3}  {t.msg_type}: {fields}")
        if t.recommended:
            lines.append(f"   {'':<{width}}       recommended: {', '.join(t.matched_keywords)}")
    lines.append(f"\n{len(topics)} covariance topic(s), * = recommended, ROS_DISTRO={ros_distro() or 'unknown'}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="List ROS 2 topics that contain covariance.")
    parser.add_argument("--timeout", type=float, default=2.0, help="discovery wait in seconds")
    parser.add_argument("--recommended", action="store_true", help="show recommended topics only")
    args = parser.parse_args(argv)

    check_distro()
    topics = discover_covariance_topics(timeout_sec=args.timeout)
    if args.recommended:
        topics = [t for t in topics if t.recommended]
    print(format_covariance_topics(topics))
    return 0


if __name__ == "__main__":
    sys.exit(main())

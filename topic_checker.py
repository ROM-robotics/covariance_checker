"""Discover and list ROS 2 topics (Humble / Jazzy).

Importable module:
    from topic_checker import discover_topics, find_topics_by_type

CLI:
    source /opt/ros/humble/setup.bash   # or /opt/ros/jazzy/setup.bash
    python3 topic_checker.py [--timeout 2.0] [--type nav_msgs/msg/Odometry] [--hidden]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

SUPPORTED_DISTROS = ("humble", "jazzy")

try:
    import rclpy
    from rclpy.node import Node
except ImportError as exc:  # pragma: no cover - depends on sourced ROS env
    raise ImportError(
        "rclpy not found. Source ROS 2 first, e.g. `source /opt/ros/humble/setup.bash`."
    ) from exc


@dataclass
class TopicInfo:
    name: str
    types: List[str]
    publisher_count: int = 0
    subscriber_count: int = 0
    publisher_nodes: List[str] = field(default_factory=list)
    subscriber_nodes: List[str] = field(default_factory=list)


def ros_distro() -> str:
    return os.environ.get("ROS_DISTRO", "")


def check_distro(warn: bool = True) -> bool:
    distro = ros_distro()
    ok = distro in SUPPORTED_DISTROS
    if warn and not ok:
        print(
            f"[topic_checker] warning: ROS_DISTRO='{distro}' is not one of {SUPPORTED_DISTROS}",
            file=sys.stderr,
        )
    return ok


def _snapshot(node: Node, include_hidden: bool) -> dict:
    return {
        name: types
        for name, types in node.get_topic_names_and_types()
        if include_hidden or not any(part.startswith("_") for part in name.split("/") if part)
    }


def _wait_for_discovery(node: Node, timeout_sec: float, include_hidden: bool) -> dict:
    """Poll the graph until it stops changing or the timeout is reached.

    DDS discovery is asynchronous, so a freshly created node sees an
    incomplete graph for a short time.
    """
    deadline = time.monotonic() + max(timeout_sec, 0.0)
    settle_sec = min(0.5, timeout_sec / 2) if timeout_sec > 0 else 0.0
    topics = _snapshot(node, include_hidden)
    last_change = time.monotonic()
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        current = _snapshot(node, include_hidden)
        if current != topics:
            topics = current
            last_change = time.monotonic()
        elif topics and time.monotonic() - last_change >= settle_sec:
            break
    return topics


def _endpoint_nodes(infos) -> List[str]:
    names = set()
    for info in infos:
        ns = info.node_namespace.rstrip("/")
        names.add(f"{ns}/{info.node_name}")
    return sorted(names)


def discover_topics(
    timeout_sec: float = 2.0,
    include_hidden: bool = False,
    with_endpoints: bool = True,
    node: Optional[Node] = None,
) -> List[TopicInfo]:
    """Return all topics currently visible in the ROS 2 graph.

    Pass an existing ``node`` when calling from inside another ROS 2 program;
    otherwise a temporary node is created and rclpy is shut down afterwards
    (only if this function initialized it).
    """
    own_init = False
    own_node = node is None
    if own_node:
        if not rclpy.ok():
            rclpy.init()
            own_init = True
        node = rclpy.create_node("rom_topic_checker", start_parameter_services=False)

    try:
        graph = _wait_for_discovery(node, timeout_sec, include_hidden)
        result: List[TopicInfo] = []
        for name in sorted(graph):
            info = TopicInfo(name=name, types=list(graph[name]))
            if with_endpoints:
                pubs = node.get_publishers_info_by_topic(name)
                subs = node.get_subscriptions_info_by_topic(name)
                info.publisher_count = len(pubs)
                info.subscriber_count = len(subs)
                info.publisher_nodes = _endpoint_nodes(pubs)
                info.subscriber_nodes = _endpoint_nodes(subs)
            else:
                info.publisher_count = node.count_publishers(name)
                info.subscriber_count = node.count_subscribers(name)
            result.append(info)
        return result
    finally:
        if own_node:
            node.destroy_node()
        if own_init:
            rclpy.try_shutdown()


def find_topics_by_type(
    msg_types: Iterable[str], topics: Optional[Sequence[TopicInfo]] = None, **kwargs
) -> List[TopicInfo]:
    """Filter topics by message type, e.g. ``nav_msgs/msg/Odometry``."""
    wanted = set(msg_types)
    if topics is None:
        topics = discover_topics(**kwargs)
    return [t for t in topics if wanted.intersection(t.types)]


def format_topics(topics: Sequence[TopicInfo], verbose: bool = False) -> str:
    if not topics:
        return "No topics found."
    width = max(len(t.name) for t in topics)
    lines = [f"{'TOPIC':<{width}}  PUB  SUB  TYPE"]
    for t in topics:
        lines.append(
            f"{t.name:<{width}}  {t.publisher_count:>3}  {t.subscriber_count:>3}  {', '.join(t.types)}"
        )
        if verbose:
            for n in t.publisher_nodes:
                lines.append(f"{'':<{width}}    pub: {n}")
            for n in t.subscriber_nodes:
                lines.append(f"{'':<{width}}    sub: {n}")
    lines.append(f"\n{len(topics)} topic(s), ROS_DISTRO={ros_distro() or 'unknown'}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Discover and list ROS 2 topics.")
    parser.add_argument("--timeout", type=float, default=2.0, help="discovery wait in seconds")
    parser.add_argument("--type", action="append", default=[], help="filter by message type (repeatable)")
    parser.add_argument("--hidden", action="store_true", help="include hidden topics")
    parser.add_argument("-v", "--verbose", action="store_true", help="show publisher/subscriber nodes")
    args = parser.parse_args(argv)

    check_distro()
    topics = discover_topics(timeout_sec=args.timeout, include_hidden=args.hidden)
    if args.type:
        topics = find_topics_by_type(args.type, topics)
    print(format_topics(topics, verbose=args.verbose))
    return 0


if __name__ == "__main__":
    sys.exit(main())

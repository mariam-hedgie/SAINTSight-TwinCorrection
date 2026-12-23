"""Minimal rosbag2 (mcap) reader. Needs a sourced ROS 2 env (rosbag2_py, rclpy, messages)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path


def read_messages(
    bag_dir: Path, topics: list[str] | None = None
) -> Iterator[tuple[str, object, int]]:
    """Yield (topic, deserialized msg, bag receive time in ns)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topics:
        matched = [t for t in topics if t in types]
        if not matched:
            return
        reader.set_filter(rosbag2_py.StorageFilter(topics=matched))
    classes = {}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in classes:
            classes[topic] = get_message(types[topic])
        yield topic, deserialize_message(data, classes[topic]), t_ns


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def image_to_numpy(msg):
    """sensor_msgs/Image -> HxWxC uint8 (BGR for OpenCV). Flip if AMBF images come upside down."""
    import numpy as np

    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}[msg.encoding]
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)
    if msg.encoding.startswith("rgb"):
        img = img[..., [2, 1, 0] + ([3] if ch == 4 else [])]
    return img[..., :3] if ch == 4 else img


def stereo_pairs(rows, topics, tol=0.005):
    """Yield (left s, right s, left msg, right msg) with bounded, one-use frame queues."""
    from collections import deque

    left, right = topics["images"]["left"], topics["images"]["right"]
    queues = {left: deque(maxlen=4), right: deque(maxlen=4)}
    for topic, msg, _ in rows:
        if topic not in queues:
            continue
        queues[topic].append((stamp_s(msg), msg))
        lq, rq = queues[left], queues[right]
        while lq and rq:
            tl, lm = lq[0]
            tr, rm = rq[0]
            if abs(tl - tr) <= tol:
                lq.popleft()
                rq.popleft()
                yield tl, tr, lm, rm
            elif tl < tr:
                lq.popleft()
            else:
                rq.popleft()

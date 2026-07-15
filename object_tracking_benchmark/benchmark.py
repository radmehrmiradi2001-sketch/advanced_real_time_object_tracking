from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]


@dataclass(slots=True)
class MovingTarget:
    target_id: int
    x: float
    y: float
    width: int
    height: int
    velocity_x: float
    velocity_y: float
    color: tuple[int, int, int]
    shape: str
    trail: list[tuple[int, int]] = field(default_factory=list)

    @property
    def box(self) -> BoundingBox:
        return int(self.x), int(self.y), self.width, self.height

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2

    def move(self, frame_width: int, frame_height: int) -> None:
        next_x, next_y = self.x + self.velocity_x, self.y + self.velocity_y
        if not 0 <= next_x <= frame_width - self.width:
            self.velocity_x *= -1
            next_x = min(max(self.x + self.velocity_x, 0), frame_width - self.width)
        if not 0 <= next_y <= frame_height - self.height:
            self.velocity_y *= -1
            next_y = min(max(self.y + self.velocity_y, 0), frame_height - self.height)
        self.x, self.y = next_x, next_y


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    target_count: int = 3
    frame_count: int = 300
    frame_width: int = 960
    frame_height: int = 540
    tracker: str = "CSRT"
    frames_per_second: float = 30.0
    seed: int = 42
    min_target_size: int = 30
    max_target_size: int = 80
    min_speed: float = 2.0
    max_speed: float = 5.0
    random_shapes: bool = True
    draw_trails: bool = True
    display: bool = True
    output_video: Path | None = None
    output_csv: Path | None = None

    def validate(self) -> None:
        if self.target_count < 1 or self.frame_count < 1:
            raise ValueError("target_count and frame_count must be positive")
        if self.frame_width <= self.max_target_size or self.frame_height <= self.max_target_size:
            raise ValueError("frame dimensions must exceed max_target_size")
        if not 1 <= self.min_target_size <= self.max_target_size:
            raise ValueError("target sizes must satisfy 1 <= min <= max")
        if not 0 < self.min_speed <= self.max_speed:
            raise ValueError("speeds must satisfy 0 < min <= max")
        if self.frames_per_second <= 0:
            raise ValueError("frames_per_second must be positive")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    processed_frames: int
    observations: int
    successful_updates: int
    mean_iou: float
    effective_fps: float

    @property
    def success_rate(self) -> float:
        return self.successful_updates / self.observations if self.observations else 0.0


def intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def create_opencv_tracker(name: str) -> Any:
    normalized = name.upper()
    factory_name = f"Tracker{normalized}_create"
    for namespace in (cv2, getattr(cv2, "legacy", None)):
        factory = getattr(namespace, factory_name, None) if namespace is not None else None
        if factory is not None:
            return factory()
    raise ValueError(
        f"Tracker {normalized!r} is unavailable. Install opencv-contrib-python and "
        "choose one of CSRT, KCF, MOSSE, MIL, MEDIANFLOW, BOOSTING, or TLD."
    )


class TrackingBenchmark:
    """Run a deterministic synthetic benchmark against an OpenCV tracker."""

    def __init__(self, config: BenchmarkConfig) -> None:
        config.validate()
        self.config = config
        self._rng = np.random.default_rng(config.seed)

    def _create_targets(self) -> list[MovingTarget]:
        cfg = self.config
        targets = []
        for target_id in range(cfg.target_count):
            width = int(self._rng.integers(cfg.min_target_size, cfg.max_target_size + 1))
            height = int(self._rng.integers(cfg.min_target_size, cfg.max_target_size + 1))
            speed = float(self._rng.uniform(cfg.min_speed, cfg.max_speed))
            angle = float(self._rng.uniform(0, 2 * math.pi))
            targets.append(MovingTarget(
                target_id=target_id,
                x=float(self._rng.integers(0, cfg.frame_width - width)),
                y=float(self._rng.integers(0, cfg.frame_height - height)),
                width=width,
                height=height,
                velocity_x=speed * math.cos(angle),
                velocity_y=speed * math.sin(angle),
                color=tuple(int(value) for value in self._rng.integers(70, 256, size=3)),
                shape="circle" if cfg.random_shapes and self._rng.random() < 0.5 else "rectangle",
            ))
        return targets

    def _render(self, targets: Iterable[MovingTarget]) -> np.ndarray:
        cfg = self.config
        frame = np.full((cfg.frame_height, cfg.frame_width, 3), 18, dtype=np.uint8)
        for target in targets:
            x, y, width, height = target.box
            if target.shape == "circle":
                cv2.ellipse(frame, (x + width // 2, y + height // 2),
                            (width // 2, height // 2), 0, 0, 360, target.color, -1)
            else:
                cv2.rectangle(frame, (x, y), (x + width, y + height), target.color, -1)
            target.trail.append((int(target.center[0]), int(target.center[1])))
            target.trail[:] = target.trail[-60:]
            if cfg.draw_trails and len(target.trail) > 1:
                cv2.polylines(frame, [np.asarray(target.trail, np.int32)], False, target.color, 1)
        return frame

    def run(self) -> BenchmarkResult:
        cfg = self.config
        targets = self._create_targets()
        trackers: dict[int, Any] = {}
        rows: list[dict[str, int | float | bool]] = []
        writer = self._open_video_writer()
        iou_total = 0.0
        successful_updates = 0
        observations = 0
        processed_frames = 0
        started_at = time.perf_counter()

        try:
            for frame_index in range(cfg.frame_count):
                for target in targets:
                    target.move(cfg.frame_width, cfg.frame_height)
                frame = self._render(targets)

                if frame_index == 0:
                    for target in targets:
                        tracker = create_opencv_tracker(cfg.tracker)
                        tracker.init(frame, target.box)
                        trackers[target.target_id] = tracker
                else:
                    for target in targets:
                        success, raw_box = trackers[target.target_id].update(frame)
                        predicted = tuple(int(round(value)) for value in raw_box)
                        score = intersection_over_union(target.box, predicted) if success else 0.0
                        observations += 1
                        successful_updates += int(success)
                        iou_total += score
                        rows.append({
                            "frame_index": frame_index,
                            "target_id": target.target_id,
                            "tracking_succeeded": bool(success),
                            "intersection_over_union": round(score, 6),
                            "predicted_x": predicted[0], "predicted_y": predicted[1],
                            "predicted_width": predicted[2], "predicted_height": predicted[3],
                            "ground_truth_x": target.box[0], "ground_truth_y": target.box[1],
                            "ground_truth_width": target.box[2], "ground_truth_height": target.box[3],
                        })
                        color = (76, 217, 100) if success else (50, 50, 230)
                        x, y, width, height = predicted
                        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                        cv2.putText(frame, f"Target {target.target_id} | IoU {score:.2f}",
                                    (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45, color, 1, cv2.LINE_AA)

                processed_frames += 1
                if writer is not None:
                    writer.write(frame)
                if cfg.display:
                    cv2.imshow("Object Tracking Benchmark", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        finally:
            if writer is not None:
                writer.release()
            if cfg.display:
                cv2.destroyAllWindows()

        if cfg.output_csv is not None:
            self._write_csv(cfg.output_csv, rows)
        duration = max(time.perf_counter() - started_at, 1e-9)
        return BenchmarkResult(processed_frames, observations, successful_updates,
                               iou_total / observations if observations else 0.0,
                               processed_frames / duration)

    def _open_video_writer(self) -> cv2.VideoWriter | None:
        if self.config.output_video is None:
            return None
        self.config.output_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(self.config.output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.config.frames_per_second,
                                 (self.config.frame_width, self.config.frame_height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video output: {self.config.output_video}")
        return writer

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, int | float | bool]]) -> None:
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

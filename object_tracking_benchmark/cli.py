from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import BenchmarkConfig, TrackingBenchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark classical OpenCV object trackers.")
    parser.add_argument("--targets", type=int, default=3, help="Number of targets (default: 3).")
    parser.add_argument("--frames", type=int, default=300, help="Frames to process (default: 300).")
    parser.add_argument("--tracker", default="CSRT", help="OpenCV tracker (default: CSRT).")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable runs.")
    parser.add_argument("--headless", action="store_true", help="Disable the preview window.")
    parser.add_argument("--no-trails", action="store_true", help="Do not draw target trails.")
    parser.add_argument("--video", type=Path, help="Optional annotated MP4 output path.")
    parser.add_argument("--csv", type=Path, help="Optional per-frame metrics CSV output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = TrackingBenchmark(BenchmarkConfig(
        target_count=args.targets, frame_count=args.frames, frame_width=args.width,
        frame_height=args.height, tracker=args.tracker, frames_per_second=args.fps,
        seed=args.seed, draw_trails=not args.no_trails, display=not args.headless,
        output_video=args.video, output_csv=args.csv,
    )).run()
    print(
        f"Processed {result.processed_frames} frames at {result.effective_fps:.1f} FPS | "
        f"success {result.success_rate:.1%} | mean IoU {result.mean_iou:.3f}"
    )


if __name__ == "__main__":
    main()

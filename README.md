# Object Tracking Benchmark

A reproducible, multi-object benchmark for classical OpenCV trackers. It creates a deterministic synthetic scene, tracks every target independently, and reports both tracker reliability and bounding-box accuracy.

## Highlights

- Multi-object benchmarking with CSRT, KCF, MOSSE, MIL, MedianFlow, Boosting, or TLD when available in the installed OpenCV build
- Repeatable scenes through a configurable random seed
- Per-frame Intersection over Union (IoU), update success rate, and effective FPS
- Optional annotated MP4 and machine-readable CSV exports
- Headless operation for servers and CI
- Typed, reusable Python API plus a concise command-line interface

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`opencv-contrib-python` is used because several classical trackers are part of OpenCV's contrib distribution.

## Quick start

```bash
# Interactive benchmark
track-benchmark --tracker CSRT --targets 3

# Repeatable, headless benchmark with artifacts
track-benchmark \
  --tracker KCF \
  --targets 5 \
  --frames 600 \
  --seed 42 \
  --headless \
  --video artifacts/kcf-run.mp4 \
  --csv artifacts/kcf-metrics.csv
```

Press `q` or Escape to stop an interactive run. The original launcher remains available for compatibility:

```bash
python advanced_real_time_object_tracking.py --help
```

## Python API

```python
from object_tracking_benchmark import BenchmarkConfig, TrackingBenchmark

result = TrackingBenchmark(
    BenchmarkConfig(tracker="CSRT", target_count=4, seed=7, display=False)
).run()

print(result.success_rate, result.mean_iou, result.effective_fps)
```

## Metrics

- **Success rate**: fraction of tracker updates reported as successful.
- **Mean IoU**: average overlap between predicted and ground-truth boxes; 1.0 is exact.
- **Effective FPS**: end-to-end frames processed per second on the current machine.

Synthetic results are useful for repeatable comparisons, but they do not replace evaluation on real-world datasets with occlusion, lighting changes, and camera motion.

## Development

```bash
pytest
ruff check .
```

The package separates configuration, benchmark execution, metrics, and CLI concerns so new scenes, trackers, and reports can be added without growing a monolithic script.

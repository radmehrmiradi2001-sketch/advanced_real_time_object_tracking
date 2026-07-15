import pytest

from object_tracking_benchmark.benchmark import BenchmarkConfig, intersection_over_union


def test_iou_for_identical_boxes() -> None:
    assert intersection_over_union((10, 10, 20, 20), (10, 10, 20, 20)) == 1.0


def test_iou_for_disjoint_boxes() -> None:
    assert intersection_over_union((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0


def test_iou_for_partial_overlap() -> None:
    assert intersection_over_union((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_config_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="target sizes"):
        BenchmarkConfig(min_target_size=90, max_target_size=80).validate()

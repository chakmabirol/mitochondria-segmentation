"""Check the equal-fold estimates and Table 9 reductions."""

import pytest

from mitoseg.analysis.cost import recorded_epoch_seconds, summarize_cost
from mitoseg.analysis.statistics import paired_fold_difference, summarize_scores


def test_paired_fold_interval_and_direction() -> None:
    scores = dict(enumerate([0.91, 0.92, 0.93, 0.89, 0.85]))
    baselines = dict.fromkeys(range(5), 0.90)
    summary = paired_fold_difference(scores, baselines)
    assert summary.mean_pp == pytest.approx(0)
    assert summary.sample_sd_pp == pytest.approx(10**0.5)
    assert summary.interval_pp == pytest.approx((-3.9264863, 3.9264863))
    assert (summary.higher, summary.lower, summary.tied) == (3, 2, 0)
    with pytest.raises(ValueError, match="identical fold IDs"):
        paired_fold_difference({0: 0.91, 1: 0.92}, {0: 0.91, 2: 0.92})


def test_sample_sd_and_unrounded_range() -> None:
    values = [0.9449830378031975, 0.9455502278894539, 0.9436553242553675]
    summary = summarize_scores(values)
    assert summary.count == 3
    assert 100 * summary.sample_sd == pytest.approx(0.09726, abs=0.00001)
    assert 100 * summary.range == pytest.approx(0.18949036340864)
    with pytest.raises(ValueError, match="finite"):
        summarize_scores([0.9, float("nan")])


def test_table_9_cost_uses_all_recorded_epochs() -> None:
    assert recorded_epoch_seconds([3600, 1800]) == 5400
    folds = {
        index: {
            "dataset": "kasthuri",
            "architecture": "unet_plus_plus",
            "fold": index,
            "complexity": {
                "total_parameters": 9_046_145,
                "trainable_parameters": 9_046_145,
            },
            "timing": {
                "total_recorded_epoch_seconds": seconds,
                "outer_validation_inference_seconds": 10 + index,
            },
            "resources": {
                "peak_ram_bytes": (2 + index) * (1024**3),
                "tensorflow_peak_gpu_vram_bytes": None,
            },
        }
        for index, seconds in enumerate(
            [
                12022.466523368992,
                11596.750251248995,
                11934.662242412996,
                11197.584379904005,
                11515.850274563996,
            ]
        )
    }
    cost = summarize_cost(folds)
    assert cost.mean_training_minutes == pytest.approx(194.2243789049966)
    assert cost.total_inference_seconds == 60
    assert cost.fp32_weights_mib == pytest.approx(34.508304595947266)
    assert cost.peak_process_rss_gib == 6
    assert cost.peak_tensorflow_vram_gib is None
    with pytest.raises(ValueError, match="complete"):
        summarize_cost({0: folds[0]})

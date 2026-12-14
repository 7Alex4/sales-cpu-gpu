from pathlib import Path

import pandas as pd
import pytest

from benchmark import measure
from sales import KEYS, VALUES, canonical, reference, summarize


def test_cancelled_loss_multiple_units_and_keys() -> None:
    source = pd.DataFrame(
        [
            [12, 2, 9, 1, 400, 300, False],
            [1, 0, 0, 3, 215, 205, False],
            [1, 0, 0, 2, 150, 170, False],
            [1, 0, 0, 5, 100, 50, True],
            [5, 0, 0, 1, 100, 10, True],
        ],
        columns=KEYS + ["quantity", "price", "cost", "cancelled"],
    )
    expected = pd.DataFrame(
        [
            [1, 0, 0, 2, 945, -10],
            [12, 2, 9, 1, 400, 100],
        ],
        columns=KEYS + VALUES,
    )
    pd.testing.assert_frame_equal(canonical(summarize(source)), expected)
    pd.testing.assert_frame_equal(reference(source), expected)


def test_one_million_orders(tmp_path: Path) -> None:
    output = measure(tmp_path / "test.parquet", cpu_only=True, rounds=1)
    assert output["rows"] == 1_000_000
    assert output["groups"] == 360
    times = output["samples_ms"]
    assert isinstance(times, dict)
    assert set(times) == {"memory_cpu", "parquet_cpu"}
    assert all(len(samples) == 1 and samples[0] > 0 for samples in times.values())


def test_invalid_round_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        measure(tmp_path / "test.parquet", cpu_only=True, rounds=0)


def test_published_measurements() -> None:
    import json
    from statistics import median

    from sales import fingerprint, make_orders

    published = json.loads((Path(__file__).parent / "results/colab-l4.json").read_text())
    assert published["rounds"] == 15
    assert set(published["samples_ms"]) == {
        "memory_cpu",
        "memory_gpu",
        "parquet_cpu",
        "parquet_gpu",
    }
    for series, samples in published["samples_ms"].items():
        assert len(samples) == published["rounds"]
        assert min(samples) > 0
        assert median(samples) == published["medians_ms"][series]
    grouped = reference(make_orders())
    assert published["sha256"] == fingerprint(grouped)
    assert published["totals"] == {k: int(grouped[k].sum()) for k in VALUES}

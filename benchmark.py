"""One host, one dataset, two execution engines. No silent CPU fallback."""

import argparse
import json
import os
import platform
import statistics
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Protocol, cast

import numpy as np
import pandas as pd
import pyarrow as pa

from sales import (
    ROWS,
    SEED,
    VALUES,
    canonical,
    fingerprint,
    make_orders,
    reference,
    summarize,
)


class GPUResult(Protocol):
    def to_pandas(self) -> pd.DataFrame: ...


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def measure(path: Path, cpu_only: bool, rounds: int) -> dict[str, object]:
    if rounds < 1:
        raise ValueError("At least one timed round is required.")
    if "cudf" in str(pd):
        raise RuntimeError("Launch in a fresh Python process without cudf.pandas.")
    frame = make_orders()
    expected = reference(frame)
    frame.to_parquet(path, index=False, compression="snappy")
    info = {
        "cpu": cpu_name(),
        "cores_visible": os.cpu_count(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
    }
    devices = ["cpu"]
    if not cpu_only:
        import cudf
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CUDA device required.")
        gpu_frame = cudf.from_pandas(frame)
        name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
        info.update(gpu=name, cudf=cudf.__version__, cupy=cp.__version__)
        devices.append("gpu")

    def run_once(device: str, source: str) -> float:
        on_gpu = device == "gpu"
        if on_gpu:
            cp.cuda.runtime.deviceSynchronize()
        start = perf_counter_ns()
        if on_gpu:
            data = gpu_frame if source == "memory" else cudf.read_parquet(str(path))
            grouped = summarize(data)
            if not isinstance(grouped, cudf.DataFrame):
                raise RuntimeError("Expected a native cuDF result.")
            result = cast(GPUResult, grouped).to_pandas()
            cp.cuda.runtime.deviceSynchronize()
        else:
            data = frame if source == "memory" else pd.read_parquet(path)
            result = summarize(data)
        elapsed = perf_counter_ns() - start
        pd.testing.assert_frame_equal(
            canonical(result), expected, check_dtype=False, check_exact=True
        )
        return round(elapsed / 1e6, 4)

    warmups = 2
    series: dict[str, list[float]] = {}
    for source in ("memory", "parquet"):
        for i in range(warmups + rounds):
            for device in devices if i % 2 == 0 else devices[::-1]:
                ms = run_once(device, source)
                if i >= warmups:
                    series.setdefault(f"{source}_{device}", []).append(ms)
    return {
        "utc": datetime.now(UTC).isoformat(),
        "system": info,
        "rows": ROWS,
        "seed": SEED,
        "groups": len(expected),
        "totals": {col: int(expected[col].sum()) for col in VALUES},
        "sha256": fingerprint(expected),
        "bytes_parquet": path.stat().st_size,
        "warmups": warmups,
        "rounds": rounds,
        "samples_ms": series,
        "medians_ms": {k: statistics.median(v) for k, v in series.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(measure(Path(tmp) / "orders.parquet", args.cpu_only, args.rounds)))

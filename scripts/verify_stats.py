"""Recompute metrics directly from saved JSONL files and verify consistency with data/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stats import build_filtered_datasets_and_metrics


def main() -> None:
    data_dir = ROOT / "data"
    metrics_path = data_dir / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("data/metrics.json not found. Run src/generate_dataset.py first.")

    recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
    recomputed = build_filtered_datasets_and_metrics(data_dir)
    if recorded != recomputed:
        print("MISMATCH between recorded metrics.json and recomputed metrics!")
        print("Recorded:", json.dumps(recorded, indent=2))
        print("Recomputed:", json.dumps(recomputed, indent=2))
        raise SystemExit(1)

    print("OK: All metrics in data/metrics.json match full deterministic re-verification of data/*.jsonl.")
    print(json.dumps(recomputed, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

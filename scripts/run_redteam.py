"""Run the 8-case red-team self-exploit suite and export results to data/redteam_report.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.redteam import run_redteam_suite


def main() -> None:
    cases = run_redteam_suite()
    v1_fps = sum(1 for c in cases if c.v1_passed)
    v2_fps = sum(1 for c in cases if c.v2_passed)

    print(f"Red-team exploits tested: {len(cases)}")
    print(f"V1 false positives (exploits passed): {v1_fps}/{len(cases)}")
    print(f"V2 false positives (exploits passed): {v2_fps}/{len(cases)}\n")
    for c in cases:
        print(
            f"[{c.exploit_id}] {c.name}: "
            f"V1={'PASS (EXPLOITED!)' if c.v1_passed else f'FAIL ({c.v1_code})'} | "
            f"V2={'PASS' if c.v2_passed else f'FAIL ({c.v2_code})'}"
        )

    out_path = ROOT / "data" / "redteam_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "total_exploits": len(cases),
        "v1_false_positives": v1_fps,
        "v2_false_positives": v2_fps,
        "cases": [c.to_dict() for c in cases],
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

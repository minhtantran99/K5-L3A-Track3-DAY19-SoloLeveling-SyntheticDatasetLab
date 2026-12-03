"""Inspect V1 vs V2 disagreements, EMPTY_OUTPUT diagnostics, and perform a 20-sample manual audit report."""

from __future__ import annotations

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env import TaskConfig
from src.stats import read_jsonl
from src.verifier import verify_v2


def main() -> None:
    rows = read_jsonl(ROOT / "data" / "rollouts_raw.jsonl")
    tasks = {t["task_id"]: TaskConfig.from_dict(t) for t in read_jsonl(ROOT / "data" / "tasks.jsonl")}

    fp = [r for r in rows if r["v1_passed"] and not r["v2_passed"]]
    fn = [r for r in rows if not r["v1_passed"] and r["v2_passed"]]
    emp = [r for r in rows if r["v2_failure_code"] == "EMPTY_OUTPUT"]

    print(f"Total rollouts: {len(rows)}")
    print(f"V1=PASS, V2=FAIL (V1 false positives): {len(fp)}")
    for r in fp:
        print(f"  - {r['task_id']} r{r['rollout_idx']}: {r['v2_failure_code']} | {r['v2_reason']}")

    print(f"\nV1=FAIL, V2=PASS (V1 false negatives): {len(fn)}")
    for r in fn:
        print(f"  - {r['task_id']} r{r['rollout_idx']}: v1={r['v1_failure_code']} | steps={r['steps']}")

    api_errs = sum(1 for r in emp if r.get("api_error"))
    avg_ct = sum(r.get("completion_tokens", 0) for r in emp) / max(len(emp), 1)
    print(f"\nEMPTY_OUTPUT: {len(emp)} | api_error={api_errs} | avg_completion_tokens={avg_ct:.1f}")
    for r in emp[:5]:
        print(
            f"  - {r['task_id']} r{r['rollout_idx']}: err={r.get('api_error')!r} "
            f"ptok={r.get('prompt_tokens')} ctok={r.get('completion_tokens')}"
        )

    # Deterministic 20-sample audit dump (seed=19)
    rng = random.Random(19)
    sample = rng.sample(rows, min(20, len(rows)))
    print("\n=== Deterministic 20-sample spot-check (seed=19) ===")
    for idx, r in enumerate(sample, 1):
        res = verify_v2(tasks[r["task_id"]], r["raw_response"])
        verdict = "PASS" if res.passed else f"FAIL({res.failure_code})"
        print(
            f"{idx:02d}. {r['task_id']} r{r['rollout_idx']} -> {verdict} "
            f"(delivered={res.delivered_count}/{res.total_packages}, steps={res.steps})"
        )


if __name__ == "__main__":
    main()

"""Dataset filtering, deduplication, DPO pair construction, and reproducible metric calculation."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from src.env import TaskConfig
from src.verifier import verify_v1, verify_v2


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical_trajectory_key(actions: list[str]) -> str:
    return "\n".join(actions)


def build_filtered_datasets_and_metrics(data_dir: Path) -> dict[str, Any]:
    """Read tasks.jsonl & rollouts_raw.jsonl, build SFT/DPO/rejected artifacts, and return metrics."""
    tasks_raw = read_jsonl(data_dir / "tasks.jsonl")
    rollouts = read_jsonl(data_dir / "rollouts_raw.jsonl")

    task_map = {t["task_id"]: TaskConfig.from_dict(t) for t in tasks_raw}
    task_meta = {t["task_id"]: t for t in tasks_raw}

    # Re-verify every rollout deterministically with V1 and V2 so metrics are always verifiable
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    v1_pass_count = 0
    v2_pass_count = 0
    v1_false_positives = 0
    failure_counts: Counter[str] = Counter()

    rejected_rows: list[dict[str, Any]] = []
    for r in rollouts:
        tid = r["task_id"]
        task = task_map[tid]
        raw_text = r.get("raw_response", "")
        v1 = verify_v1(task, raw_text)
        v2 = verify_v2(task, raw_text)

        r["v1_passed"] = v1.passed
        r["v1_failure_code"] = v1.failure_code
        r["v2_passed"] = v2.passed
        r["v2_failure_code"] = v2.failure_code
        r["v2_reason"] = v2.reason
        r["parsed_actions"] = v2.parsed_actions if v2.parsed_actions else v1.parsed_actions
        r["steps"] = v2.steps

        if v1.passed:
            v1_pass_count += 1
        if v2.passed:
            v2_pass_count += 1
        else:
            code = v2.failure_code or "UNKNOWN"
            failure_counts[code] += 1
            rejected_rows.append(
                {
                    "task_id": tid,
                    "difficulty": task.difficulty,
                    "seed": task.seed,
                    "rollout_idx": r["rollout_idx"],
                    "model": r.get("model"),
                    "v1_passed": v1.passed,
                    "v2_passed": False,
                    "failure_code": code,
                    "failure_reason": v2.reason,
                    "raw_response_excerpt": raw_text[:600],
                }
            )
        if v1.passed and not v2.passed:
            v1_false_positives += 1

        by_task[tid].append(r)

    # Deduplicated SFT rows + DPO preference pairs
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    tasks_any_pass = 0
    tasks_mixed = 0
    tasks_all_pass = 0
    tasks_all_fail = 0

    diff_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "tasks": 0,
            "rollouts": 0,
            "v2_pass": 0,
            "v1_pass": 0,
            "v1_fp": 0,
            "tasks_any_pass": 0,
            "tasks_mixed": 0,
            "tasks_all_pass": 0,
            "tasks_all_fail": 0,
            "sft_deduped": 0,
            "dpo_pairs": 0,
        }
    )

    for tid, t_dict in task_meta.items():
        diff = t_dict["difficulty"]
        t_rollouts = by_task.get(tid, [])
        passes = [r for r in t_rollouts if r["v2_passed"]]
        fails = [r for r in t_rollouts if not r["v2_passed"]]

        ds = diff_stats[diff]
        ds["tasks"] += 1
        ds["rollouts"] += len(t_rollouts)
        ds["v2_pass"] += len(passes)
        ds["v1_pass"] += sum(1 for r in t_rollouts if r["v1_passed"])
        ds["v1_fp"] += sum(1 for r in t_rollouts if r["v1_passed"] and not r["v2_passed"])

        if len(passes) >= 1:
            tasks_any_pass += 1
            ds["tasks_any_pass"] += 1
        if len(passes) >= 1 and len(fails) >= 1:
            tasks_mixed += 1
            ds["tasks_mixed"] += 1
        elif len(passes) == len(t_rollouts) and len(t_rollouts) > 0:
            tasks_all_pass += 1
            ds["tasks_all_pass"] += 1
        elif len(fails) == len(t_rollouts) and len(t_rollouts) > 0:
            tasks_all_fail += 1
            ds["tasks_all_fail"] += 1

        # Deduplicate PASS rollouts by canonical action sequence per task
        seen_keys: set[str] = set()
        unique_passes: list[dict[str, Any]] = []
        for r in sorted(passes, key=lambda x: (x["steps"], x["rollout_idx"])):
            key = canonical_trajectory_key(r["parsed_actions"])
            if key not in seen_keys:
                seen_keys.add(key)
                unique_passes.append(r)
                sft_rows.append(
                    {
                        "task_id": tid,
                        "difficulty": diff,
                        "seed": t_dict["seed"],
                        "rollout_idx": r["rollout_idx"],
                        "model": r.get("model"),
                        "prompt": t_dict["prompt"],
                        "completion": r["raw_response"],
                        "actions": r["parsed_actions"],
                        "steps": r["steps"],
                        "reference_steps": t_dict["reference_steps"],
                    }
                )
                ds["sft_deduped"] += 1

        # Construct DPO pairs from mixed tasks (deduped chosen x deduped rejected by raw text)
        if unique_passes and fails:
            seen_fail_texts: set[str] = set()
            unique_fails: list[dict[str, Any]] = []
            for f_row in fails:
                ft = f_row.get("raw_response", "").strip()
                if ft not in seen_fail_texts:
                    seen_fail_texts.add(ft)
                    unique_fails.append(f_row)

            # Pair best PASS (shortest steps) with each unique FAIL (clean 1-to-many without combinatorial bloat)
            best_pass = unique_passes[0]
            for f_row in unique_fails:
                dpo_rows.append(
                    {
                        "task_id": tid,
                        "difficulty": diff,
                        "seed": t_dict["seed"],
                        "prompt": t_dict["prompt"],
                        "chosen": best_pass["raw_response"],
                        "rejected": f_row["raw_response"],
                        "chosen_steps": best_pass["steps"],
                        "rejected_failure_code": f_row["v2_failure_code"],
                        "rejected_reason": f_row["v2_reason"],
                    }
                )
                ds["dpo_pairs"] += 1

    n_tasks = len(task_meta)
    n_rollouts = len(rollouts)
    n_fail = n_rollouts - v2_pass_count

    metrics: dict[str, Any] = {
        "n_tasks": n_tasks,
        "n_rollouts": n_rollouts,
        "v2_pass_count": v2_pass_count,
        "v2_fail_count": n_fail,
        "v2_pass_rate": round(v2_pass_count / n_rollouts, 6) if n_rollouts else 0.0,
        "v1_pass_count": v1_pass_count,
        "v1_pass_rate": round(v1_pass_count / n_rollouts, 6) if n_rollouts else 0.0,
        "v1_false_positives_caught_by_v2": v1_false_positives,
        "sft_deduped_count": len(sft_rows),
        "dpo_pairs_count": len(dpo_rows),
        "rejected_count": len(rejected_rows),
        "tasks_with_any_pass": tasks_any_pass,
        "tasks_mixed_pass_and_fail": tasks_mixed,
        "tasks_all_pass": tasks_all_pass,
        "tasks_all_fail": tasks_all_fail,
        "failure_breakdown": dict(sorted(failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_difficulty": {
            k: {
                **v,
                "v2_pass_rate": round(v["v2_pass"] / v["rollouts"], 6) if v["rollouts"] else 0.0,
            }
            for k, v in sorted(diff_stats.items())
        },
        "models_used": sorted({str(r.get("model")) for r in rollouts if r.get("model")}),
        "temperatures_used": sorted({float(r.get("temperature")) for r in rollouts if r.get("temperature") is not None}),
    }

    write_jsonl(data_dir / "dataset_sft.jsonl", sft_rows)
    write_jsonl(data_dir / "dataset_dpo.jsonl", dpo_rows)
    write_jsonl(data_dir / "rejected_samples.jsonl", rejected_rows)
    (data_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics

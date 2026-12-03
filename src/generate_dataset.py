"""Generate benchmark tasks, collect live LLM rollouts, verify with V1 & V2, and build filtered datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env import CourierDispatchEnv, generate_task, reference_solution
from src.llm_client import call_chat_completion, load_llm_env
from src.stats import build_filtered_datasets_and_metrics, read_jsonl, write_jsonl
from src.verifier import verify_v1, verify_v2


def build_task_suite(
    counts: dict[str, int],
    *,
    seed_offset: int = 0,
) -> list[dict]:
    """Deterministically generate tasks with verified reference solutions."""
    rows: list[dict] = []
    for diff, n in counts.items():
        for i in range(n):
            seed = seed_offset + i
            task = generate_task(seed=seed, difficulty=diff)
            ref = reference_solution(task)
            assert ref is not None, f"Unsolvable task {task.task_id}"
            env = CourierDispatchEnv(task)
            row = task.to_dict()
            row["prompt"] = env.render_prompt()
            row["reference_solution"] = ref
            row["reference_steps"] = len(ref) - 1  # excluding FINISH
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lab 19 synthetic dataset from CourierDispatchEnv.")
    parser.add_argument("--data-dir", default="data", help="Output directory for JSONL datasets and metrics.")
    parser.add_argument("--model", default="gemini-2.5-flash-lite")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task.")
    parser.add_argument("--easy", type=int, default=15)
    parser.add_argument("--medium", type=int, default=15)
    parser.add_argument("--hard", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--resume", action="store_true", help="Keep existing rollouts and only run missing pairs.")
    parser.add_argument("--retry-errors", action="store_true", help="Re-run rollouts that failed with api_error.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    tasks_path = data_dir / "tasks.jsonl"
    rollouts_path = data_dir / "rollouts_raw.jsonl"

    if args.resume and tasks_path.exists():
        tasks = read_jsonl(tasks_path)
    else:
        tasks = build_task_suite({"easy": args.easy, "medium": args.medium, "hard": args.hard})
        write_jsonl(tasks_path, tasks)

    existing_rollouts = read_jsonl(rollouts_path) if args.resume else []
    if args.retry_errors:
        existing_rollouts = [r for r in existing_rollouts if not r.get("api_error")]
    done_keys = {(r["task_id"], int(r["rollout_idx"])) for r in existing_rollouts}

    jobs: list[tuple[dict, int]] = []
    for t in tasks:
        for idx in range(args.k):
            if (t["task_id"], idx) not in done_keys:
                jobs.append((t, idx))

    print(f"Tasks: {len(tasks)} | Total target rollouts: {len(tasks) * args.k} | Remaining jobs: {len(jobs)}")
    if jobs:
        api_key, base_url = load_llm_env(args.env_file)

        from src.env import TaskConfig

        def _run_one(t_dict: dict, rollout_idx: int) -> dict:
            t_cfg = TaskConfig.from_dict(t_dict)
            gen = call_chat_completion(
                t_dict["prompt"],
                model=args.model,
                temperature=args.temperature,
                api_key=api_key,
                base_url=base_url,
            )
            v1 = verify_v1(t_cfg, gen.text)
            v2 = verify_v2(t_cfg, gen.text)
            return {
                "task_id": t_dict["task_id"],
                "difficulty": t_dict["difficulty"],
                "seed": t_dict["seed"],
                "rollout_idx": rollout_idx,
                "model": gen.model,
                "temperature": gen.temperature,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "latency_ms": gen.latency_ms,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "api_error": gen.error,
                "raw_response": gen.text,
                "parsed_actions": v2.parsed_actions if v2.parsed_actions else v1.parsed_actions,
                "steps": v2.steps,
                "v1_passed": v1.passed,
                "v1_failure_code": v1.failure_code,
                "v2_passed": v2.passed,
                "v2_failure_code": v2.failure_code,
                "v2_reason": v2.reason,
            }

        new_rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, t, idx): (t["task_id"], idx) for t, idx in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                new_rows.append(row)
                status = "PASS" if row["v2_passed"] else f"FAIL({row['v2_failure_code']})"
                if i % 10 == 0 or i == len(futs):
                    print(f"[{i}/{len(futs)}] {row['task_id']} r{row['rollout_idx']} -> {status}")

        all_rollouts = existing_rollouts + new_rows
        all_rollouts.sort(key=lambda r: (r["task_id"], int(r["rollout_idx"])))
        write_jsonl(rollouts_path, all_rollouts)

    metrics = build_filtered_datasets_and_metrics(data_dir)
    print("\n=== Dataset & Verifier Metrics ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

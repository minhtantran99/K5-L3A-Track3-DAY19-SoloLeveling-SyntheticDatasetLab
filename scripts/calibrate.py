"""Small calibration run (10 tasks x 2 rollouts) to measure empirical pass rate p."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env import CourierDispatchEnv, generate_task
from src.llm_client import call_chat_completion, load_llm_env
from src.verifier import verify_v2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-2.5-flash-lite")
    parser.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--n-tasks", type=int, default=6)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--env-file", default=None)
    args = parser.parse_args()

    api_key, base_url = load_llm_env(args.env_file)
    passed = 0
    total = 0
    for seed in range(args.n_tasks):
        task = generate_task(seed=seed, difficulty=args.difficulty)
        env = CourierDispatchEnv(task)
        prompt = env.render_prompt()
        task_pass = 0
        reasons = []
        for _ in range(args.k):
            gen = call_chat_completion(
                prompt,
                model=args.model,
                temperature=args.temperature,
                api_key=api_key,
                base_url=base_url,
            )
            res = verify_v2(task, gen.text)
            total += 1
            if res.passed:
                passed += 1
                task_pass += 1
            reasons.append("PASS" if res.passed else f"{res.failure_code}")
        print(f"{task.task_id}: {task_pass}/{args.k} PASS | {reasons}")
    print(f"Summary ({args.model}, {args.difficulty}): {passed}/{total} = {passed / total:.2%}")


if __name__ == "__main__":
    main()

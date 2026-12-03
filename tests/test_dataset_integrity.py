"""Integrity tests ensuring dataset JSONL artifacts and metrics.json are 100% consistent."""

import json
from pathlib import Path

import pytest

from src.env import TaskConfig
from src.stats import build_filtered_datasets_and_metrics, canonical_trajectory_key, read_jsonl
from src.verifier import verify_v2

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "rollouts_raw.jsonl").exists(),
    reason="Dataset not generated yet",
)
def test_dataset_artifacts_match_metrics_and_verify_v2():
    metrics = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    recomputed = build_filtered_datasets_and_metrics(DATA_DIR)
    assert metrics == recomputed

    tasks = {t["task_id"]: TaskConfig.from_dict(t) for t in read_jsonl(DATA_DIR / "tasks.jsonl")}
    sft_rows = read_jsonl(DATA_DIR / "dataset_sft.jsonl")
    dpo_rows = read_jsonl(DATA_DIR / "dataset_dpo.jsonl")
    rejected_rows = read_jsonl(DATA_DIR / "rejected_samples.jsonl")

    assert len(sft_rows) == metrics["sft_deduped_count"]
    assert len(dpo_rows) == metrics["dpo_pairs_count"]
    assert len(rejected_rows) == metrics["rejected_count"]

    # Every SFT sample must pass V2 and have no duplicate canonical actions per task
    seen = set()
    for row in sft_rows:
        task = tasks[row["task_id"]]
        res = verify_v2(task, row["completion"])
        assert res.passed, f"SFT row failed V2: {row['task_id']} r{row['rollout_idx']} -> {res.reason}"
        key = (row["task_id"], canonical_trajectory_key(res.parsed_actions))
        assert key not in seen, f"Duplicate SFT trajectory for {key[0]}"
        seen.add(key)

    # Every DPO pair must have PASS chosen and FAIL rejected on the same task
    for pair in dpo_rows:
        task = tasks[pair["task_id"]]
        c_res = verify_v2(task, pair["chosen"])
        r_res = verify_v2(task, pair["rejected"])
        assert c_res.passed, f"DPO chosen failed V2 on {pair['task_id']}"
        assert not r_res.passed, f"DPO rejected unexpectedly passed V2 on {pair['task_id']}"

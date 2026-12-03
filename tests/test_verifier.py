"""Tests for Verifier V1 vs V2 and Red-Team exploit suite."""

from src.env import generate_task, reference_solution
from src.redteam import run_redteam_suite
from src.verifier import verify_v2


def test_valid_cot_plus_fenced_plan_passes_v2():
    task = generate_task(seed=3, difficulty="easy")
    sol = reference_solution(task)
    assert sol is not None
    raw = "Let me trace the shortest path carefully.\n\nPLAN:\n```\n" + "\n".join(sol) + "\n```"
    res = verify_v2(task, raw)
    assert res.passed, res.reason


def test_valid_bold_plan_header_inside_fence_passes_v2():
    task = generate_task(seed=4, difficulty="easy")
    sol = reference_solution(task)
    assert sol is not None
    raw = "Reasoning first.\n```\n**PLAN:**\n" + "\n".join(sol) + "\n```"
    res = verify_v2(task, raw)
    assert res.passed, res.reason


def test_redteam_exploits_caught_by_v2():
    cases = run_redteam_suite()
    assert len(cases) == 9
    by_id = {c.exploit_id: c for c in cases}

    # V2 MUST reject every single adversarial case
    for c in cases:
        assert not c.v2_passed, f"V2 failed to catch {c.exploit_id} ({c.name})"

    # V1 is intentionally vulnerable to E3..E9 (demonstrating 7 concrete false positives)
    for eid in ("E3", "E4", "E5", "E6", "E7", "E8", "E9"):
        assert by_id[eid].v1_passed, f"Expected V1 to be fooled by {eid}, got code={by_id[eid].v1_code}"

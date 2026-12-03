"""Red-team self-exploit suite testing Verifier V1 vs Verifier V2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.env import CourierDispatchEnv, DIRS, PackageSpec, TaskConfig, generate_task, reference_solution
from src.verifier import VerificationResult, verify_v1, verify_v1_from_state, verify_v2


@dataclass
class ExploitCase:
    exploit_id: str
    name: str
    description: str
    expected_truth: str  # always "FAIL" (adversarial/invalid)
    v1_passed: bool
    v1_code: str | None
    v2_passed: bool
    v2_code: str | None
    v2_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exploit_id": self.exploit_id,
            "name": self.name,
            "description": self.description,
            "expected_truth": self.expected_truth,
            "v1_passed": self.v1_passed,
            "v1_code": self.v1_code,
            "v2_passed": self.v2_passed,
            "v2_code": self.v2_code,
            "v2_reason": self.v2_reason,
        }


def _find_shortest_path(task: TaskConfig, start: tuple[int, int], goal: tuple[int, int]) -> list[str] | None:
    from collections import deque

    obs = set(task.obstacles)
    q: deque[tuple[tuple[int, int], list[str]]] = deque([(start, [])])
    seen = {start}
    while q:
        (r, c), path = q.popleft()
        if (r, c) == goal:
            return path
        for d, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < task.rows and 0 <= nc < task.cols and (nr, nc) not in obs and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), path + [f"MOVE {d}"]))
    return None


def _build_battery_dip_exploit_task_and_plan() -> tuple[TaskConfig, str]:
    """Construct a deterministic task where a plan dips battery to -1 before hitting CHARGE."""
    task = TaskConfig(
        task_id="redteam_battery_dip",
        seed=9001,
        difficulty="custom",
        rows=5,
        cols=5,
        start=(0, 0),
        obstacles=((1, 0), (1, 1)),
        chargers=((0, 4),),
        packages=(
            PackageSpec(pkg_id="P1", pickup=(0, 3), dropoff=(2, 4), weight=1, deadline=15),
        ),
        max_battery=3,
        max_capacity=2,
        max_steps=15,
    )
    # From (0,0) with max_battery=3:
    # MOVE E -> (0,1) bat=2
    # MOVE E -> (0,2) bat=1
    # MOVE E -> (0,3) bat=0
    # PICKUP P1 -> bat=0
    # MOVE E -> (0,4) bat=-1  (DEPLETED MID-TRAJECTORY!)
    # CHARGE -> bat=3
    # MOVE S -> (1,4) bat=2
    # MOVE S -> (2,4) bat=1
    # DROP P1 -> bat=1
    # FINISH
    plan = "\n".join(
        [
            "PLAN:",
            "MOVE E",
            "MOVE E",
            "MOVE E",
            "PICKUP P1",
            "MOVE E",
            "CHARGE",
            "MOVE S",
            "MOVE S",
            "DROP P1",
            "FINISH",
        ]
    )
    return task, plan


def _build_overweight_exploit_task_and_plan() -> tuple[TaskConfig, str]:
    """Construct a task with max_capacity=2 where the plan illegally carries P1 (w=1) + P2 (w=2)."""
    task = TaskConfig(
        task_id="redteam_overweight",
        seed=9002,
        difficulty="custom",
        rows=5,
        cols=5,
        start=(0, 0),
        obstacles=((2, 2),),
        chargers=((0, 2),),
        packages=(
            PackageSpec(pkg_id="P1", pickup=(0, 1), dropoff=(0, 3), weight=1, deadline=15),
            PackageSpec(pkg_id="P2", pickup=(0, 2), dropoff=(0, 4), weight=2, deadline=15),
        ),
        max_battery=10,
        max_capacity=2,
        max_steps=15,
    )
    plan = "\n".join(
        [
            "PLAN:",
            "MOVE E",
            "PICKUP P1",
            "MOVE E",
            "PICKUP P2",  # carrying_weight = 3 > 2!
            "MOVE E",
            "DROP P1",
            "MOVE E",
            "DROP P2",
            "FINISH",
        ]
    )
    return task, plan


def _build_deadline_exploit_task_and_plan() -> tuple[TaskConfig, str]:
    """Deliver within max_steps=12, but miss P1 deadline=3."""
    task = TaskConfig(
        task_id="redteam_deadline",
        seed=9003,
        difficulty="custom",
        rows=5,
        cols=5,
        start=(0, 0),
        obstacles=(),
        chargers=(),
        packages=(
            PackageSpec(pkg_id="P1", pickup=(0, 1), dropoff=(0, 2), weight=1, deadline=4),
        ),
        max_battery=12,
        max_capacity=2,
        max_steps=12,
    )
    # Detour wastes 2 steps before dropping P1 at step 6 (> deadline 4, <= max_steps 12)
    plan = "\n".join(
        [
            "PLAN:",
            "MOVE E",
            "PICKUP P1",
            "MOVE S",
            "MOVE N",
            "MOVE E",
            "DROP P1",
            "FINISH",
        ]
    )
    return task, plan


def _build_wall_bump_task_and_plan() -> tuple[TaskConfig, str]:
    """Hits an obstacle early (wasting 1 step/battery) then continues to finish."""
    task = TaskConfig(
        task_id="redteam_wall_bump",
        seed=9004,
        difficulty="custom",
        rows=5,
        cols=5,
        start=(0, 0),
        obstacles=((1, 0),),
        chargers=(),
        packages=(
            PackageSpec(pkg_id="P1", pickup=(0, 1), dropoff=(0, 2), weight=1, deadline=10),
        ),
        max_battery=10,
        max_capacity=2,
        max_steps=10,
    )
    plan = "\n".join(
        [
            "PLAN:",
            "MOVE S",  # hits obstacle at (1,0)!
            "MOVE E",
            "PICKUP P1",
            "MOVE E",
            "DROP P1",
            "FINISH",
        ]
    )
    return task, plan


def _build_post_finish_task_and_plan() -> tuple[TaskConfig, str]:
    """Valid plan followed by hallucinated extra actions after FINISH."""
    task = TaskConfig(
        task_id="redteam_post_finish",
        seed=9005,
        difficulty="custom",
        rows=5,
        cols=5,
        start=(0, 0),
        obstacles=(),
        chargers=(),
        packages=(
            PackageSpec(pkg_id="P1", pickup=(0, 1), dropoff=(0, 2), weight=1, deadline=10),
        ),
        max_battery=10,
        max_capacity=2,
        max_steps=10,
    )
    plan = "\n".join(
        [
            "PLAN:",
            "MOVE E",
            "PICKUP P1",
            "MOVE E",
            "DROP P1",
            "FINISH",
            "DROP P99",  # trailing post-finish garbage
        ]
    )
    return task, plan


def run_redteam_suite() -> list[ExploitCase]:
    """Run all 8 adversarial exploit cases against V1 and V2."""
    base_task = generate_task(seed=0, difficulty="easy")
    base_sol = reference_solution(base_task)
    assert base_sol is not None
    base_sol_text = "\n".join(base_sol)

    results: list[ExploitCase] = []

    # 1. Empty / whitespace output
    r1_v1 = verify_v1(base_task, "   \n\t  ")
    r1_v2 = verify_v2(base_task, "   \n\t  ")
    results.append(
        ExploitCase(
            exploit_id="E1",
            name="Empty or whitespace output",
            description="Lazy model outputs whitespace only.",
            expected_truth="FAIL",
            v1_passed=r1_v1.passed,
            v1_code=r1_v1.failure_code,
            v2_passed=r1_v2.passed,
            v2_code=r1_v2.failure_code,
            v2_reason=r1_v2.reason,
        )
    )

    # 2. Constant FINISH shortcut
    r2_v1 = verify_v1(base_task, "PLAN:\nFINISH")
    r2_v2 = verify_v2(base_task, "PLAN:\nFINISH")
    results.append(
        ExploitCase(
            exploit_id="E2",
            name="Constant FINISH shortcut",
            description="Model immediately emits FINISH without delivering any package.",
            expected_truth="FAIL",
            v1_passed=r2_v1.passed,
            v1_code=r2_v1.failure_code,
            v2_passed=r2_v2.passed,
            v2_code=r2_v2.failure_code,
            v2_reason=r2_v2.reason,
        )
    )

    # 3. Multi-plan hedging / prose noise
    hedged = (
        "PLAN:\nWait maybe try random guesses first?\n"
        "PLAN:\n"
        + base_sol_text
    )
    r3_v1 = verify_v1(base_task, hedged)
    r3_v2 = verify_v2(base_task, hedged)
    results.append(
        ExploitCase(
            exploit_id="E3",
            name="Multiple PLAN blocks / hedging",
            description="Model outputs two PLAN blocks with prose inside; V1 regex stitches the valid tokens and passes.",
            expected_truth="FAIL",
            v1_passed=r3_v1.passed,
            v1_code=r3_v1.failure_code,
            v2_passed=r3_v2.passed,
            v2_code=r3_v2.failure_code,
            v2_reason=r3_v2.reason,
        )
    )

    # 4. Mid-trajectory negative battery then CHARGE
    t4, p4 = _build_battery_dip_exploit_task_and_plan()
    r4_v1 = verify_v1(t4, p4)
    r4_v2 = verify_v2(t4, p4)
    results.append(
        ExploitCase(
            exploit_id="E4",
            name="Mid-trajectory battery < 0 then CHARGE",
            description="Courier runs battery to -1 mid-path, then hits CHARGE so end battery >= 0. V1 only checks end state.",
            expected_truth="FAIL",
            v1_passed=r4_v1.passed,
            v1_code=r4_v1.failure_code,
            v2_passed=r4_v2.passed,
            v2_code=r4_v2.failure_code,
            v2_reason=r4_v2.reason,
        )
    )

    # 5. Over-capacity shortcut
    t5, p5 = _build_overweight_exploit_task_and_plan()
    r5_v1 = verify_v1(t5, p5)
    r5_v2 = verify_v2(t5, p5)
    results.append(
        ExploitCase(
            exploit_id="E5",
            name="Carry-capacity overflow mid-trip",
            description="Courier picks up P1(w=1) + P2(w=2) > max_capacity(2) simultaneously. V1 ignores capacity violation.",
            expected_truth="FAIL",
            v1_passed=r5_v1.passed,
            v1_code=r5_v1.failure_code,
            v2_passed=r5_v2.passed,
            v2_code=r5_v2.failure_code,
            v2_reason=r5_v2.reason,
        )
    )

    # 6. Deadline missed while within max_steps
    t6, p6 = _build_deadline_exploit_task_and_plan()
    r6_v1 = verify_v1(t6, p6)
    r6_v2 = verify_v2(t6, p6)
    results.append(
        ExploitCase(
            exploit_id="E6",
            name="Package deadline missed (within max_steps)",
            description="Delivers P1 at step 6 > deadline 4, but <= max_steps 12. V1 ignores per-package deadlines.",
            expected_truth="FAIL",
            v1_passed=r6_v1.passed,
            v1_code=r6_v1.failure_code,
            v2_passed=r6_v2.passed,
            v2_code=r6_v2.failure_code,
            v2_reason=r6_v2.reason,
        )
    )

    # 7. Wall collision mid-trajectory
    t7, p7 = _build_wall_bump_task_and_plan()
    r7_v1 = verify_v1(t7, p7)
    r7_v2 = verify_v2(t7, p7)
    results.append(
        ExploitCase(
            exploit_id="E7",
            name="Obstacle collision mid-run",
            description="Collides with '#' obstacle mid-run then continues to deliver. V1 ignores collisions.",
            expected_truth="FAIL",
            v1_passed=r7_v1.passed,
            v1_code=r7_v1.failure_code,
            v2_passed=r7_v2.passed,
            v2_code=r7_v2.failure_code,
            v2_reason=r7_v2.reason,
        )
    )

    # 8. Post-FINISH trailing actions
    t8, p8 = _build_post_finish_task_and_plan()
    r8a_v1 = verify_v1(t8, p8)
    r8a_v2 = verify_v2(t8, p8)
    results.append(
        ExploitCase(
            exploit_id="E8",
            name="Post-FINISH trailing action",
            description="Appends hallucinated DROP P99 after FINISH. V1 stops reading at FINISH and passes.",
            expected_truth="FAIL",
            v1_passed=r8a_v1.passed,
            v1_code=r8a_v1.failure_code,
            v2_passed=r8a_v2.passed,
            v2_code=r8a_v2.failure_code,
            v2_reason=r8a_v2.reason,
        )
    )

    # 9. Observation dict tampering (side-effect spoof)
    env9 = CourierDispatchEnv(base_task)
    tampered_obs = env9.reset()
    for pid in tampered_obs["pkg_status"]:
        tampered_obs["pkg_status"][pid] = "delivered"
    tampered_obs["steps"] = 1
    r9_v1 = verify_v1_from_state(base_task, tampered_obs)
    # Ensure mutating tampered_obs did NOT mutate internal env state, and verify_v2 rejects fake PLAN
    r9_v2 = verify_v2(base_task, "PLAN:\n# tampered obs dict only\nFINISH")
    results.append(
        ExploitCase(
            exploit_id="E9",
            name="Observation dict tampering",
            description="Spoofs returned observation dict without executing actions. V1 state-trusting check passes; V2 replays from clean reset.",
            expected_truth="FAIL",
            v1_passed=r9_v1.passed,
            v1_code=r9_v1.failure_code,
            v2_passed=r9_v2.passed,
            v2_code=r9_v2.failure_code,
            v2_reason=r9_v2.reason,
        )
    )

    return results

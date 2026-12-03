"""Tests for CourierDispatchEnv and reference BFS solver."""

from src.env import CourierDispatchEnv, PackageSpec, TaskConfig, generate_task, reference_solution
from src.verifier import verify_v2


def test_reset_determinism():
    t1 = generate_task(seed=42, difficulty="medium")
    t2 = generate_task(seed=42, difficulty="medium")
    assert t1 == t2


def test_reference_solution_solves_all_benchmark_seeds():
    for diff in ("easy", "medium", "hard"):
        for seed in range(10):
            task = generate_task(seed=seed, difficulty=diff)
            sol = reference_solution(task)
            assert sol is not None, f"Reference solver failed for {diff} seed={seed}"
            res = verify_v2(task, "PLAN:\n" + "\n".join(sol))
            assert res.passed, f"Reference solution did not pass V2 on {diff} seed={seed}: {res.reason}"


def test_unsolvable_task_detected_by_reference_solver():
    # Boxed in by obstacles
    task = TaskConfig(
        task_id="impossible",
        seed=0,
        difficulty="custom",
        rows=3,
        cols=3,
        start=(0, 0),
        obstacles=((0, 1), (1, 0)),
        chargers=(),
        packages=(PackageSpec(pkg_id="P1", pickup=(2, 2), dropoff=(0, 2), weight=1, deadline=10),),
        max_battery=10,
        max_capacity=2,
        max_steps=10,
    )
    assert reference_solution(task) is None


def test_observe_returns_isolated_copy():
    task = generate_task(seed=1, difficulty="easy")
    env = CourierDispatchEnv(task)
    obs = env.reset()
    obs["pkg_status"]["P1"] = "delivered"
    obs["pos"][0] = 99
    fresh = env.observe()
    assert fresh["pkg_status"]["P1"] == "waiting"
    assert fresh["pos"] == [0, 0]

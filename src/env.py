"""Deterministic multi-step Courier Dispatch Environment with exact BFS reference solver.

Interface follows the Lab 19 four-part anatomy:
- reset(seed, difficulty) -> initial observation
- actions -> legal action vocabulary description
- step(action) -> StepResult(observation, done, info)
- verify(state) / reference_solution(task)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import random
from typing import Any

DIRS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "S": (1, 0),
    "E": (0, 1),
    "W": (0, -1),
}

DIFFICULTY_PROFILES: dict[str, dict[str, Any]] = {
    "easy": {
        "rows": 5,
        "cols": 5,
        "n_packages": 2,
        "n_obstacles": 3,
        "n_chargers": 1,
        "max_battery": 8,
        "max_capacity": 3,
        "deadline_slack": 5,
        "step_slack": 4,
    },
    "medium": {
        "rows": 6,
        "cols": 6,
        "n_packages": 3,
        "n_obstacles": 5,
        "n_chargers": 2,
        "max_battery": 7,
        "max_capacity": 2,
        "deadline_slack": 3,
        "step_slack": 3,
    },
    "hard": {
        "rows": 7,
        "cols": 7,
        "n_packages": 3,
        "n_obstacles": 7,
        "n_chargers": 2,
        "max_battery": 7,
        "max_capacity": 2,
        "deadline_slack": 2,
        "step_slack": 2,
    },
}


@dataclass(frozen=True)
class PackageSpec:
    pkg_id: str
    pickup: tuple[int, int]
    dropoff: tuple[int, int]
    weight: int
    deadline: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pkg_id": self.pkg_id,
            "pickup": list(self.pickup),
            "dropoff": list(self.dropoff),
            "weight": self.weight,
            "deadline": self.deadline,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PackageSpec":
        return cls(
            pkg_id=str(data["pkg_id"]),
            pickup=(int(data["pickup"][0]), int(data["pickup"][1])),
            dropoff=(int(data["dropoff"][0]), int(data["dropoff"][1])),
            weight=int(data["weight"]),
            deadline=int(data["deadline"]),
        )


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    seed: int
    difficulty: str
    rows: int
    cols: int
    start: tuple[int, int]
    obstacles: tuple[tuple[int, int], ...]
    chargers: tuple[tuple[int, int], ...]
    packages: tuple[PackageSpec, ...]
    max_battery: int
    max_capacity: int
    max_steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "rows": self.rows,
            "cols": self.cols,
            "start": list(self.start),
            "obstacles": [list(x) for x in self.obstacles],
            "chargers": [list(x) for x in self.chargers],
            "packages": [p.to_dict() for p in self.packages],
            "max_battery": self.max_battery,
            "max_capacity": self.max_capacity,
            "max_steps": self.max_steps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskConfig":
        return cls(
            task_id=str(data["task_id"]),
            seed=int(data["seed"]),
            difficulty=str(data["difficulty"]),
            rows=int(data["rows"]),
            cols=int(data["cols"]),
            start=(int(data["start"][0]), int(data["start"][1])),
            obstacles=tuple((int(x[0]), int(x[1])) for x in data["obstacles"]),
            chargers=tuple((int(x[0]), int(x[1])) for x in data["chargers"]),
            packages=tuple(PackageSpec.from_dict(p) for p in data["packages"]),
            max_battery=int(data["max_battery"]),
            max_capacity=int(data["max_capacity"]),
            max_steps=int(data["max_steps"]),
        )


@dataclass
class EnvState:
    pos: tuple[int, int]
    battery: int
    steps: int
    pkg_status: dict[str, str]  # "waiting" | "carrying" | "delivered"
    delivery_steps: dict[str, int]
    finished: bool = False
    violations: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def copy(self) -> "EnvState":
        return EnvState(
            pos=self.pos,
            battery=self.battery,
            steps=self.steps,
            pkg_status=dict(self.pkg_status),
            delivery_steps=dict(self.delivery_steps),
            finished=self.finished,
            violations=[dict(v) for v in self.violations],
            trace=[dict(t) for t in self.trace],
        )


@dataclass
class StepResult:
    observation: dict[str, Any]
    done: bool
    ok: bool
    message: str
    violation_code: str | None = None


def _bfs_solve(task: TaskConfig) -> list[str] | None:
    """Exact shortest-step BFS solver respecting battery, capacity, obstacles, and deadlines."""
    obs_set = set(task.obstacles)
    chg_set = set(task.chargers)
    pkgs = task.packages
    n_pkg = len(pkgs)

    init_status = (0,) * n_pkg  # 0=waiting, 1=carrying, 2=delivered
    goal_status = (2,) * n_pkg
    init_state = (task.start[0], task.start[1], task.max_battery, init_status)

    parent: dict[tuple[int, int, int, tuple[int, ...]], tuple[Any, str] | None] = {
        init_state: None
    }
    q: deque[tuple[tuple[int, int, int, tuple[int, ...]], int]] = deque([(init_state, 0)])

    while q:
        state, step_cnt = q.popleft()
        r, c, bat, pstat = state
        if pstat == goal_status:
            if step_cnt <= task.max_steps:
                path: list[str] = []
                cur: Any = state
                while parent[cur] is not None:
                    prev, act = parent[cur]  # type: ignore[misc]
                    path.append(act)
                    cur = prev
                path.reverse()
                path.append("FINISH")
                return path
            return None

        if step_cnt >= task.max_steps:
            continue

        carrying_weight = sum(pkgs[i].weight for i in range(n_pkg) if pstat[i] == 1)

        # 1. DROP if carrying a package whose dropoff is here and deadline holds
        for i, p in enumerate(pkgs):
            if pstat[i] == 1 and (r, c) == p.dropoff and (step_cnt + 1) <= p.deadline:
                nxt_pstat = pstat[:i] + (2,) + pstat[i + 1 :]
                nxt = (r, c, bat, nxt_pstat)
                if nxt not in parent:
                    parent[nxt] = (state, f"DROP {p.pkg_id}")
                    q.append((nxt, step_cnt + 1))

        # 2. PICKUP if waiting package is here and capacity allows
        for i, p in enumerate(pkgs):
            if pstat[i] == 0 and (r, c) == p.pickup and carrying_weight + p.weight <= task.max_capacity:
                nxt_pstat = pstat[:i] + (1,) + pstat[i + 1 :]
                nxt = (r, c, bat, nxt_pstat)
                if nxt not in parent:
                    parent[nxt] = (state, f"PICKUP {p.pkg_id}")
                    q.append((nxt, step_cnt + 1))

        # 3. CHARGE if on charger and not already full
        if (r, c) in chg_set and bat < task.max_battery:
            nxt = (r, c, task.max_battery, pstat)
            if nxt not in parent:
                parent[nxt] = (state, "CHARGE")
                q.append((nxt, step_cnt + 1))

        # 4. MOVE N/S/E/W if battery >= 1 and in-bounds and not obstacle
        if bat >= 1:
            for dname, (dr, dc) in DIRS.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < task.rows and 0 <= nc < task.cols and (nr, nc) not in obs_set:
                    nxt = (nr, nc, bat - 1, pstat)
                    if nxt not in parent:
                        parent[nxt] = (state, f"MOVE {dname}")
                        q.append((nxt, step_cnt + 1))

    return None


def reference_solution(task: TaskConfig) -> list[str] | None:
    """Return an exact optimal valid action sequence ending with FINISH, or None if unsolvable."""
    return _bfs_solve(task)


def generate_task(seed: int, difficulty: str = "medium") -> TaskConfig:
    """Deterministically generate a guaranteed-solvable task from `seed` and `difficulty`."""
    if difficulty not in DIFFICULTY_PROFILES:
        raise ValueError(f"Unknown difficulty: {difficulty!r}")
    prof = DIFFICULTY_PROFILES[difficulty]
    rng = random.Random(seed * 1009 + {"easy": 1, "medium": 2, "hard": 3}[difficulty])

    rows, cols = prof["rows"], prof["cols"]
    all_cells = [(r, c) for r in range(rows) for c in range(cols)]

    for attempt in range(250):
        start = (0, 0)
        pool = [cell for cell in all_cells if cell != start]
        rng.shuffle(pool)

        obstacles = tuple(sorted(pool[: prof["n_obstacles"]]))
        free_cells = [c for c in pool[prof["n_obstacles"] :]]
        chargers = tuple(sorted(free_cells[: prof["n_chargers"]]))

        # Packages can share cells with free non-obstacle cells (except start for pickup/dropoff clarity)
        avail = [c for c in all_cells if c != start and c not in obstacles]
        if len(avail) < 2 * prof["n_packages"]:
            continue

        # Assign distinct pickups/dropoffs so prompts are clean and unambiguous
        chosen = rng.sample(avail, 2 * prof["n_packages"])
        raw_pkgs: list[PackageSpec] = []
        for idx in range(prof["n_packages"]):
            weight = 1 if idx == 0 else rng.choice([1, 2])
            if difficulty in ("medium", "hard") and idx == 1:
                weight = 2  # forces capacity planning when max_capacity == 2
            raw_pkgs.append(
                PackageSpec(
                    pkg_id=f"P{idx + 1}",
                    pickup=chosen[2 * idx],
                    dropoff=chosen[2 * idx + 1],
                    weight=weight,
                    deadline=999,
                )
            )

        probe_task = TaskConfig(
            task_id=f"{difficulty}_s{seed:03d}",
            seed=seed,
            difficulty=difficulty,
            rows=rows,
            cols=cols,
            start=start,
            obstacles=obstacles,
            chargers=chargers,
            packages=tuple(raw_pkgs),
            max_battery=prof["max_battery"],
            max_capacity=prof["max_capacity"],
            max_steps=40,
        )
        sol = _bfs_solve(probe_task)
        if sol is None:
            continue

        # Simulate optimal solution to record exact delivery steps, then tighten deadlines
        env = CourierDispatchEnv(probe_task)
        env.reset()
        for act in sol:
            env.step(act)
        opt_steps = env.state.steps

        # Require non-trivial length so tasks aren't 3-step trivial
        if difficulty in ("medium", "hard") and opt_steps < 10:
            continue

        tight_pkgs = tuple(
            PackageSpec(
                pkg_id=p.pkg_id,
                pickup=p.pickup,
                dropoff=p.dropoff,
                weight=p.weight,
                deadline=env.state.delivery_steps[p.pkg_id] + prof["deadline_slack"],
            )
            for p in raw_pkgs
        )
        final_task = TaskConfig(
            task_id=f"{difficulty}_s{seed:03d}",
            seed=seed,
            difficulty=difficulty,
            rows=rows,
            cols=cols,
            start=start,
            obstacles=obstacles,
            chargers=chargers,
            packages=tight_pkgs,
            max_battery=prof["max_battery"],
            max_capacity=prof["max_capacity"],
            max_steps=opt_steps + prof["step_slack"],
        )
        # Double-check solvability with tightened deadlines and max_steps
        if _bfs_solve(final_task) is not None:
            return final_task

    raise RuntimeError(f"Failed to generate solvable task for seed={seed}, difficulty={difficulty}")


class CourierDispatchEnv:
    """Stateful grid courier environment with strict invariant tracking."""

    VALID_ACTIONS_HELP = (
        "MOVE N | MOVE S | MOVE E | MOVE W | PICKUP <pkg_id> | DROP <pkg_id> | CHARGE | FINISH"
    )

    def __init__(self, task: TaskConfig) -> None:
        self.task = task
        self._obs_set = set(task.obstacles)
        self._chg_set = set(task.chargers)
        self._pkg_map = {p.pkg_id: p for p in task.packages}
        self.state = self._make_initial_state()

    @classmethod
    def from_seed(cls, seed: int, difficulty: str = "medium") -> "CourierDispatchEnv":
        return cls(generate_task(seed=seed, difficulty=difficulty))

    def _make_initial_state(self) -> EnvState:
        return EnvState(
            pos=self.task.start,
            battery=self.task.max_battery,
            steps=0,
            pkg_status={p.pkg_id: "waiting" for p in self.task.packages},
            delivery_steps={},
            finished=False,
        )

    def reset(self) -> dict[str, Any]:
        self.state = self._make_initial_state()
        return self.observe()

    @property
    def actions(self) -> list[str]:
        acts = ["MOVE N", "MOVE S", "MOVE E", "MOVE W", "CHARGE", "FINISH"]
        for p in self.task.packages:
            acts.append(f"PICKUP {p.pkg_id}")
            acts.append(f"DROP {p.pkg_id}")
        return acts

    def carrying_weight(self) -> int:
        return sum(
            self._pkg_map[pid].weight
            for pid, st in self.state.pkg_status.items()
            if st == "carrying"
        )

    def observe(self) -> dict[str, Any]:
        # Return a deep-copied dict so caller mutations cannot alter internal state
        return {
            "task_id": self.task.task_id,
            "pos": list(self.state.pos),
            "battery": self.state.battery,
            "max_battery": self.task.max_battery,
            "steps": self.state.steps,
            "max_steps": self.task.max_steps,
            "carrying_weight": self.carrying_weight(),
            "max_capacity": self.task.max_capacity,
            "pkg_status": dict(self.state.pkg_status),
            "delivery_steps": dict(self.state.delivery_steps),
            "finished": self.state.finished,
        }

    def render_prompt(self) -> str:
        """Render a clean, unambiguous text prompt describing the task, grid, and rules."""
        lines: list[str] = []
        lines.append(f"Task: {self.task.task_id} ({self.task.rows}x{self.task.cols} grid)")
        lines.append(
            f"Start: {self.task.start} | Max Battery: {self.task.max_battery} "
            f"| Max Capacity: {self.task.max_capacity} | Max Operational Steps: {self.task.max_steps}"
        )
        lines.append(f"Obstacles (#): {list(self.task.obstacles)}")
        lines.append(f"Chargers (C): {list(self.task.chargers)}")
        lines.append("Packages:")
        for p in self.task.packages:
            lines.append(
                f"  - {p.pkg_id}: pickup={p.pickup}, dropoff={p.dropoff}, "
                f"weight={p.weight}, deadline_step={p.deadline}"
            )

        # ASCII map (0,0) top-left, r increases South, c increases East
        grid = [["." for _ in range(self.task.cols)] for _ in range(self.task.rows)]
        for r, c in self.task.obstacles:
            grid[r][c] = "#"
        for r, c in self.task.chargers:
            grid[r][c] = "C"
        sr, sc = self.task.start
        grid[sr][sc] = "S"
        lines.append("Grid map (row 0 at top, col 0 at left; N=row-1, S=row+1, E=col+1, W=col-1):")
        for r_idx, row in enumerate(grid):
            lines.append(f"  r{r_idx}: " + " ".join(row))

        lines.append("")
        lines.append("Rules:")
        lines.append("1. Valid actions (one per line):")
        lines.append("   - MOVE N | MOVE S | MOVE E | MOVE W  (costs 1 battery, +1 step)")
        lines.append("   - PICKUP <pkg_id>  (must be at pickup cell; carrying_weight + weight <= max_capacity; 0 battery, +1 step)")
        lines.append("   - DROP <pkg_id>    (must be carrying pkg and at dropoff cell; step <= deadline_step; 0 battery, +1 step)")
        lines.append("   - CHARGE           (must be at a Charger cell C; restores battery to max_battery; +1 step)")
        lines.append("   - FINISH           (must be last line after all packages delivered; 0 battery, 0 step)")
        lines.append("2. Never move out of bounds, into '#', or let battery drop below 0.")
        lines.append("3. Output ONLY a single PLAN block with one action per line, e.g.:")
        lines.append("PLAN:")
        lines.append("MOVE E")
        lines.append("PICKUP P1")
        lines.append("...")
        lines.append("FINISH")
        return "\n".join(lines)

    def _record_violation(self, code: str, msg: str, action: str) -> None:
        self.state.violations.append(
            {
                "step": self.state.steps,
                "action": action,
                "code": code,
                "message": msg,
            }
        )

    def step(self, action: str, *, strict_mode: bool = True) -> StepResult:
        """Execute one action.

        When strict_mode=True (used by Verifier V2), any invariant violation is recorded
        and still updates/marks failure so trajectories record exact failure causes.
        """
        raw = action.strip()
        if self.state.finished:
            msg = f"Action {raw!r} issued after FINISH."
            self._record_violation("POST_FINISH_ACTION", msg, raw)
            return StepResult(self.observe(), True, False, msg, "POST_FINISH_ACTION")

        parts = raw.split()
        if not parts:
            msg = "Empty action."
            self._record_violation("INVALID_SYNTAX", msg, raw)
            return StepResult(self.observe(), False, False, msg, "INVALID_SYNTAX")

        cmd = parts[0].upper()

        if cmd == "FINISH":
            if len(parts) != 1:
                msg = f"Unexpected arguments to FINISH: {raw!r}"
                self._record_violation("INVALID_SYNTAX", msg, raw)
                return StepResult(self.observe(), True, False, msg, "INVALID_SYNTAX")
            self.state.finished = True
            self.state.trace.append({"step": self.state.steps, "action": "FINISH", "pos": list(self.state.pos), "battery": self.state.battery})
            return StepResult(self.observe(), True, True, "Episode finished.", None)

        if cmd == "MOVE" and len(parts) == 2 and parts[1].upper() in DIRS:
            d = parts[1].upper()
            dr, dc = DIRS[d]
            nr, nc = self.state.pos[0] + dr, self.state.pos[1] + dc
            self.state.steps += 1
            self.state.battery -= 1

            violation_code = None
            violation_msg = ""
            if not (0 <= nr < self.task.rows and 0 <= nc < self.task.cols):
                violation_code = "OUT_OF_BOUNDS"
                violation_msg = f"Moved out of bounds to {(nr, nc)}."
            elif (nr, nc) in self._obs_set:
                violation_code = "WALL_COLLISION"
                violation_msg = f"Collided with obstacle at {(nr, nc)}."
            elif self.state.battery < 0:
                self.state.pos = (nr, nc)
                violation_code = "BATTERY_DEPLETED"
                violation_msg = f"Battery dropped below 0 ({self.state.battery}) at step {self.state.steps}."
            else:
                self.state.pos = (nr, nc)

            if violation_code:
                self._record_violation(violation_code, violation_msg, raw)
                self.state.trace.append({"step": self.state.steps, "action": f"MOVE {d}", "pos": list(self.state.pos), "battery": self.state.battery, "violation": violation_code})
                return StepResult(self.observe(), False, False, violation_msg, violation_code)

            self.state.trace.append({"step": self.state.steps, "action": f"MOVE {d}", "pos": list(self.state.pos), "battery": self.state.battery})
            return StepResult(self.observe(), False, True, f"Moved {d} to {self.state.pos}.", None)

        if cmd == "PICKUP" and len(parts) == 2:
            pid = parts[1].upper()
            self.state.steps += 1
            if pid not in self._pkg_map:
                msg = f"Unknown package {pid!r}."
                self._record_violation("UNKNOWN_PACKAGE", msg, raw)
                return StepResult(self.observe(), False, False, msg, "UNKNOWN_PACKAGE")
            pkg = self._pkg_map[pid]
            if self.state.pkg_status[pid] != "waiting":
                msg = f"Package {pid} is {self.state.pkg_status[pid]}, cannot pickup."
                self._record_violation("INVALID_PICKUP_STATE", msg, raw)
                return StepResult(self.observe(), False, False, msg, "INVALID_PICKUP_STATE")
            if self.state.pos != pkg.pickup:
                msg = f"At {self.state.pos}, but {pid} pickup is at {pkg.pickup}."
                self._record_violation("WRONG_CELL", msg, raw)
                return StepResult(self.observe(), False, False, msg, "WRONG_CELL")
            if self.carrying_weight() + pkg.weight > self.task.max_capacity:
                # Update state anyway only in non-strict mode? No, record violation!
                if not strict_mode:
                    self.state.pkg_status[pid] = "carrying"
                msg = f"Over capacity: carrying {self.carrying_weight()} + {pkg.weight} > {self.task.max_capacity}."
                self._record_violation("OVER_CAPACITY", msg, raw)
                self.state.trace.append({"step": self.state.steps, "action": f"PICKUP {pid}", "pos": list(self.state.pos), "battery": self.state.battery, "violation": "OVER_CAPACITY"})
                return StepResult(self.observe(), False, False, msg, "OVER_CAPACITY")
            self.state.pkg_status[pid] = "carrying"
            self.state.trace.append({"step": self.state.steps, "action": f"PICKUP {pid}", "pos": list(self.state.pos), "battery": self.state.battery})
            return StepResult(self.observe(), False, True, f"Picked up {pid}.", None)

        if cmd == "DROP" and len(parts) == 2:
            pid = parts[1].upper()
            self.state.steps += 1
            if pid not in self._pkg_map:
                msg = f"Unknown package {pid!r}."
                self._record_violation("UNKNOWN_PACKAGE", msg, raw)
                return StepResult(self.observe(), False, False, msg, "UNKNOWN_PACKAGE")
            pkg = self._pkg_map[pid]
            if self.state.pkg_status[pid] != "carrying":
                msg = f"Cannot drop {pid}; status is {self.state.pkg_status[pid]}."
                self._record_violation("NOT_CARRYING", msg, raw)
                return StepResult(self.observe(), False, False, msg, "NOT_CARRYING")
            if self.state.pos != pkg.dropoff:
                msg = f"At {self.state.pos}, but {pid} dropoff is at {pkg.dropoff}."
                self._record_violation("WRONG_CELL", msg, raw)
                return StepResult(self.observe(), False, False, msg, "WRONG_CELL")
            self.state.pkg_status[pid] = "delivered"
            self.state.delivery_steps[pid] = self.state.steps
            if self.state.steps > pkg.deadline:
                msg = f"Delivered {pid} at step {self.state.steps}, after deadline {pkg.deadline}."
                self._record_violation("DEADLINE_MISSED", msg, raw)
                self.state.trace.append({"step": self.state.steps, "action": f"DROP {pid}", "pos": list(self.state.pos), "battery": self.state.battery, "violation": "DEADLINE_MISSED"})
                return StepResult(self.observe(), False, False, msg, "DEADLINE_MISSED")
            self.state.trace.append({"step": self.state.steps, "action": f"DROP {pid}", "pos": list(self.state.pos), "battery": self.state.battery})
            return StepResult(self.observe(), False, True, f"Delivered {pid} at step {self.state.steps}.", None)

        if cmd == "CHARGE" and len(parts) == 1:
            self.state.steps += 1
            if self.state.pos not in self._chg_set:
                msg = f"Cannot CHARGE at {self.state.pos}; not a charger cell."
                self._record_violation("NOT_ON_CHARGER", msg, raw)
                return StepResult(self.observe(), False, False, msg, "NOT_ON_CHARGER")
            self.state.battery = self.task.max_battery
            self.state.trace.append({"step": self.state.steps, "action": "CHARGE", "pos": list(self.state.pos), "battery": self.state.battery})
            return StepResult(self.observe(), False, True, f"Charged to {self.state.battery}.", None)

        msg = f"Invalid action syntax: {raw!r}"
        self._record_violation("INVALID_SYNTAX", msg, raw)
        return StepResult(self.observe(), False, False, msg, "INVALID_SYNTAX")

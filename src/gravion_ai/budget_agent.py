"""Budget-aware agent mode for Gravion AI.

An agent that runs on a fixed credit budget, the way a careful operator
runs a metered server:

- A **budget ledger** tracks configured credits (simulated units the
  owner sets — never real money, never a wallet). Every task debits
  the ledger; successful tasks may credit it back if the owner
  configures a reward.
- A **tier downgrade policy**: while the budget is healthy the agent
  uses the Max model tier; as the remaining fraction drops it steps
  down to Pro, then Lite, so a shrinking budget buys more, cheaper
  steps instead of a few expensive ones.
- A **hard stop at zero**: when the budget is exhausted the agent
  terminates itself cleanly, saving its state first. It never spends
  past zero and never borrows.
- A **spawn policy**: after a run of successful tasks with budget to
  spare, the agent may spawn a worker clone, splitting its budget
  with the child. Spawning is capped (max workers, max depth) and
  the owner can disable it.
- A **kill switch**: the owner can stop the agent (and its workers)
  at any moment; state is saved on the way out.

Everything is owner-controlled and simulated: credits are numbers in
a ledger, model tiers are labels the deployment maps to real
endpoints, and no payment, wallet, or external account is touched.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

TIER_ORDER = ("max", "pro", "lite")

# Cost in credits of one task step per tier. Owners may override.
DEFAULT_TIER_COSTS = {"max": 10.0, "pro": 4.0, "lite": 1.0}

# Remaining-budget fraction at or below which the agent steps down.
DEFAULT_DOWNGRADE_AT = {"pro": 0.5, "lite": 0.2}


@dataclass
class LedgerEntry:
    at: float
    kind: str  # debit | credit | spawn_split | refund
    amount: float
    balance_after: float
    note: str = ""


@dataclass
class BudgetLedger:
    """Configured-credit ledger. Balance never goes below zero."""

    initial: float
    balance: float = field(init=False)
    entries: list[LedgerEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.initial < 0:
            raise ValueError("initial budget cannot be negative")
        self.balance = float(self.initial)

    @property
    def fraction_left(self) -> float:
        if self.initial == 0:
            return 0.0
        return max(0.0, self.balance / self.initial)

    def debit(self, amount: float, note: str = "") -> bool:
        """Spend credits. Returns False (spending nothing) if unaffordable."""
        if amount < 0:
            raise ValueError("debit amount cannot be negative")
        if amount > self.balance:
            return False
        self.balance -= amount
        self.entries.append(
            LedgerEntry(time.time(), "debit", amount, self.balance, note)
        )
        return True

    def credit(self, amount: float, note: str = "") -> None:
        if amount < 0:
            raise ValueError("credit amount cannot be negative")
        self.balance += amount
        self.entries.append(
            LedgerEntry(time.time(), "credit", amount, self.balance, note)
        )

    def split(self, amount: float, note: str = "") -> bool:
        """Move credits out to a spawned worker."""
        if amount < 0 or amount > self.balance:
            return False
        self.balance -= amount
        self.entries.append(
            LedgerEntry(time.time(), "spawn_split", amount, self.balance, note)
        )
        return True


@dataclass
class BudgetPolicy:
    tier_costs: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_TIER_COSTS)
    )
    downgrade_at: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_DOWNGRADE_AT)
    )
    reward_per_success: float = 0.0
    spawn_after_successes: int = 3
    spawn_min_fraction: float = 0.6
    spawn_budget_share: float = 0.25
    max_workers: int = 4
    max_depth: int = 2
    allow_spawn: bool = True

    def tier_for(self, fraction_left: float) -> str:
        if fraction_left <= self.downgrade_at.get("lite", 0.2):
            return "lite"
        if fraction_left <= self.downgrade_at.get("pro", 0.5):
            return "pro"
        return "max"


@dataclass
class TaskResult:
    ok: bool
    output: object = None
    note: str = ""


class BudgetAgent:
    """A worker that lives on its budget and stops when it is gone."""

    def __init__(
        self,
        budget: float,
        policy: Optional[BudgetPolicy] = None,
        name: str = "gravion-worker",
        depth: int = 0,
        state_path: Optional[str | Path] = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:8]
        self.name = name
        self.depth = depth
        self.policy = policy or BudgetPolicy()
        self.ledger = BudgetLedger(budget)
        self.state_path = Path(state_path) if state_path else None
        self.alive = True
        self.killed = False
        self.success_streak = 0
        self.tasks_done = 0
        self.tasks_failed = 0
        self.workers: list["BudgetAgent"] = []
        self.stop_reason = ""

    # -- owner controls -------------------------------------------------
    def kill(self) -> None:
        """Owner kill switch: stop this agent and every worker under it."""
        self.killed = True
        self._terminate("killed by owner")
        for worker in self.workers:
            worker.kill()

    # -- core loop ------------------------------------------------------
    def current_tier(self) -> str:
        return self.policy.tier_for(self.ledger.fraction_left)

    def run_task(
        self, task: Callable[[str], TaskResult], note: str = ""
    ) -> Optional[TaskResult]:
        """Run one task at the tier the budget affords.

        Returns None when the agent is stopped (dead, killed, or the
        budget cannot pay for even the cheapest tier).
        """
        if not self.alive:
            return None
        tier = self.current_tier()
        cost = self.policy.tier_costs[tier]
        if not self.ledger.debit(cost, note or f"task at {tier}"):
            # Cannot afford the current tier: try the cheapest one once.
            cheapest = min(self.policy.tier_costs, key=self.policy.tier_costs.get)
            if cheapest != tier and self.ledger.debit(
                self.policy.tier_costs[cheapest], f"task at {cheapest} (fallback)"
            ):
                tier = cheapest
            else:
                self._terminate("budget exhausted")
                return None
        result = task(tier)
        if result.ok:
            self.tasks_done += 1
            self.success_streak += 1
            if self.policy.reward_per_success > 0:
                self.ledger.credit(
                    self.policy.reward_per_success, "task success reward"
                )
            self._maybe_spawn()
        else:
            self.tasks_failed += 1
            self.success_streak = 0
        if self.ledger.balance <= 0:
            self._terminate("budget exhausted")
        return result

    def _maybe_spawn(self) -> Optional["BudgetAgent"]:
        p = self.policy
        if (
            not p.allow_spawn
            or self.killed
            or self.depth >= p.max_depth
            or len(self.workers) >= p.max_workers
            or self.success_streak < p.spawn_after_successes
            or self.ledger.fraction_left < p.spawn_min_fraction
        ):
            return None
        share = round(self.ledger.balance * p.spawn_budget_share, 6)
        if share <= 0 or not self.ledger.split(share, "worker spawn"):
            return None
        child = BudgetAgent(
            budget=share,
            policy=p,
            name=f"{self.name}-w{len(self.workers) + 1}",
            depth=self.depth + 1,
        )
        self.workers.append(child)
        self.success_streak = 0
        return child

    def _terminate(self, reason: str) -> None:
        if not self.alive:
            return
        self.alive = False
        self.stop_reason = reason
        self.save_state()

    # -- reporting ------------------------------------------------------
    def status(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "depth": self.depth,
            "alive": self.alive,
            "stop_reason": self.stop_reason,
            "tier": self.current_tier() if self.alive else None,
            "budget_initial": self.ledger.initial,
            "budget_left": round(self.ledger.balance, 6),
            "fraction_left": round(self.ledger.fraction_left, 4),
            "tasks_done": self.tasks_done,
            "tasks_failed": self.tasks_failed,
            "workers": [w.status() for w in self.workers],
            "ledger_entries": len(self.ledger.entries),
        }

    def save_state(self) -> Optional[Path]:
        if not self.state_path:
            return None
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": self.status(),
            "ledger": [asdict(e) for e in self.ledger.entries],
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.state_path

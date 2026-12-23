"""Tests for the budget-aware agent mode (simulated credits only)."""

import json

from gravion_ai.budget_agent import (
    BudgetAgent,
    BudgetLedger,
    BudgetPolicy,
    TaskResult,
)


def ok_task(tier):
    return TaskResult(ok=True, output=tier)


def fail_task(tier):
    return TaskResult(ok=False)


def test_ledger_never_goes_negative():
    ledger = BudgetLedger(10)
    assert ledger.debit(6)
    assert not ledger.debit(6)
    assert ledger.balance == 4
    ledger.credit(2)
    assert ledger.balance == 6
    assert ledger.fraction_left == 0.6


def test_tier_downgrades_as_budget_shrinks():
    policy = BudgetPolicy()
    assert policy.tier_for(1.0) == "max"
    assert policy.tier_for(0.5) == "pro"
    assert policy.tier_for(0.2) == "lite"
    assert policy.tier_for(0.0) == "lite"


def test_agent_steps_down_and_hard_stops_at_zero(tmp_path):
    state = tmp_path / "state.json"
    agent = BudgetAgent(budget=25, state_path=state)
    tiers = []
    while agent.alive:
        result = agent.run_task(lambda t: tiers.append(t) or ok_task(t))
        if result is None:
            break
    assert not agent.alive
    assert agent.stop_reason == "budget exhausted"
    assert agent.ledger.balance >= 0
    assert tiers[0] == "max"
    assert "lite" in tiers  # downgraded before dying
    saved = json.loads(state.read_text())
    assert saved["status"]["stop_reason"] == "budget exhausted"
    assert saved["ledger"]


def test_kill_switch_stops_agent_and_workers():
    agent = BudgetAgent(budget=1000)
    for _ in range(3):
        agent.run_task(ok_task)
    assert agent.workers, "success streak should spawn a worker"
    agent.kill()
    assert not agent.alive
    assert all(not w.alive for w in agent.workers)
    assert agent.run_task(ok_task) is None


def test_spawn_splits_budget_and_respects_caps():
    policy = BudgetPolicy(spawn_after_successes=2, max_workers=1)
    agent = BudgetAgent(budget=100, policy=policy)
    agent.run_task(ok_task)
    agent.run_task(ok_task)
    assert len(agent.workers) == 1
    child = agent.workers[0]
    assert child.ledger.initial > 0
    total = agent.ledger.balance + child.ledger.balance
    assert total <= 100  # split, never created from nothing
    for _ in range(4):
        agent.run_task(ok_task)
    assert len(agent.workers) == 1  # cap held


def test_no_spawn_when_budget_low_or_disabled():
    poor = BudgetAgent(budget=12)
    for _ in range(3):
        poor.run_task(ok_task)
    assert poor.workers == []
    off = BudgetAgent(budget=1000, policy=BudgetPolicy(allow_spawn=False))
    for _ in range(3):
        off.run_task(ok_task)
    assert off.workers == []


def test_reward_credits_back_and_failure_resets_streak():
    policy = BudgetPolicy(reward_per_success=5)
    agent = BudgetAgent(budget=50, policy=policy)
    agent.run_task(ok_task)
    assert agent.success_streak == 1
    agent.run_task(fail_task)
    assert agent.success_streak == 0
    assert agent.tasks_done == 1 and agent.tasks_failed == 1
    status = agent.status()
    assert status["alive"] and status["tier"] in ("max", "pro", "lite")

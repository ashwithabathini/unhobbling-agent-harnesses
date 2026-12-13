"""Tests for the harness anti-pattern simulation."""

import numpy as np
import pytest

from harness_sim import (
    PATTERN_NAMES,
    build_configs,
    make_tasks,
    pattern_effect,
    run_config,
    run_task,
)


@pytest.fixture(scope="module")
def tasks():
    return make_tasks()


def test_nine_patterns_match_post():
    assert len(PATTERN_NAMES) == 9
    assert PATTERN_NAMES == [
        "verification_rituals", "redundant_review", "reasoning_scaffolds",
        "fixed_process", "narrow_tools", "mandatory_subagents",
        "undersized_budget", "no_time_signal", "boosters",
    ]


def test_task_set_shape(tasks):
    assert len(tasks) == 60
    tiers = [t.tier for t in tasks]
    assert tiers.count("easy") == 20
    assert tiers.count("medium") == 25
    assert tiers.count("hard") == 15


def test_determinism(tasks):
    a = run_config(tasks, "strong", {"verification_rituals"}, seed=42)
    b = run_config(tasks, "strong", {"verification_rituals"}, seed=42)
    assert a == b


def test_configs_cover_ablations():
    configs = build_configs()
    assert configs["unhobbled"] == set()
    assert configs["fully_hobbled"] == set(PATTERN_NAMES)
    for name in PATTERN_NAMES:
        assert configs[f"remove_{name}"] == set(PATTERN_NAMES) - {name}
        assert configs[f"only_{name}"] == {name}


def test_unhobbled_cheaper_per_completed_for_strong(tasks):
    h = run_config(tasks, "strong", set(PATTERN_NAMES), seed=1)
    u = run_config(tasks, "strong", set(), seed=1)
    assert u["tokens_per_completed"] < h["tokens_per_completed"]
    assert u["success_rate"] >= h["success_rate"] - 0.02


def test_redundant_review_costs_about_89pct_more_tokens(tasks):
    u = run_config(tasks, "strong", set(), seed=2)
    r = run_config(tasks, "strong", {"redundant_review"}, seed=2)
    pct = 100 * (r["tokens_per_task"] / u["tokens_per_task"] - 1)
    assert 80 < pct < 100  # post: +89%


def test_verification_ritual_helps_weak_not_strong(tasks):
    # Average over seeds to average out Bernoulli noise.
    def mean_success(cap, active):
        return np.mean([
            run_config(tasks, cap, active, seed=100 + s)["success_rate"]
            for s in range(20)
        ])
    weak_gain = mean_success("weak", {"verification_rituals"}) - mean_success("weak", set())
    strong_gain = mean_success("strong", {"verification_rituals"}) - mean_success("strong", set())
    assert weak_gain > 0.02
    assert abs(strong_gain) < 0.02


def test_undersized_budget_hurts_long_tasks(tasks):
    long_tasks = [t for t in tasks if t.long_horizon]
    assert long_tasks
    def mean_success(active):
        return np.mean([
            run_config(long_tasks, "strong", active, seed=200 + s)["success_rate"]
            for s in range(20)
        ])
    assert mean_success({"undersized_budget"}) < mean_success(set()) - 0.08


def test_budget_cap_bounds_tokens(tasks):
    rng = np.random.default_rng(0)
    for t in tasks:
        r = run_task(t, "strong", {"undersized_budget"}, rng)
        # cap 4500 * 1.05 hand-off waste is the max spend when capped;
        # uncapped tasks spend their (smaller) need.
        assert r.tokens <= max(4500 * 1.05, t.base_tokens * 1.2 * 1.05) + 1e-6


def test_narrow_tools_ceiling_for_strong_on_general_tasks(tasks):
    general = [t for t in tasks if t.needs_general_tool]
    def mean_success(active):
        return np.mean([
            run_config(general, "strong", active, seed=300 + s)["success_rate"]
            for s in range(20)
        ])
    assert mean_success({"narrow_tools"}) < mean_success(set()) - 0.03


def test_pattern_effects_have_post_cost_signs(tasks):
    t = tasks[0]
    assert pattern_effect("verification_rituals", t, "strong").token_mult == pytest.approx(1.23)
    assert pattern_effect("redundant_review", t, "strong").token_mult == pytest.approx(1.89)
    assert pattern_effect("mandatory_subagents", t, "strong").token_mult == pytest.approx(1.55)
    assert pattern_effect("boosters", t, "strong").token_mult == pytest.approx(1.11)


def test_success_probability_clipped(tasks):
    rng = np.random.default_rng(3)
    for t in tasks:
        r = run_task(t, "weak", set(PATTERN_NAMES), rng)
        assert isinstance(r.success, bool)
        assert r.tokens > 0 and r.steps > 0

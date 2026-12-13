"""Deterministic simulation of harness anti-patterns from Anthropic's
"Unhobbling agent harnesses" (Lance Martin, claude.dev, Dec 8 2026).

This is a *simulation*, not a measurement of any real model. A synthetic
agent attempts synthetic tasks; each of the nine anti-patterns named in
the post is a toggle that modifies success probability, token cost, and
step count (latency proxy). Effect sizes are calibrated to the post's
toy support-desk benchmark where the post gives numbers, and documented
as modelling choices where it does not.

The central modelling choice, following the post's thesis, is that most
patterns interact with agent capability: scaffolding that patched a gap
in weaker agents adds cost (or a ceiling) for stronger agents that no
longer have that gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Anti-patterns (post order, grouped by the post's three families)
# ---------------------------------------------------------------------------

PATTERNS: dict[str, dict] = {
    # Family 1: patching a gap the model no longer has
    "verification_rituals": {
        "family": "gap_patching",
        "post_effect": "cost +23%, no performance gain (toy benchmark)",
    },
    "redundant_review": {
        "family": "gap_patching",
        "post_effect": "reviewer on every tool call: cost +89%, no accuracy gain",
    },
    "reasoning_scaffolds": {
        "family": "gap_patching",
        "post_effect": "qualitative: scripted reasoning now unnecessary; may cause declines",
    },
    # Family 2: telling the model how to solve problems
    "fixed_process": {
        "family": "prescribing_process",
        "post_effect": "Claude Code removed >80% of system prompt, no measurable loss",
    },
    "narrow_tools": {
        "family": "prescribing_process",
        "post_effect": "qualitative: narrow tools become a ceiling for capable models",
    },
    "mandatory_subagents": {
        "family": "prescribing_process",
        "post_effect": "mandatory specialist delegation: cost +55%",
    },
    # Family 3: hiding or distorting resource signals
    "undersized_budget": {
        "family": "resource_signals",
        "post_effect": "6k-token budget: 41% of last 5 tickets resolved vs 100% at 40k",
    },
    "no_time_signal": {
        "family": "resource_signals",
        "post_effect": "qualitative: without elapsed time the model misjudges pacing",
    },
    "boosters": {
        "family": "resource_signals",
        "post_effect": "'be extra careful' booster: cost +11%",
    },
}

PATTERN_NAMES = list(PATTERNS.keys())

# Patterns that live in the prompt / instructions (used for the
# "80% prompt cut" analog configuration).
PROMPT_PATTERNS = [
    "verification_rituals",
    "reasoning_scaffolds",
    "fixed_process",
    "boosters",
]

CAPABILITIES = {
    # skill: base success offset; think_factor: token need multiplier
    # (stronger agents in the post think more, so a fixed small budget
    # bites them harder).
    "weak": {"skill": 0.62, "think_factor": 1.0},
    "strong": {"skill": 0.92, "think_factor": 1.2},
}


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

@dataclass
class Task:
    task_id: int
    tier: str                # easy / medium / hard
    difficulty: float        # 0..1
    steps_needed: int        # base tool steps
    tokens_per_step: float
    decomposable: bool       # splits naturally across sub-agents
    needs_general_tool: bool # narrow single-purpose tools are a ceiling here
    prescribed_mismatch: bool  # the fixed workflow's order is suboptimal here
    long_horizon: bool       # pacing / time-signal sensitive

    @property
    def base_tokens(self) -> float:
        return self.steps_needed * self.tokens_per_step


def make_tasks(seed: int = 7) -> list[Task]:
    """60 tasks: 20 easy, 25 medium, 15 hard. Fixed across run seeds so
    configs are compared on identical work."""
    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    tid = 0
    tiers = [("easy", 20, (0.05, 0.30), (3, 6)),
             ("medium", 25, (0.35, 0.65), (6, 12)),
             ("hard", 15, (0.70, 0.95), (12, 22))]
    for tier, count, (d_lo, d_hi), (s_lo, s_hi) in tiers:
        for _ in range(count):
            difficulty = float(rng.uniform(d_lo, d_hi))
            steps = int(rng.integers(s_lo, s_hi + 1))
            tasks.append(Task(
                task_id=tid,
                tier=tier,
                difficulty=difficulty,
                steps_needed=steps,
                tokens_per_step=float(rng.uniform(350, 550)),
                decomposable=bool(rng.random() < 0.45),
                needs_general_tool=bool(rng.random() < (0.15 + 0.55 * difficulty)),
                prescribed_mismatch=bool(rng.random() < 0.40),
                long_horizon=steps >= 12,
            ))
            tid += 1
    return tasks


# ---------------------------------------------------------------------------
# Pattern effects
# ---------------------------------------------------------------------------

# Token cap used when `undersized_budget` is on. Set above the median
# unhobbled task need: small tasks fit, long ones truncate. (The post's
# version was a shift-level budget that depleted across 12 tickets;
# a per-task cap is this simulation's simplification.)
BUDGET_CAP_TOKENS = 4500.0


@dataclass
class Effect:
    dp: float = 0.0            # success-probability delta
    token_mult: float = 1.0    # multiplicative token cost
    step_mult: float = 1.0     # multiplicative step count (latency proxy)
    token_cap: float | None = None


def pattern_effect(name: str, task: Task, capability: str) -> Effect:
    strong = capability == "strong"
    if name == "verification_rituals":
        # Post: +23% cost, no gain for Opus 5.5 (it self-checks).
        # Weak agent does not self-check, so the ritual catches errors.
        return Effect(dp=0.0 if strong else 0.05,
                      token_mult=1.23, step_mult=1.20)
    if name == "redundant_review":
        # Post: reviewer per tool call +89% cost, no accuracy gain
        # (a single final completion check catches the same errors).
        return Effect(dp=0.0 if strong else 0.03,
                      token_mult=1.89, step_mult=1.80)
    if name == "reasoning_scaffolds":
        # Weak agent has no native thinking: writing reasoning out helps.
        # Strong agent thinks natively; scripted scaffolds add tokens and
        # a small interference/decline risk.
        return Effect(dp=-0.015 if strong else 0.06,
                      token_mult=1.15, step_mult=1.10)
    if name == "fixed_process":
        # Weak agent: sprints/rules keep long builds coherent.
        # Strong agent: fixed order is a ceiling when it mismatches.
        if strong:
            dp = -0.05 if task.prescribed_mismatch else 0.0
        else:
            dp = 0.05 if task.tier == "hard" else 0.02
        return Effect(dp=dp, token_mult=1.08, step_mult=1.05)
    if name == "narrow_tools":
        # Weak agent: a clear single-purpose tool is easy to find/use.
        # Strong agent: ceiling on tasks needing a general tool.
        if strong:
            dp = -0.06 if task.needs_general_tool else 0.01
        else:
            dp = 0.03
        step_mult = 1.30 if task.needs_general_tool else 1.0
        return Effect(dp=dp, token_mult=0.97, step_mult=step_mult)
    if name == "mandatory_subagents":
        # Post: +55% cost; specialist ran lookups the main agent repeated.
        if strong:
            dp = 0.0
        else:
            dp = 0.02 if task.decomposable else -0.01
        return Effect(dp=dp, token_mult=1.55, step_mult=1.40)
    if name == "undersized_budget":
        # Cap applied in run_task; success penalty grows with overshoot.
        return Effect(dp=0.0, token_mult=1.0, step_mult=1.0,
                      token_cap=BUDGET_CAP_TOKENS)
    if name == "no_time_signal":
        # Misjudged pacing hurts long-horizon tasks. The post notes the
        # strong model is highly responsive to elapsed time when shown,
        # so hiding it costs the strong agent slightly more.
        if task.long_horizon:
            dp = -0.07 if strong else -0.04
        else:
            dp = -0.01
        return Effect(dp=dp, token_mult=1.03, step_mult=1.02)
    if name == "boosters":
        # Post: +11% cost from extra checks; uncalibrated effort signal.
        return Effect(dp=0.0 if strong else 0.015,
                      token_mult=1.11, step_mult=1.08)
    raise ValueError(f"unknown pattern: {name}")


# The unhobbled harness still verifies finished work once against
# completion criteria (the post explicitly keeps this). Modelled as a
# small fixed cost and a small success gain in every configuration.
FINAL_CHECK_TOKEN_MULT = 1.05
FINAL_CHECK_DP = 0.02


def base_success(task: Task, capability: str) -> float:
    skill = CAPABILITIES[capability]["skill"]
    p = skill - 0.48 * task.difficulty
    return float(np.clip(p, 0.02, 0.98))


# ---------------------------------------------------------------------------
# Running a task / a configuration
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    success: bool
    tokens: float
    steps: float


def run_task(task: Task, capability: str, active: set[str],
             rng: np.random.Generator) -> TaskResult:
    p = base_success(task, capability) + FINAL_CHECK_DP
    tokens = task.base_tokens * CAPABILITIES[capability]["think_factor"]
    steps = float(task.steps_needed)
    tokens *= FINAL_CHECK_TOKEN_MULT

    cap = None
    for name in active:
        eff = pattern_effect(name, task, capability)
        p += eff.dp
        tokens *= eff.token_mult
        steps *= eff.step_mult
        if eff.token_cap is not None:
            cap = eff.token_cap

    if cap is not None and tokens > cap:
        # Agent watches the countdown run low, truncates work and writes
        # hand-off notes nothing picks up (post, Figure 8). Success
        # falls with the share of the work the budget cannot cover;
        # spent tokens are capped plus a small hand-off waste.
        uncovered = 1.0 - cap / tokens
        p -= 0.38 * uncovered
        tokens = cap * 1.05

    p = float(np.clip(p, 0.01, 0.99))
    success = bool(rng.random() < p)
    return TaskResult(success=success, tokens=tokens, steps=steps)


def run_config(tasks: list[Task], capability: str, active: set[str],
               seed: int) -> dict:
    rng = np.random.default_rng(seed)
    results = [run_task(t, capability, active, rng) for t in tasks]
    successes = sum(r.success for r in results)
    total_tokens = sum(r.tokens for r in results)
    return {
        "success_rate": successes / len(results),
        "tokens_per_task": total_tokens / len(results),
        "tokens_per_completed": total_tokens / max(successes, 1),
        "steps_per_task": float(np.mean([r.steps for r in results])),
        "successes": successes,
    }


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

def build_configs() -> dict[str, set[str]]:
    all_patterns = set(PATTERN_NAMES)
    configs: dict[str, set[str]] = {
        "unhobbled": set(),
        "fully_hobbled": set(all_patterns),
        # Prompt-cut analog: keep harness-side patterns, remove the
        # prompt-side ones (mirrors Claude Code's >80% prompt removal).
        "prompt_trimmed": all_patterns - set(PROMPT_PATTERNS),
        "prompt_only": set(PROMPT_PATTERNS),
        # Goldilocks candidate for weaker agents: keep the scaffolds
        # that patch real gaps, drop the expensive reviewers, mandatory
        # delegation, and the resource-signal distortions.
        "scaffolds_only": {
            "verification_rituals", "reasoning_scaffolds",
            "fixed_process", "narrow_tools",
        },
    }
    for name in PATTERN_NAMES:
        configs[f"remove_{name}"] = all_patterns - {name}
        configs[f"only_{name}"] = {name}
    return configs

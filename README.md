# Unhobbling Agent Harnesses — a tiny rebuild

A small, deterministic simulation rebuild of Anthropic's
["Unhobbling agent harnesses — common anti-patterns to avoid"](https://claude.dev/blog/unhobbling-agent-harnesses)
by **Lance Martin** (Claude developer blog, Dec 8, 2026).

## What the original post found

Martin argues that harness structure follows a shifting "goldilocks" curve:
scaffolding that patched limitations in earlier models becomes pure overhead
as models improve. The post names **nine anti-patterns** in three families,
measured on a toy support-desk benchmark:

| Anti-pattern | Post's measured effect |
|---|---|
| Verification rituals ("double-check your work") | cost +23%, no performance gain |
| Redundant review steps (reviewer on every tool call) | cost +89%, no accuracy gain |
| Reasoning scaffolds (scripted `<brainstorm>` tags, think tools) | unnecessary since native interleaved thinking; may cause declines |
| Fixed process guidance | Claude Code removed >80% of its system prompt with no measurable loss |
| Narrow tools | become a ceiling for capable models; general tools (shell, SQL) win |
| Mis-calibrated sub-agents (mandatory delegation) | cost +55% |
| Undersized token budgets | 6k-token shift budget: 41% of last 5 tickets resolved vs 100% at 40k |
| No sense of time | model misjudges pacing without elapsed-time signals |
| Boosters (IMPORTANT / MUST / CRITICAL) | cost +11% from extra checks |

Their audit commands, run against eight anti-patterns they planted one at a
time, reduced cost per ticket by about 23% on average — with their own
caveat: *"We planted these patterns ourselves, so treat this as illustrative."*

## What this rebuild does

No LLM APIs are used. This is a **seeded simulation** of a synthetic agent
attempting 60 synthetic tasks (20 easy / 25 medium / 15 hard), run under
23 harness configurations × 2 agent capability levels × 30 seeds
(82,800 task runs). Each anti-pattern is a toggle that modifies success
probability, token cost, and step count (a latency proxy):

- **Cost multipliers** follow the post where it gives numbers
  (rituals ×1.23, per-step reviewer ×1.89, mandatory sub-agents ×1.55,
  boosters ×1.11). Reasoning scaffolds (×1.15), fixed process (×1.08),
  narrow tools (×0.97, more steps on general-tool tasks), and no time
  signal (×1.03) are modelling choices, documented in `harness_sim/model.py`.
- **Capability interaction** is the core modelling choice, following the
  post's thesis: gap-patching patterns help a *weak* agent (it does not
  self-check, think natively, or stay coherent unaided) and do nothing —
  or act as a ceiling — for a *strong* agent.
- **Undersized budget** is a per-task token cap (4,500 tokens): when a
  task's need exceeds the cap, success falls with the uncovered share and
  spend truncates. (The post's version was a shift-level budget depleting
  across 12 tickets; a per-task cap is this simulation's simplification.)
- The unhobbled harness still verifies finished work **once** against
  completion criteria — the post explicitly keeps that check.

Configurations: `unhobbled` (no patterns), `fully_hobbled` (all nine),
`remove_X` (ablation: all but one), `only_X` (one pattern added to the
unhobbled harness — the post's per-pattern separate-baseline setup),
`prompt_trimmed` (prompt-side patterns removed, harness-side kept — an
analog of Claude Code's >80% prompt cut), `prompt_only`, and
`scaffolds_only` (the four gap-patching/process scaffolds, no reviewers,
no mandatory delegation, no resource distortions).

## Results

### Headline: fully hobbled vs unhobbled

| Agent | Success (hobbled → unhobbled) | Tokens / completed task | Steps / task |
|---|---|---|---|
| Weak | 33.7% → 42.9% (+9.3 pp) | 14,404 → 10,987 (**−23.7%**) | 42.6 → 9.7 |
| Strong | 34.7% → 70.7% (+36.0 pp) | 14,023 → 7,846 (**−44.1%**) | 42.6 → 9.7 |

Unhobbling helps both agents, but the strong agent gains far more: the
stacked patterns cap its accuracy (narrow-tool ceilings, mismatched fixed
workflows, budget truncation) on top of their cost.

### The capability interaction is the story

Adding each pattern **alone** to the unhobbled harness (the setup
comparable to the post's per-pattern baselines):

| Pattern alone | Weak agent | Strong agent |
|---|---|---|
| Verification rituals | +23% tokens/task, **+4.9 pp** success | +23% tokens/task, **+0.0 pp** |
| Redundant review | +89% tokens, +2.4 pp | +89% tokens, +0.0 pp |
| Reasoning scaffolds | +15% tokens, **+5.7 pp** (cost/completed +1%) | +15% tokens, −1.7 pp |
| Fixed process | +8% tokens, +2.4 pp | +8% tokens, −1.8 pp |
| Narrow tools | −3% tokens, +2.4 pp (cost/completed −8.4%) | −3% tokens, −1.4 pp |
| Mandatory sub-agents | +55% tokens, +0.2 pp | +55% tokens, +0.0 pp |
| Undersized budget | −20% tokens, **−5.9 pp** | −29% tokens, **−5.8 pp** |
| No time signal | +3% tokens, −2.4 pp | +3% tokens, −2.8 pp |
| Boosters | +11% tokens, +1.3 pp | +11% tokens, +0.0 pp |

For the strong agent this reproduces the post's pattern almost exactly:
rituals, reviewers, mandatory sub-agents, and boosters are pure cost with
zero accuracy gain. For the weak agent the same scaffolds still earn their
keep — reasoning scaffolds buy +5.7 pp at +1% cost per completed task.

![Capability interaction](results/capability_interaction.png)

### The weak agent's optimum is not zero structure

`scaffolds_only` (rituals + reasoning scaffolds + fixed process + narrow
tools) is the weak agent's best configuration: **57.9% success** at 11,919
tokens/completed — +15.0 pp over unhobbled for +8.5% cost. The same
configuration is strictly worse than unhobbled for the strong agent
(65.7% vs 70.7%, at 60% higher cost). The goldilocks point moves with
capability, exactly as the post's Figure 1 claims.

![Cost vs accuracy](results/cost_vs_accuracy.png)

### Ablation: sequence matters

Removing one pattern at a time from the fully hobbled harness:

- **Redundant review** is the best first removal for both agents
  (strong: −19.1% cost/completed, +7.3 pp; weak: −14.7%, +4.9 pp),
  followed by mandatory sub-agents.
- **Removing the undersized budget alone backfires on cost**: success
  jumps +28.9 pp (strong) but cost per completed task *rises* 210%,
  because the cap was masking the overhead of every other pattern by
  truncating work. Cut the overhead patterns first, then raise the budget.
- For the weak agent, removing rituals, scaffolds, fixed process, or
  narrow tools *loses* accuracy (red bars) — those patterns are still
  load-bearing at that capability level.

![Ablation](results/ablation.png)

### Prompt-cut analog

Removing only the prompt-side patterns (rituals, reasoning scaffolds,
fixed process, boosters) from the fully hobbled harness:

- **Strong agent: −22.9% cost/completed, +9.5 pp success** — the cut is
  free, mirroring Claude Code's >80% prompt removal with no measurable loss.
- **Weak agent: +31.4% cost/completed, −8.2 pp success** — the same cut
  hurts, because the prompt scaffolds were compensating for real gaps.

## Honest limitations

- **This is a simulation, not a measurement.** The agent, tasks, and
  effect sizes are synthetic. Where the post gives numbers (cost
  multipliers), they are used; the capability-interaction deltas
  (e.g. rituals +0.05 success for weak, 0.00 for strong) are modelling
  choices that encode the post's qualitative claims, not measurements.
  The simulation shows what those claims *imply* when composed, not
  independent evidence for them.
- **Patterns were planted** — in the post's benchmark and here. The post's
  own caveat applies with equal force: treat the magnitudes as
  illustrative. The post also measured patterns one at a time against
  separate baselines, so its percentages do not add up; the
  `fully_hobbled` stack here is an extrapolation beyond what the post
  measured, and the `only_X` table is the comparable view.
- The budget is a per-task cap, not the post's depleting shift budget, so
  the late-shift collapse (41% vs 100%) is only approximated.
- Success is a Bernoulli draw from a hand-set probability model; there is
  no real reasoning, tool use, or error structure. Latency is proxied by
  step count, not wall-clock time.
- Two capability levels are a coarse stand-in for a model generation
  curve; real harnesses face a spectrum.

## How to run

```bash
pip install -r requirements.txt
python run_experiment.py     # writes results/summary.json, results.csv, charts
python -m pytest tests/ -q   # 12 tests
```

Everything is seeded and reproducible: task generation uses seed 7, run
seeds are 1000–1029, and the test suite asserts determinism.

## Files

- `harness_sim/model.py` — tasks, the nine pattern toggles, configurations
- `run_experiment.py` — experiment runner, aggregation (mean ± 95% CI over
  30 seeds), charts
- `tests/test_sim.py` — 12 pytest tests
- `results/` — `summary.json`, `results.csv`, and the three charts above

## Credit

Original post: Lance Martin, Anthropic — "Unhobbling agent harnesses:
common anti-patterns to avoid," Claude developer blog (claude.dev),
Dec 8, 2026. This rebuild is an independent educational simulation; it is
not affiliated with Anthropic.

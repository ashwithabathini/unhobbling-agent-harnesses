"""Run the harness anti-pattern experiment and write results + charts.

Usage: python run_experiment.py
Outputs: results/summary.json, results/results.csv, results/*.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from harness_sim import (
    CAPABILITIES,
    PATTERN_NAMES,
    build_configs,
    make_tasks,
    run_config,
)

N_SEEDS = 30
RESULTS_DIR = Path(__file__).parent / "results"
METRICS = ["success_rate", "tokens_per_task", "tokens_per_completed", "steps_per_task"]


def aggregate(per_seed: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = np.array([r[m] for r in per_seed])
        mean = float(vals.mean())
        se = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        out[m] = mean
        out[f"{m}_ci95"] = 1.96 * se
    return out


def run_all() -> dict:
    tasks = make_tasks()
    configs = build_configs()
    results: dict = {}
    for capability in CAPABILITIES:
        results[capability] = {}
        for cfg_name, active in configs.items():
            per_seed = [
                run_config(tasks, capability, active, seed=1000 + s)
                for s in range(N_SEEDS)
            ]
            results[capability][cfg_name] = aggregate(per_seed)
    return results


def headline(results: dict) -> dict:
    out = {}
    for cap in CAPABILITIES:
        h = results[cap]["fully_hobbled"]
        u = results[cap]["unhobbled"]
        out[cap] = {
            "hobbled_success": h["success_rate"],
            "unhobbled_success": u["success_rate"],
            "success_delta_pp": 100 * (u["success_rate"] - h["success_rate"]),
            "hobbled_tokens_per_completed": h["tokens_per_completed"],
            "unhobbled_tokens_per_completed": u["tokens_per_completed"],
            "cost_per_completed_change_pct": 100 * (
                u["tokens_per_completed"] / h["tokens_per_completed"] - 1
            ),
            "tokens_per_task_change_pct": 100 * (
                u["tokens_per_task"] / h["tokens_per_task"] - 1
            ),
            "steps_per_task_change_pct": 100 * (
                u["steps_per_task"] / h["steps_per_task"] - 1
            ),
        }
    return out


def ablation(results: dict) -> dict:
    """Effect of removing each pattern from the fully hobbled harness."""
    out = {}
    for cap in CAPABILITIES:
        h = results[cap]["fully_hobbled"]
        out[cap] = {}
        for name in PATTERN_NAMES:
            r = results[cap][f"remove_{name}"]
            out[cap][name] = {
                "cost_per_completed_saved_pct": 100 * (
                    1 - r["tokens_per_completed"] / h["tokens_per_completed"]
                ),
                "success_delta_pp": 100 * (r["success_rate"] - h["success_rate"]),
            }
    return out


def single_pattern(results: dict) -> dict:
    """Effect of adding each pattern alone to the unhobbled harness
    (mirrors the post's per-pattern separate baselines)."""
    out = {}
    for cap in CAPABILITIES:
        u = results[cap]["unhobbled"]
        out[cap] = {}
        for name in PATTERN_NAMES:
            r = results[cap][f"only_{name}"]
            out[cap][name] = {
                "tokens_per_task_change_pct": 100 * (
                    r["tokens_per_task"] / u["tokens_per_task"] - 1
                ),
                "cost_per_completed_change_pct": 100 * (
                    r["tokens_per_completed"] / u["tokens_per_completed"] - 1
                ),
                "success_delta_pp": 100 * (r["success_rate"] - u["success_rate"]),
            }
    return out


def prompt_cut(results: dict) -> dict:
    out = {}
    for cap in CAPABILITIES:
        h = results[cap]["fully_hobbled"]
        t = results[cap]["prompt_trimmed"]
        out[cap] = {
            "cost_per_completed_change_pct": 100 * (
                t["tokens_per_completed"] / h["tokens_per_completed"] - 1
            ),
            "success_delta_pp": 100 * (t["success_rate"] - h["success_rate"]),
        }
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_cost_vs_accuracy(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cap in zip(axes, CAPABILITIES):
        for cfg, r in results[cap].items():
            if cfg.startswith(("remove_", "only_")):
                continue
            ax.errorbar(
                r["tokens_per_completed"], 100 * r["success_rate"],
                xerr=r["tokens_per_completed_ci95"],
                yerr=100 * r["success_rate_ci95"],
                fmt="o", capsize=3,
            )
            ax.annotate(cfg, (r["tokens_per_completed"], 100 * r["success_rate"]),
                        fontsize=8, xytext=(4, 4), textcoords="offset points")
        # ablation points, small
        for name in PATTERN_NAMES:
            r = results[cap][f"remove_{name}"]
            ax.plot(r["tokens_per_completed"], 100 * r["success_rate"],
                    marker="s", ms=4, alpha=0.55)
        ax.set_title(f"{cap} agent")
        ax.set_xlabel("tokens per completed task")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("task success rate (%)")
    fig.suptitle("Cost vs accuracy by harness configuration\n"
                 "(squares: fully hobbled minus one pattern)", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cost_vs_accuracy.png", dpi=150)
    plt.close(fig)


def chart_ablation(abl: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cap in zip(axes, CAPABILITIES):
        names = PATTERN_NAMES
        saved = [abl[cap][n]["cost_per_completed_saved_pct"] for n in names]
        dsucc = [abl[cap][n]["success_delta_pp"] for n in names]
        colors = ["#2e7d32" if d >= 0 else "#c62828" for d in dsucc]
        bars = ax.barh(names, saved, color=colors)
        for bar, d in zip(bars, dsucc):
            ax.annotate(f"{d:+.1f}pp", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        fontsize=8, va="center", xytext=(3, 0), textcoords="offset points")
        ax.set_title(f"{cap} agent: removing one pattern\nfrom fully hobbled")
        ax.set_xlabel("% cost per completed task saved")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Ablation: cost saved per pattern removed "
                 "(label: success change in percentage points)", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ablation.png", dpi=150)
    plt.close(fig)


def chart_interaction(single: dict) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(PATTERN_NAMES))
    weak = [single["weak"][n]["success_delta_pp"] for n in PATTERN_NAMES]
    strong = [single["strong"][n]["success_delta_pp"] for n in PATTERN_NAMES]
    ax.bar(x - 0.2, weak, width=0.4, label="weak agent")
    ax.bar(x + 0.2, strong, width=0.4, label="strong agent")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(PATTERN_NAMES, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("success change vs unhobbled (pp)")
    ax.set_title("Capability interaction: what each pattern does to accuracy\n"
                 "when added alone to the unhobbled harness")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "capability_interaction.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    results = run_all()
    head = headline(results)
    abl = ablation(results)
    single = single_pattern(results)
    pcut = prompt_cut(results)

    summary = {
        "n_tasks": 60,
        "n_seeds": N_SEEDS,
        "headline_hobbled_vs_unhobbled": head,
        "ablation_remove_one_from_hobbled": abl,
        "single_pattern_added_to_unhobbled": single,
        "prompt_cut_analog": pcut,
        "all_configs": results,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    with open(RESULTS_DIR / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["capability", "config"] + METRICS)
        for cap in CAPABILITIES:
            for cfg, r in results[cap].items():
                w.writerow([cap, cfg] + [round(r[m], 4) for m in METRICS])

    chart_cost_vs_accuracy(results)
    chart_ablation(abl)
    chart_interaction(single)

    for cap in CAPABILITIES:
        h = head[cap]
        print(f"{cap}: success {h['hobbled_success']:.1%} -> {h['unhobbled_success']:.1%} "
              f"({h['success_delta_pp']:+.1f}pp); cost/completed "
              f"{h['hobbled_tokens_per_completed']:.0f} -> "
              f"{h['unhobbled_tokens_per_completed']:.0f} tokens "
              f"({h['cost_per_completed_change_pct']:+.1f}%)")
    print("Wrote results to", RESULTS_DIR)


if __name__ == "__main__":
    main()

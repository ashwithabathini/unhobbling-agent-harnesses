"""Tiny rebuild of Anthropic's "Unhobbling agent harnesses" anti-patterns."""

from .model import (
    CAPABILITIES,
    PATTERN_NAMES,
    PATTERNS,
    PROMPT_PATTERNS,
    build_configs,
    make_tasks,
    pattern_effect,
    run_config,
    run_task,
)

__all__ = [
    "CAPABILITIES",
    "PATTERN_NAMES",
    "PATTERNS",
    "PROMPT_PATTERNS",
    "build_configs",
    "make_tasks",
    "pattern_effect",
    "run_config",
    "run_task",
]

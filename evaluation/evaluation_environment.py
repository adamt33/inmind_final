"""Environment loading helpers for isolated evaluation-only providers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
QWEN_EVALUATION_ENV = ROOT / "evaluation" / ".env.qwen"


def load_qwen_evaluation_environment(
    environ: Mapping[str, str] | None = None,
    *,
    env_path: Path = QWEN_EVALUATION_ENV,
) -> dict[str, str | None]:
    """Load Qwen judge settings from its ignored evaluation boundary.

    Process environment values take precedence so CI can inject secrets without
    creating a file. Production ``Settings`` never reads this evaluation file.
    """

    process_values = dict(os.environ if environ is None else environ)
    file_values = dotenv_values(env_path) if env_path.exists() else {}
    return {**file_values, **process_values}

"""Logging runtime state."""

from __future__ import annotations

from logging import Logger
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run as WandbRun

stdout: Logger
wandb: Optional[WandbRun] = None

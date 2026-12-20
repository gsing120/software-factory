"""Open-source autonomous software factory (Neon / Helium / Carbon)."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import BudgetConfig, FactoryConfig, GateConfig, ModelProfile
from .models import (
    AttemptRecord,
    FactoryState,
    FailureLesson,
    GateResult,
    Receipt,
    ReviewFinding,
    ReviewVerdict,
    TokenUsage,
    WorkOrder,
)

__all__ = [
    "__version__",
    "AttemptRecord",
    "BudgetConfig",
    "FactoryConfig",
    "FactoryState",
    "FailureLesson",
    "GateConfig",
    "GateResult",
    "ModelProfile",
    "Receipt",
    "ReviewFinding",
    "ReviewVerdict",
    "TokenUsage",
    "WorkOrder",
]

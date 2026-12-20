"""HAL 9000 Inside Cognition Package."""

from hal9000_inside.cognition.attention import AttentionTracker
from hal9000_inside.cognition.context_summaries import (
    ContextSummaryManager,
    DEFAULT_LOCAL_CONTEXT,
    DEFAULT_REMOTE_CONTEXT,
    MAX_CONTEXT_TOKENS,
    compress_to_token_budget,
)
from hal9000_inside.cognition.curiosity import CuriosityEngine
from hal9000_inside.cognition.digest import (
    FactToRemember,
    TurnDigestAnalyzer,
    TurnDigestResult,
    UserCorrection,
)
from hal9000_inside.cognition.interoception import InteroceptionMonitor
from hal9000_inside.cognition.persona import PersonaStateStore
from hal9000_inside.cognition.prediction import PredictionEngine
from hal9000_inside.cognition.scheduler import BackgroundJob, CognitiveScheduler
from hal9000_inside.cognition.second_thought import (
    MIN_REMOTE_CADENCE_S,
    PendingTurnAssessment,
    RemoteCallGate,
    SecondThoughtController,
    SecondThoughtDecision,
    SecondThoughtPayload,
)
from hal9000_inside.cognition.sleep import SleepBudget, SleepManager, SleepSummary
from hal9000_inside.cognition.reasoning import (
    MEMORY_LABELS,
    REASONING_LABELS,
    MemoryContext,
    ReasoningContext,
    analyze_reasoning_and_memory,
)
from hal9000_inside.cognition.compute import ComputeResult, safe_eval_ast, try_local_compute
from hal9000_inside.cognition.classifier import (
    ALL_LABELS,
    ENABLE_LEARNED_GUIDANCE_DEFAULT,
    FEATURE_DIM,
    ClassifierRegistry,
    StrategyClassifier,
    extract_feature_vector,
    train_linear_classifier,
)

__all__ = [
    "AttentionTracker",
    "BackgroundJob",
    "CognitiveScheduler",
    "ContextSummaryManager",
    "CuriosityEngine",
    "DEFAULT_LOCAL_CONTEXT",
    "DEFAULT_REMOTE_CONTEXT",
    "FactToRemember",
    "InteroceptionMonitor",
    "MAX_CONTEXT_TOKENS",
    "MIN_REMOTE_CADENCE_S",
    "PendingTurnAssessment",
    "PersonaStateStore",
    "PredictionEngine",
    "RemoteCallGate",
    "SecondThoughtController",
    "SecondThoughtDecision",
    "SecondThoughtPayload",
    "SleepBudget",
    "SleepManager",
    "SleepSummary",
    "TurnDigestAnalyzer",
    "TurnDigestResult",
    "UserCorrection",
    "compress_to_token_budget",
    "MEMORY_LABELS",
    "REASONING_LABELS",
    "MemoryContext",
    "ReasoningContext",
    "analyze_reasoning_and_memory",
    "ComputeResult",
    "safe_eval_ast",
    "try_local_compute",
    "ALL_LABELS",
    "ENABLE_LEARNED_GUIDANCE_DEFAULT",
    "FEATURE_DIM",
    "ClassifierRegistry",
    "StrategyClassifier",
    "extract_feature_vector",
    "train_linear_classifier",
]

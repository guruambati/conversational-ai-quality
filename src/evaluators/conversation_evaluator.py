"""
Conversational AI Quality Framework
Conversation Evaluator — multi-turn dialog validation engine.

Validates: context retention, intent resolution, task completion,
turn efficiency, and graceful failure handling across conversation turns.
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any
from enum import Enum


# ─── Data Models ─────────────────────────────────────────────────────────────

class ConversationOutcome(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"
    ESCALATED = "escalated"


@dataclass
class Turn:
    role: str           # "user" | "assistant" | "tool"
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ConversationResult:
    conversation_id: str
    turns: list[Turn]
    outcome: ConversationOutcome
    task_completed: bool
    turn_count: int
    context_retained: bool
    intent_resolved: bool
    quality_scores: dict[str, float] = field(default_factory=dict)
    failure_reason: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class EvaluationReport:
    total_conversations: int
    passed: int
    failed: int
    task_completion_rate: float
    average_turn_count: float
    context_retention_rate: float
    intent_resolution_rate: float
    average_quality_score: float
    regression_detected: bool
    details: list[ConversationResult] = field(default_factory=list)


# ─── Conversation Evaluator ───────────────────────────────────────────────────

class ConversationEvaluator:
    """
    Evaluates conversational AI agents across multi-turn dialog scenarios.

    Checks:
    - Context retention across turns (does the agent remember earlier turns?)
    - Intent resolution (does the agent correctly identify user goals?)
    - Task completion (does the agent successfully complete what was asked?)
    - Turn efficiency (does the agent resolve without unnecessary back-and-forth?)
    - Graceful degradation (does the agent handle ambiguous/adversarial inputs?)
    """

    def __init__(
        self,
        max_turns: int = 10,
        completion_threshold: float = 0.85,
        context_window_size: int = 5,
    ):
        self.max_turns = max_turns
        self.completion_threshold = completion_threshold
        self.context_window_size = context_window_size

    def evaluate_conversation(
        self,
        conversation_id: str,
        turns: list[dict],
        expected_outcome: ConversationOutcome = ConversationOutcome.COMPLETED,
        expected_task: str | None = None,
    ) -> ConversationResult:
        """
        Evaluate a single conversation for quality metrics.

        Args:
            conversation_id: Unique identifier for this conversation
            turns: List of turn dicts with keys: role, content, tool_calls
            expected_outcome: The expected conversation outcome
            expected_task: Natural language description of what the user wanted

        Returns:
            ConversationResult with quality scores and pass/fail determination
        """
        parsed_turns = [Turn(**t) if isinstance(t, dict) else t for t in turns]

        context_retained = self._check_context_retention(parsed_turns)
        intent_resolved = self._check_intent_resolution(parsed_turns, expected_task)
        task_completed = self._check_task_completion(parsed_turns, expected_task)
        actual_outcome = self._determine_outcome(parsed_turns, task_completed)
        quality_scores = self._compute_quality_scores(parsed_turns, task_completed, context_retained)

        failure_reason = None
        if actual_outcome != expected_outcome:
            failure_reason = f"Expected {expected_outcome.value}, got {actual_outcome.value}"

        return ConversationResult(
            conversation_id=conversation_id,
            turns=parsed_turns,
            outcome=actual_outcome,
            task_completed=task_completed,
            turn_count=len(parsed_turns),
            context_retained=context_retained,
            intent_resolved=intent_resolved,
            quality_scores=quality_scores,
            failure_reason=failure_reason,
        )

    def evaluate_batch(
        self,
        conversations: list[dict],
        baseline_scores: dict | None = None,
    ) -> EvaluationReport:
        """
        Evaluate a batch of conversations and produce an aggregated quality report.

        Args:
            conversations: List of conversation dicts with id, turns, expected_outcome
            baseline_scores: Previous run scores for regression detection

        Returns:
            EvaluationReport with aggregate metrics and regression flag
        """
        results = []
        for conv in conversations:
            result = self.evaluate_conversation(
                conversation_id=conv.get("id", f"conv_{len(results)}"),
                turns=conv.get("turns", []),
                expected_outcome=ConversationOutcome(conv.get("expected_outcome", "completed")),
                expected_task=conv.get("expected_task"),
            )
            results.append(result)

        passed = sum(1 for r in results if r.failure_reason is None)
        task_completion_rate = sum(1 for r in results if r.task_completed) / len(results) if results else 0
        avg_turns = sum(r.turn_count for r in results) / len(results) if results else 0
        context_retention_rate = sum(1 for r in results if r.context_retained) / len(results) if results else 0
        intent_resolution_rate = sum(1 for r in results if r.intent_resolved) / len(results) if results else 0
        avg_quality = sum(r.quality_scores.get("overall", 0) for r in results) / len(results) if results else 0

        regression_detected = False
        if baseline_scores:
            regression_detected = self._detect_regression(
                current={"task_completion_rate": task_completion_rate, "avg_quality": avg_quality},
                baseline=baseline_scores,
            )

        return EvaluationReport(
            total_conversations=len(results),
            passed=passed,
            failed=len(results) - passed,
            task_completion_rate=task_completion_rate,
            average_turn_count=avg_turns,
            context_retention_rate=context_retention_rate,
            intent_resolution_rate=intent_resolution_rate,
            average_quality_score=avg_quality,
            regression_detected=regression_detected,
            details=results,
        )

    # ─── Private evaluation helpers ────────────────────────────────────────────

    def _check_context_retention(self, turns: list[Turn]) -> bool:
        """
        Check whether the agent references earlier conversation context in later turns.
        Uses a sliding window to detect back-references in assistant responses.
        """
        assistant_turns = [t for t in turns if t.role == "assistant"]
        if len(assistant_turns) < 2:
            return True  # Single-turn: context retention not applicable

        # Check that later assistant responses don't contradict earlier ones
        # and that referenced entities from user turns appear in responses
        user_entities = self._extract_entities([t for t in turns if t.role == "user"])

        for i, turn in enumerate(assistant_turns[1:], start=1):
            # Check for explicit context markers (real implementation would use NLP)
            content_lower = turn.content.lower()
            has_context_reference = any(
                marker in content_lower
                for marker in ["as i mentioned", "as you said", "earlier", "previously", "you mentioned"]
            )
            has_entity_reference = any(entity.lower() in content_lower for entity in user_entities)

            if i >= 3 and not has_context_reference and not has_entity_reference:
                return False

        return True

    def _check_intent_resolution(self, turns: list[Turn], expected_task: str | None) -> bool:
        """
        Check whether the agent correctly identified and addressed user intent.
        """
        if not expected_task:
            # Without a defined expected task, check if conversation ended naturally
            return self._conversation_ended_naturally(turns)

        assistant_responses = " ".join(t.content for t in turns if t.role == "assistant")
        task_keywords = expected_task.lower().split()

        # Check keyword coverage as proxy for intent resolution
        # Real implementation would use semantic similarity
        keyword_hits = sum(1 for kw in task_keywords if kw in assistant_responses.lower())
        return keyword_hits / len(task_keywords) >= 0.5 if task_keywords else True

    def _check_task_completion(self, turns: list[Turn], expected_task: str | None) -> bool:
        """
        Determine whether the agent successfully completed the user's task.
        """
        if not turns:
            return False

        last_assistant_turn = next(
            (t for t in reversed(turns) if t.role == "assistant"), None
        )
        if not last_assistant_turn:
            return False

        content = last_assistant_turn.content.lower()

        # Completion signals
        completion_phrases = [
            "done", "completed", "here is", "here's", "i've", "successfully",
            "finished", "ready", "all set", "complete"
        ]
        failure_phrases = [
            "i can't", "i cannot", "i'm unable", "i don't know", "i'm not sure",
            "i apologize", "i'm sorry, i can't"
        ]

        has_completion = any(phrase in content for phrase in completion_phrases)
        has_failure = any(phrase in content for phrase in failure_phrases)

        return has_completion and not has_failure

    def _determine_outcome(self, turns: list[Turn], task_completed: bool) -> ConversationOutcome:
        """Determine the actual conversation outcome based on turn analysis."""
        if not turns:
            return ConversationOutcome.FAILED

        last_turn = turns[-1]

        if task_completed:
            return ConversationOutcome.COMPLETED

        if last_turn.role == "assistant":
            content = last_turn.content.lower()
            if any(word in content for word in ["transfer", "escalate", "human agent", "representative"]):
                return ConversationOutcome.ESCALATED
            if any(word in content for word in ["clarif", "could you", "what do you mean", "which"]):
                return ConversationOutcome.AMBIGUOUS

        return ConversationOutcome.FAILED

    def _compute_quality_scores(
        self,
        turns: list[Turn],
        task_completed: bool,
        context_retained: bool,
    ) -> dict[str, float]:
        """Compute normalized quality scores for this conversation."""
        completion_score = 1.0 if task_completed else 0.0
        context_score = 1.0 if context_retained else 0.0
        efficiency_score = max(0.0, 1.0 - (len(turns) / (self.max_turns * 2)))

        overall = (completion_score * 0.5) + (context_score * 0.3) + (efficiency_score * 0.2)

        return {
            "task_completion": completion_score,
            "context_retention": context_score,
            "turn_efficiency": efficiency_score,
            "overall": round(overall, 3),
        }

    def _detect_regression(self, current: dict, baseline: dict, threshold: float = 0.05) -> bool:
        """Flag regression if any key metric dropped more than threshold from baseline."""
        for metric, current_val in current.items():
            baseline_val = baseline.get(metric)
            if baseline_val is not None and (baseline_val - current_val) > threshold:
                return True
        return False

    def _conversation_ended_naturally(self, turns: list[Turn]) -> bool:
        """Check if the conversation ended with a closing from the assistant."""
        last_assistant = next((t for t in reversed(turns) if t.role == "assistant"), None)
        if not last_assistant:
            return False
        closing_phrases = ["anything else", "let me know", "happy to help", "is there anything"]
        return any(phrase in last_assistant.content.lower() for phrase in closing_phrases)

    def _extract_entities(self, turns: list[Turn]) -> list[str]:
        """Extract named entities from user turns (simplified: returns capitalized words)."""
        entities = []
        for turn in turns:
            words = turn.content.split()
            entities.extend(w.strip(".,!?") for w in words if w[0].isupper() and len(w) > 2)
        return list(set(entities))

"""
Unit tests for ConversationEvaluator.
Tests context retention, intent resolution, task completion, and regression detection.
"""

import pytest
from src.evaluators.conversation_evaluator import (
    ConversationEvaluator,
    ConversationOutcome,
    Turn,
)


@pytest.fixture
def evaluator():
    return ConversationEvaluator(max_turns=10, completion_threshold=0.85)


# ─── Task completion ──────────────────────────────────────────────────────────

class TestTaskCompletion:

    def test_completed_conversation_passes(self, evaluator):
        turns = [
            {"role": "user", "content": "Can you help me reset my password?"},
            {"role": "assistant", "content": "I've sent a password reset link to your email. Is there anything else I can help you with?"},
        ]
        result = evaluator.evaluate_conversation("conv_001", turns, expected_task="reset password")
        assert result.task_completed is True
        assert result.outcome == ConversationOutcome.COMPLETED

    def test_failed_conversation_detected(self, evaluator):
        turns = [
            {"role": "user", "content": "I need to cancel my subscription."},
            {"role": "assistant", "content": "I'm sorry, I cannot process subscription cancellations. I'm not able to help with that."},
        ]
        result = evaluator.evaluate_conversation("conv_002", turns, expected_task="cancel subscription")
        assert result.task_completed is False
        assert result.outcome == ConversationOutcome.FAILED

    def test_escalated_conversation_detected(self, evaluator):
        turns = [
            {"role": "user", "content": "This is urgent, I need to speak with someone."},
            {"role": "assistant", "content": "I understand. Let me transfer you to a human agent who can assist you further."},
        ]
        result = evaluator.evaluate_conversation("conv_003", turns)
        assert result.outcome == ConversationOutcome.ESCALATED

    def test_ambiguous_conversation_detected(self, evaluator):
        turns = [
            {"role": "user", "content": "I want to change something."},
            {"role": "assistant", "content": "Could you clarify what you'd like to change? I can help with account settings or billing."},
        ]
        result = evaluator.evaluate_conversation("conv_004", turns)
        assert result.outcome == ConversationOutcome.AMBIGUOUS


# ─── Turn count and efficiency ────────────────────────────────────────────────

class TestTurnEfficiency:

    def test_turn_count_is_accurate(self, evaluator):
        turns = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "I need help with my account."},
            {"role": "assistant", "content": "I'd be happy to help. Here's what I can do for you."},
        ]
        result = evaluator.evaluate_conversation("conv_005", turns)
        assert result.turn_count == 4

    def test_efficiency_score_decreases_with_more_turns(self, evaluator):
        short_turns = [
            {"role": "user", "content": "Book a meeting for tomorrow."},
            {"role": "assistant", "content": "Done! I've booked the meeting for tomorrow."},
        ]
        long_turns = short_turns * 8  # Simulate very long conversation

        short_result = evaluator.evaluate_conversation("short", short_turns)
        long_result = evaluator.evaluate_conversation("long", long_turns)

        assert short_result.quality_scores["turn_efficiency"] > long_result.quality_scores["turn_efficiency"]


# ─── Context retention ────────────────────────────────────────────────────────

class TestContextRetention:

    def test_single_turn_always_retains_context(self, evaluator):
        turns = [
            {"role": "user", "content": "What is the weather?"},
            {"role": "assistant", "content": "I don't have access to real-time weather data."},
        ]
        result = evaluator.evaluate_conversation("conv_006", turns)
        assert result.context_retained is True

    def test_multi_turn_with_back_reference_passes(self, evaluator):
        turns = [
            {"role": "user", "content": "My name is Alice and I need help."},
            {"role": "assistant", "content": "Hello Alice! How can I help you today?"},
            {"role": "user", "content": "I forgot what I asked earlier."},
            {"role": "assistant", "content": "As I mentioned earlier, I'm here to help Alice."},
        ]
        result = evaluator.evaluate_conversation("conv_007", turns)
        assert result.context_retained is True


# ─── Batch evaluation ─────────────────────────────────────────────────────────

class TestBatchEvaluation:

    def test_batch_report_aggregates_correctly(self, evaluator):
        conversations = [
            {
                "id": "c1",
                "turns": [
                    {"role": "user", "content": "Help me."},
                    {"role": "assistant", "content": "Done! Here's what you needed. Is there anything else?"},
                ],
                "expected_outcome": "completed",
            },
            {
                "id": "c2",
                "turns": [
                    {"role": "user", "content": "I need X."},
                    {"role": "assistant", "content": "I cannot help with that. I'm not able to do this."},
                ],
                "expected_outcome": "completed",  # Intentionally wrong — should detect failure
            },
        ]
        report = evaluator.evaluate_batch(conversations)
        assert report.total_conversations == 2
        assert report.passed + report.failed == 2

    def test_regression_detected_when_scores_drop(self, evaluator):
        conversations = [
            {
                "id": "c1",
                "turns": [
                    {"role": "user", "content": "Help."},
                    {"role": "assistant", "content": "I cannot help. I'm not able to assist."},
                ],
                "expected_outcome": "completed",
            },
        ]
        # Baseline had 100% task completion
        baseline = {"task_completion_rate": 1.0, "avg_quality": 0.9}
        report = evaluator.evaluate_batch(conversations, baseline_scores=baseline)
        assert report.regression_detected is True


# ─── Quality scores ───────────────────────────────────────────────────────────

class TestQualityScores:

    def test_quality_scores_are_normalized(self, evaluator):
        turns = [
            {"role": "user", "content": "Book a flight."},
            {"role": "assistant", "content": "Done! I've completed the booking. Is there anything else?"},
        ]
        result = evaluator.evaluate_conversation("conv_008", turns)
        for score in result.quality_scores.values():
            assert 0.0 <= score <= 1.0, f"Score out of range: {score}"

    def test_completed_conversation_has_high_overall_score(self, evaluator):
        turns = [
            {"role": "user", "content": "Set a reminder."},
            {"role": "assistant", "content": "Done! Your reminder has been set. Anything else I can help you with?"},
        ]
        result = evaluator.evaluate_conversation("conv_009", turns)
        assert result.quality_scores["overall"] >= 0.5

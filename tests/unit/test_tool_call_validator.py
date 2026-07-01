"""Unit tests for ToolCallValidator."""

import pytest
from src.evaluators.tool_call_validator import ToolCallValidator


ACCOUNT_SCHEMA = {
    "type": "object",
    "required": ["account_id"],
    "properties": {
        "account_id": {"type": "string"},
        "include_balance": {"type": "boolean"},
    },
    "additionalProperties": False,
}

PAYMENT_SCHEMA = {
    "type": "object",
    "required": ["amount", "currency", "recipient_id"],
    "properties": {
        "amount": {"type": "number"},
        "currency": {"type": "string"},
        "recipient_id": {"type": "string"},
        "idempotency_key": {"type": "string"},
    },
}


@pytest.fixture
def validator():
    return ToolCallValidator(tool_registry={
        "get_account": ACCOUNT_SCHEMA,
        "send_payment": PAYMENT_SCHEMA,
    })


class TestToolSelection:

    def test_correct_tool_passes(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": "acc_123"},
            expected_tool="get_account",
        )
        assert result.correct_tool_selected is True
        assert result.passed is True

    def test_wrong_tool_fails(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": "acc_123"},
            expected_tool="send_payment",
        )
        assert result.correct_tool_selected is False
        assert not result.passed
        assert any("Wrong tool" in e for e in result.validation_errors)


class TestSchemaValidation:

    def test_valid_arguments_pass(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": "acc_456"},
        )
        assert result.args_schema_valid is True

    def test_missing_required_field_fails(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"include_balance": True},  # Missing account_id
        )
        assert result.args_schema_valid is False
        assert any("account_id" in e for e in result.validation_errors)

    def test_wrong_type_fails(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": 12345},  # Should be string
        )
        assert result.args_schema_valid is False

    def test_extra_field_fails_when_strict(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": "acc_789", "unexpected_field": "value"},
        )
        assert result.args_schema_valid is False

    def test_payment_with_all_fields_passes(self, validator):
        result = validator.validate_call(
            tool_name="send_payment",
            arguments={
                "amount": 99.99,
                "currency": "USD",
                "recipient_id": "usr_001",
                "idempotency_key": "idem_xyz",
            },
        )
        assert result.args_schema_valid is True


class TestIdempotency:

    def test_read_tool_is_idempotent(self, validator):
        result = validator.validate_call(
            tool_name="get_account",
            arguments={"account_id": "acc_123"},
        )
        assert result.idempotent is True

    def test_write_tool_without_idempotency_key_is_flagged(self, validator):
        result = validator.validate_call(
            tool_name="send_payment",
            arguments={"amount": 50.0, "currency": "USD", "recipient_id": "usr_002"},
        )
        # send_payment without idempotency_key should be flagged as non-idempotent
        assert result.idempotent is False

    def test_write_tool_with_idempotency_key_passes(self, validator):
        result = validator.validate_call(
            tool_name="send_payment",
            arguments={
                "amount": 50.0,
                "currency": "USD",
                "recipient_id": "usr_002",
                "idempotency_key": "idem_abc123",
            },
        )
        assert result.idempotent is True


class TestSequenceValidation:

    def test_correct_sequence_passes(self, validator):
        sequence = [
            {"tool_name": "get_account", "arguments": {"account_id": "acc_001"}},
            {"tool_name": "send_payment", "arguments": {"amount": 10.0, "currency": "USD", "recipient_id": "usr_x", "idempotency_key": "k1"}},
        ]
        result = validator.validate_call_sequence(
            sequence,
            expected_sequence=["get_account", "send_payment"],
        )
        assert result.correct_selection_rate == 1.0

    def test_wrong_sequence_order_detected(self, validator):
        sequence = [
            {"tool_name": "send_payment", "arguments": {"amount": 5.0, "currency": "USD", "recipient_id": "usr_y", "idempotency_key": "k2"}},
            {"tool_name": "get_account", "arguments": {"account_id": "acc_002"}},
        ]
        result = validator.validate_call_sequence(
            sequence,
            expected_sequence=["get_account", "send_payment"],  # Wrong order
        )
        assert result.correct_selection_rate < 1.0

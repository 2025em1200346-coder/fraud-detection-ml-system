"""Unit tests for Pydantic payload validation and edge-case rejection."""

import math
import pytest
from pydantic import ValidationError

from serving.schemas import TransactionPayload


def _valid_payload_dict() -> dict:
    payload = {"transaction_id": "tx_001", "Time": 3600.0, "Amount": 125.50}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.1 * i
    return payload


def test_valid_payload_passes() -> None:
    model = TransactionPayload(**_valid_payload_dict())
    assert model.transaction_id == "tx_001"
    assert model.Amount == 125.50


def test_negative_amount_rejected() -> None:
    data = _valid_payload_dict()
    data["Amount"] = -5.0
    with pytest.raises(ValidationError):
        TransactionPayload(**data)


def test_nan_and_inf_rejected() -> None:
    for bad_val in [math.nan, math.inf, -math.inf]:
        data = _valid_payload_dict()
        data["V4"] = bad_val
        with pytest.raises(ValidationError):
            TransactionPayload(**data)


def test_extra_unexpected_field_rejected() -> None:
    data = _valid_payload_dict()
    data["Class"] = 1
    with pytest.raises(ValidationError):
        TransactionPayload(**data)


def test_blank_transaction_id_rejected() -> None:
    data = _valid_payload_dict()
    data["transaction_id"] = "   "
    with pytest.raises(ValidationError):
        TransactionPayload(**data)

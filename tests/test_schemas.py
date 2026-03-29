"""Testes unitários dos schemas Pydantic."""

import pytest
from pydantic import ValidationError

from app.schemas import PredictRequest


def test_predict_request_valid():
    data = {
        "age": 35,
        "job": "technician",
        "marital": "single",
        "education": "secondary",
        "default": "no",
        "balance": 500,
        "housing": "no",
        "loan": "no",
        "contact": "telephone",
        "day": 12,
        "month": "apr",
        "duration": 120,
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "poutcome": "failure",
    }
    req = PredictRequest(**data)
    dumped = req.model_dump()
    assert dumped["job"] == "technician"
    assert dumped["age"] == 35


def test_predict_request_invalid_numeric_range():
    with pytest.raises(ValidationError) as exc:
        PredictRequest(
            age=10,
            job="student",
            marital="single",
            education="primary",
            default="no",
            balance=0,
            housing="yes",
            loan="no",
            contact="cellular",
            day=5,
            month="jan",
            duration=100,
            campaign=1,
            pdays=-1,
            previous=0,
            poutcome="other",
        )
    assert "age" in str(exc.value).lower() or "age" in str(exc.value)


def test_predict_request_extra_field_forbidden():
    base = {
        "age": 40,
        "job": "admin.",
        "marital": "divorced",
        "education": "tertiary",
        "default": "no",
        "balance": 1000,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 20,
        "month": "jun",
        "duration": 200,
        "campaign": 3,
        "pdays": 90,
        "previous": 1,
        "poutcome": "success",
    }
    with pytest.raises(ValidationError) as exc:
        PredictRequest(**{**base, "extra_field": "não permitido"})
    assert "extra" in str(exc.value).lower() or "forbid" in str(exc.value).lower()


def test_predict_request_invalid_category():
    with pytest.raises(ValidationError):
        PredictRequest(
            age=30,
            job="invalid_job",
            marital="single",
            education="secondary",
            default="no",
            balance=0,
            housing="yes",
            loan="no",
            contact="cellular",
            day=10,
            month="mar",
            duration=50,
            campaign=1,
            pdays=-1,
            previous=0,
            poutcome="unknown",
        )

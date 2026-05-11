"""Tests for ReportParser + mock LLM sentiment extraction."""

from __future__ import annotations

from factors.text_llm import ReportParser


def test_positive_rating_yields_positive_score():
    parser = ReportParser()
    out = parser.parse(
        summary="公司盈利预期向好，订单饱满，我们维持买入评级。",
        rating="买入",
        target_price=110.0,
    )
    assert out.score > 0
    # Mock provider may return neutral label; numerical score is the contract.


def test_negative_rating_yields_negative_score():
    parser = ReportParser()
    out = parser.parse(
        summary="公司业绩低于预期，下调评级。",
        rating="减持",
    )
    assert out.score < 0

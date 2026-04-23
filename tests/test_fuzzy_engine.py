from __future__ import annotations

from src.models.fuzzy_engine import FuzzyRiskEngine


def test_normal_vitals_low_risk():
    eng = FuzzyRiskEngine()
    d = eng.evaluate(hr=72, spo2=98, temp=36.8, nn_score=0.1)
    assert d.level == "normal"
    assert d.score < 0.5


def test_fever_plus_high_nn_is_critical():
    eng = FuzzyRiskEngine()
    d = eng.evaluate(hr=125, spo2=96, temp=39.2, nn_score=0.9)
    assert d.level == "critical"
    assert d.score > 0.6


def test_hypoxia_triggers_alert():
    eng = FuzzyRiskEngine()
    d = eng.evaluate(hr=110, spo2=85, temp=37.0, nn_score=0.8)
    assert d.level in ("watch", "critical")


def test_borderline_nn_produces_watch():
    eng = FuzzyRiskEngine()
    d = eng.evaluate(hr=80, spo2=97, temp=37.0, nn_score=0.55)
    assert d.level in ("watch", "normal")

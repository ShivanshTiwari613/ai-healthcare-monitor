from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


@dataclass
class FuzzyDecision:
    score: float
    level: str
    fired_rules: list[str]


class FuzzyRiskEngine:
    """Mamdani inference combining NN risk score with rule-based clinical knowledge."""

    def __init__(self):
        self._build()

    def _build(self) -> None:
        hr = ctrl.Antecedent(np.arange(30, 201, 1), "hr")
        hr["low"] = fuzz.trapmf(hr.universe, [30, 30, 50, 60])
        hr["normal"] = fuzz.trapmf(hr.universe, [55, 65, 95, 105])
        hr["high"] = fuzz.trapmf(hr.universe, [100, 115, 200, 200])

        spo2 = ctrl.Antecedent(np.arange(70, 101, 1), "spo2")
        spo2["low"] = fuzz.trapmf(spo2.universe, [70, 70, 88, 93])
        spo2["normal"] = fuzz.trapmf(spo2.universe, [92, 95, 100, 100])

        temp = ctrl.Antecedent(np.arange(340, 431, 1) / 10.0, "temp")
        temp["low"] = fuzz.trapmf(temp.universe, [34.0, 34.0, 35.5, 36.2])
        temp["normal"] = fuzz.trapmf(temp.universe, [36.0, 36.4, 37.3, 37.7])
        temp["fever"] = fuzz.trapmf(temp.universe, [37.5, 38.2, 39.0, 39.5])
        temp["high_fever"] = fuzz.trapmf(temp.universe, [39.0, 39.8, 43.0, 43.0])

        nn = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "nn_score")
        nn["low"] = fuzz.trapmf(nn.universe, [0.0, 0.0, 0.2, 0.4])
        nn["medium"] = fuzz.trimf(nn.universe, [0.3, 0.55, 0.75])
        nn["high"] = fuzz.trapmf(nn.universe, [0.65, 0.8, 1.0, 1.0])

        risk = ctrl.Consequent(np.arange(0, 1.01, 0.01), "risk")
        risk["normal"] = fuzz.trapmf(risk.universe, [0.0, 0.0, 0.2, 0.35])
        risk["watch"] = fuzz.trimf(risk.universe, [0.3, 0.5, 0.7])
        risk["critical"] = fuzz.trapmf(risk.universe, [0.65, 0.8, 1.0, 1.0])

        rules = [
            ctrl.Rule(spo2["low"] & nn["high"], risk["critical"]),
            ctrl.Rule(spo2["low"] & temp["fever"], risk["critical"]),
            ctrl.Rule(hr["high"] & temp["fever"], risk["critical"]),
            ctrl.Rule(hr["high"] & nn["high"], risk["critical"]),
            ctrl.Rule(hr["low"] & spo2["low"], risk["critical"]),
            ctrl.Rule(temp["high_fever"], risk["critical"]),
            ctrl.Rule(hr["low"] & nn["high"], risk["critical"]),
            ctrl.Rule(nn["high"] & hr["normal"] & spo2["normal"] & temp["normal"], risk["watch"]),
            ctrl.Rule(nn["medium"], risk["watch"]),
            ctrl.Rule(hr["high"] | temp["fever"], risk["watch"]),
            ctrl.Rule(spo2["low"] & nn["medium"], risk["watch"]),
            ctrl.Rule(hr["normal"] & spo2["normal"] & temp["normal"] & nn["low"], risk["normal"]),
        ]

        self._rules = rules
        self._system = ctrl.ControlSystem(rules)
        self._antecedents = {"hr": hr, "spo2": spo2, "temp": temp, "nn_score": nn}
        self._consequent = risk

    def _new_sim(self) -> ctrl.ControlSystemSimulation:
        return ctrl.ControlSystemSimulation(self._system)

    def evaluate(self, hr: float, spo2: float, temp: float, nn_score: float) -> FuzzyDecision:
        sim = self._new_sim()
        sim.input["hr"] = float(np.clip(hr, 30, 200))
        sim.input["spo2"] = float(np.clip(spo2, 70, 100))
        sim.input["temp"] = float(np.clip(temp, 34.0, 43.0))
        sim.input["nn_score"] = float(np.clip(nn_score, 0.0, 1.0))
        try:
            sim.compute()
            score = float(sim.output["risk"])
        except Exception:
            score = float(nn_score)
        level = self._level(score)
        return FuzzyDecision(score=score, level=level, fired_rules=self._which_fired(hr, spo2, temp, nn_score))

    @staticmethod
    def _level(score: float) -> str:
        if score < 0.4:
            return "normal"
        if score < 0.7:
            return "watch"
        return "critical"

    def _which_fired(self, hr: float, spo2: float, temp: float, nn_score: float) -> list[str]:
        fired: list[str] = []
        if spo2 < 93 and nn_score > 0.65:
            fired.append("low_spo2+high_nn")
        if spo2 < 93 and temp > 37.5:
            fired.append("low_spo2+fever")
        if hr > 115 and temp > 37.5:
            fired.append("high_hr+fever")
        if hr > 115 and nn_score > 0.65:
            fired.append("high_hr+high_nn")
        if hr < 55 and spo2 < 93:
            fired.append("low_hr+low_spo2")
        if temp > 39.0:
            fired.append("high_fever")
        if nn_score > 0.3 and nn_score < 0.75:
            fired.append("nn_medium")
        return fired

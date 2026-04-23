from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.alerts.levels import RiskLevel
from src.alerts.store import AlertStore
from src.data.simulator import VitalsSimulator, default_events
from src.decision.hybrid_engine import HybridEngine
from src.monitoring.multi_patient import MultiPatientMonitor


LEVEL_TAG = {"normal": "[ OK ]", "watch": "[WATCH]", "critical": "[CRIT]", "warming_up": "[WARM]"}


def _render_snapshot(rows: list[dict]) -> None:
    print("-" * 84)
    print(f"{'patient':<10} {'level':<10} {'nn':>6} {'fuzzy':>7}  reason")
    for r in sorted(rows, key=lambda x: x["patient_id"]):
        nn = f"{r['nn_score']:.2f}" if r["nn_score"] is not None else "  -"
        fz = f"{r['fuzzy_score']:.2f}" if r["fuzzy_score"] is not None else "   -"
        tag = LEVEL_TAG.get(r["level"], r["level"])
        print(f"{r['patient_id']:<10} {tag:<10} {nn:>6} {fz:>7}  {r['reason']}")


def main():
    ap = argparse.ArgumentParser(description="Run live multi-patient monitoring from the simulator.")
    ap.add_argument("--patients", type=int, default=3)
    ap.add_argument("--duration", type=float, default=120.0, help="simulated seconds")
    ap.add_argument("--tick", type=float, default=1.0, help="simulated seconds per step")
    ap.add_argument("--realtime", action="store_true", help="sleep between ticks to mimic real time")
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--print-every", type=int, default=10)
    args = ap.parse_args()

    print("loading hybrid engine")
    engine = HybridEngine.from_weights(args.weights)
    monitor = MultiPatientMonitor(engine)
    store = AlertStore()

    for i in range(args.patients):
        pid = f"p{i:03d}"
        sim = VitalsSimulator(
            patient_id=pid,
            events=default_events(seed=args.seed + i),
            seed=args.seed + i,
        )
        monitor.add(sim)
    print(f"monitoring {args.patients} patients for {args.duration:.0f}s")

    n_steps = int(args.duration / args.tick)
    logged_alerts = 0
    for step in range(n_steps):
        decisions = monitor.tick(dt=args.tick)
        for pid, d in decisions.items():
            if d is not None:
                level = RiskLevel.parse(d.level)
                if level.is_alert:
                    store.log(pid, level, d.nn_score, d.fuzzy_score, d.reason, ts=monitor.t)
                    logged_alerts += 1
        if step % args.print_every == 0:
            print(f"\n== t={monitor.t:.0f}s  alerts_logged={logged_alerts} ==")
            _render_snapshot(monitor.snapshot())
        if args.realtime:
            time.sleep(args.tick)

    print(f"\ndone. total alerts logged: {logged_alerts}")
    counts = store.count_by_level()
    print(f"alert breakdown: {counts}")


if __name__ == "__main__":
    main()

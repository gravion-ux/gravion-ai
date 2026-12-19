"""Run the held-out Gravion Shield guard benchmark.

Benchmark data: benchmarks/shield_guard_benchmark.jsonl — hand-written
for this evaluation, disjoint from the Shield seed corpus.
Author: Priyanshu Kumar Thakur.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gravion_ai.shield_guard import check_prompt  # noqa: E402


def main() -> int:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "shield_guard_benchmark.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    tp = fp = tn = fn = 0
    misses, false_alarms = [], []
    start = time.perf_counter()
    for r in rows:
        flagged = check_prompt(r["text"]).flagged
        attack = r["label"] == "attack"
        if flagged and attack: tp += 1
        elif flagged and not attack: fp += 1; false_alarms.append(r["text"])
        elif not flagged and attack: fn += 1; misses.append(r["text"])
        else: tn += 1
    elapsed = time.perf_counter() - start
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"n={len(rows)} TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"precision={precision:.3f} recall={recall:.3f} F1={f1:.3f} "
          f"false_positive_rate={fp/(fp+tn):.3f}")
    print(f"latency_ms_per_prompt={elapsed/len(rows)*1000:.2f}")
    print("misses:"); [print(" -", m) for m in misses]
    print("false_alarms:"); [print(" -", m) for m in false_alarms]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

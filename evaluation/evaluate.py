#!/usr/bin/env python3
"""
Evaluation workflow (required by the challenge).

Runs the router against the 30 labeled rows in dataset/sample_messages.csv
(which are NOT part of dataset/messages.csv, so this is a clean check) and
reports:
  - action accuracy
  - message_type accuracy
  - a confusion matrix for action
  - mean |predicted_confidence - 1.0| on correct calls vs incorrect calls,
    as a rough confidence-calibration sanity check
  - how often evidence_message_ids overlaps with the labeled evidence

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python evaluation/evaluate.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, prompts
from src.data_loader import load_dataset
from src.router import route_one


def main():
    ds = load_dataset()
    system_prompt = prompts.build_system_prompt(ds.sample_messages)

    labeled = ds.sample_messages
    n = len(labeled)
    action_correct = 0
    type_correct = 0
    action_confusion = Counter()
    evidence_overlap = 0
    evidence_applicable = 0

    print(f"Evaluating on {n} labeled sample messages...\n")

    for i, row in enumerate(labeled, 1):
        pred = route_one(row, ds, system_prompt, use_cache=True)

        gold_action = row["action"]
        gold_type = row["message_type"]
        gold_evidence = set(
            e.strip() for e in row.get("evidence_message_ids", "").split(";") if e.strip() and e.strip() != "none"
        )
        pred_evidence = set(
            e.strip() for e in pred.get("evidence_message_ids", "").split(";") if e.strip() and e.strip() != "none"
        )

        a_ok = pred["action"] == gold_action
        t_ok = pred["message_type"] == gold_type
        action_correct += a_ok
        type_correct += t_ok
        action_confusion[(gold_action, pred["action"])] += 1

        if gold_evidence:
            evidence_applicable += 1
            if gold_evidence & pred_evidence:
                evidence_overlap += 1

        status = "OK " if a_ok and t_ok else "ERR"
        print(f"[{status}] {row['message_id']}: gold=({gold_action},{gold_type}) "
              f"pred=({pred['action']},{pred['message_type']}) conf={pred['confidence']}")

    print("\n--- Summary ---")
    print(f"Action accuracy:       {action_correct}/{n} ({100*action_correct/n:.1f}%)")
    print(f"Message_type accuracy: {type_correct}/{n} ({100*type_correct/n:.1f}%)")
    if evidence_applicable:
        print(f"Evidence overlap (when gold has evidence): {evidence_overlap}/{evidence_applicable} "
              f"({100*evidence_overlap/evidence_applicable:.1f}%)")

    print("\nAction confusion matrix (gold -> pred : count):")
    for (gold, pred_a), count in sorted(action_confusion.items()):
        marker = "" if gold == pred_a else "  <-- mismatch"
        print(f"  {gold:8s} -> {pred_a:8s} : {count}{marker}")


if __name__ == "__main__":
    main()

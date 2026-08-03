"""Writes the final predictions to dataset/output.csv in the exact schema."""
from __future__ import annotations

import csv

from . import config

FIELDNAMES = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]


def write_output(results: list[dict], path=None) -> None:
    path = path or config.OUTPUT_CSV
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in FIELDNAMES})

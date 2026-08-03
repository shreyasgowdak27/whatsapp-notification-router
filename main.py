#!/usr/bin/env python3
"""
Message Notification Router -- entry point.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python main.py                      # route all of dataset/messages.csv
    python main.py --limit 10           # smoke-test on the first 10 rows
    python main.py --no-cache           # ignore cached per-message results
    python main.py --workers 1          # disable concurrency (fully sequential)

Writes dataset/output.csv with columns:
    message_id,action,message_type,reason,confidence,evidence_message_ids
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from src import config, prompts, writer
from src.data_loader import load_dataset
from src.router import route_one


def main():
    parser = argparse.ArgumentParser(description="Route dataset/messages.csv to output.csv")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N messages (testing).")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent API calls (I/O-bound, safe to parallelize).")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached per-message results and re-call the LLM.")
    args = parser.parse_args()

    if config.LLM_PROVIDER == "anthropic":
        if not config.ANTHROPIC_API_KEY:
            print("ERROR: ANTHROPIC_API_KEY is not set. Export it and re-run.", file=sys.stderr)
            sys.exit(1)
    else:
        if not config.GEMINI_API_KEY:
            print("ERROR: GEMINI_API_KEY is not set. Export it and re-run.", file=sys.stderr)
            sys.exit(1)

    print(f"Loading dataset from {config.DATASET_DIR} ...")
    ds = load_dataset()
    messages = ds.messages[: args.limit] if args.limit else ds.messages
    active_model = config.ANTHROPIC_MODEL if config.LLM_PROVIDER == "anthropic" else config.GEMINI_MODEL
    print(f"Routing {len(messages)} messages with provider={config.LLM_PROVIDER} model={active_model} ...")

    system_prompt = prompts.build_system_prompt(ds.sample_messages)

    results_by_id: dict[str, dict] = {}
    t0 = time.time()

    def _work(msg):
        return route_one(msg, ds, system_prompt, use_cache=not args.no_cache)

    if args.workers <= 1:
        for i, msg in enumerate(messages, 1):
            results_by_id[msg["message_id"]] = _work(msg)
            print(f"  [{i}/{len(messages)}] {msg['message_id']} -> {results_by_id[msg['message_id']]['action']}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_work, msg): msg for msg in messages}
            done = 0
            for fut in as_completed(futures):
                msg = futures[fut]
                done += 1
                try:
                    result = fut.result()
                except Exception as exc:
                    print(f"  [{done}/{len(messages)}] {msg['message_id']} FAILED: {exc}", file=sys.stderr)
                    result = {
                        "message_id": msg["message_id"],
                        "action": "digest",
                        "message_type": "unknown",
                        "reason": f"Routing failed ({exc.__class__.__name__}); defaulted to safe digest.",
                        "confidence": 0.0,
                        "evidence_message_ids": "none",
                    }
                else:
                    print(f"  [{done}/{len(messages)}] {msg['message_id']} -> {result['action']}")
                results_by_id[msg["message_id"]] = result

    ordered_results = [results_by_id[m["message_id"]] for m in messages]
    writer.write_output(ordered_results)

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s. Wrote {len(ordered_results)} rows to {config.OUTPUT_CSV}")


if __name__ == "__main__":
    main()

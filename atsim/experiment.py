"""Run generation experiments with resume support."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .prompts import messages


def done_keys(path):
    p = Path(path)
    if not p.exists():
        return set()
    keys = set()
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            keys.add((r["model"], r["condition"], r["case_id"]))
    return keys


def run_generations(model, cases, conditions=("A", "B", "C"), out_path="results/generations.jsonl", verbose=True):
    """Generate one hint per (case, condition) for `model`; append to JSONL; skip finished items."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    todo = [(c, cond) for c in cases for cond in conditions if (model.name, cond, c["case_id"]) not in done]
    if verbose:
        print(f"{model.name}: {len(todo)} generations to run ({len(done)} already done)")
    t0 = time.time()
    with out.open("a") as f:
        for i, (case, cond) in enumerate(todo, 1):
            resp = model.generate(messages(case, cond))
            row = {"model": model.name, "condition": cond, "case_id": case["case_id"], "bug_id": case["bug_id"],
                   "project_id": case["project_id"], "category": case["category"], "lang": case["lang"],
                   "response": resp, "latency_s": getattr(model, "last_latency", None),
                   "new_tokens": getattr(model, "last_tokens", None)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if verbose and (i % 10 == 0 or i == len(todo)):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el / i:.1f}s/item  eta {el / i * (len(todo) - i) / 60:.1f} min")
    return out

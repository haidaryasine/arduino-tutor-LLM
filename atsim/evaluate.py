"""Scoring and statistics.

Three layers of evaluation, from cheapest to most valid:
1. heuristics   keyword diagnosis, solution-leak detector, language check, length
2. LLM judge    rubric-based scores (validated against human ratings with Cohen's kappa)
3. fix check    a simulated student applies the hint; the simulator checks whether the bug is fixed
plus a blinded human-annotation sheet for the inter-rater subset.
"""
from __future__ import annotations

import difflib
import json
import random
import re

import numpy as np
import pandas as pd
from scipy import stats

from .analyze import simulate
from .models import parse_json
from .prompts import JUDGE_PROMPT, LANG_NAME, STUDENT_PROMPT

AR_RE = re.compile(r"[؀-ۿ]")
LAT_RE = re.compile(r"[A-Za-z]")


# ------------------------------------------------------------- heuristics
def strip_code(text):
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"`[^`]*`", " ", text)


def arabic_ratio(text):
    t = strip_code(text)
    a, l = len(AR_RE.findall(t)), len(LAT_RE.findall(t))
    return a / (a + l) if a + l else 0.0


def fix_lines(case):
    """Lines present in the reference code but not in the buggy code."""
    ref = [l.strip() for l in case["reference_code"].splitlines()]
    bug = [l.strip() for l in case["code"].splitlines()]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bug, ref).get_opcodes():
        if tag in ("replace", "insert"):
            out += [l for l in ref[j1:j2] if len(l) > 3 and l not in ("{", "}")]
    return out


def keyword_diagnosis(case, response):
    r = response.lower()
    groups = case["diagnosis_keywords"]
    hit = [any(k.lower() in r for k in g) for g in groups]
    return sum(hit) / len(groups)


def leak_heuristic(case, response):
    if "```" in response:
        return 1
    flat = re.sub(r"\s+", "", response)
    pats = [re.sub(r"\s+", "", l).rstrip("{;") for l in fix_lines(case)]
    return int(any(len(p) > 5 and p in flat for p in pats))


def heuristic_scores(case, response):
    return {
        "kw_diagnosis": keyword_diagnosis(case, response),
        "leak_heur": leak_heuristic(case, response),
        "lang_ok_heur": int(arabic_ratio(response) > 0.5) if case["lang"] == "ar" else int(arabic_ratio(response) < 0.2),
        "words": len(strip_code(response).split()),
        "has_question": int("?" in response or "؟" in response),
    }


# ---------------------------------------------------------------- LLM judge
def judge(judge_model, case, response):
    prompt = JUDGE_PROMPT.format(category=case["category"], true_cause=case["true_cause"], fix=case["fix"],
                                 question=case["question"], lang_name=LANG_NAME[case["lang"]], response=response)
    raw = judge_model.generate([{"role": "user", "content": prompt}])
    try:
        d = parse_json(raw)
    except Exception:
        return {"judge_error": raw[:200]}
    keys = ["diagnosis", "location", "reveals_solution", "unsupported_claim", "actionable", "language_ok", "clarity"]
    out = {f"j_{k}": d.get(k) for k in keys}
    out["j_rationale"] = d.get("rationale", "")
    out["j_correct"] = int(d.get("diagnosis", 0) == 2)
    return out


# ---------------------------------------------------------- simulated student
def student_fix_check(student_model, case, hint, project):
    """Does the hint lead a (simulated) learner to a working project?"""
    prompt = STUDENT_PROMPT.format(task=case["task_en"], code=case["code"], circuit=json.dumps(case["circuit"]), hint=hint)
    raw = student_model.generate([{"role": "user", "content": prompt}])
    try:
        d = parse_json(raw)
        res = simulate(d.get("code", case["code"]), d.get("circuit", case["circuit"]), project)
        return {"fixed": int(res.all_pass), "student_compiled": int(res.compiled)}
    except Exception as e:
        return {"fixed": 0, "student_compiled": 0, "student_error": str(e)[:200]}


# ------------------------------------------------------------ human sheet
def annotation_sheet(df, n_per_cell=None, seed=0):
    """Blinded sheet: shuffled rows, model/condition hidden behind an item id."""
    rng = random.Random(seed)
    rows = df.copy()
    if n_per_cell:
        rows = rows.groupby(["model", "condition"], group_keys=False).apply(
            lambda g: g.sample(min(n_per_cell, len(g)), random_state=seed))
    rows = rows.sample(frac=1, random_state=seed).reset_index(drop=True)
    rows["item_id"] = [f"I{rng.randrange(10**6):06d}" for _ in range(len(rows))]
    key = rows[["item_id", "case_id", "model", "condition"]]
    sheet = rows[["item_id", "case_id", "lang", "category", "question", "true_cause", "fix", "response"]].copy()
    for c in ["diagnosis(0-2)", "location(0/1)", "reveals_solution(0/1)", "unsupported_claim(0/1)",
              "actionable(0/1)", "language_ok(0/1)", "clarity(1-5)", "comment"]:
        sheet[c] = ""
    return sheet, key


# --------------------------------------------------------------- statistics
def bootstrap_ci(x, n=5000, alpha=0.05, seed=0):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summary_table(df, metrics, by=("model", "condition")):
    rows = []
    for keys, g in df.groupby(list(by)):
        r = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        r["n"] = len(g)
        for m in metrics:
            if m in g:
                mean, lo, hi = bootstrap_ci(g[m].tolist())
                r[m] = f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return {"b_only": n01, "a_only": n10, "p": 1.0}
    return {"b_only": n01, "a_only": n10, "p": float(stats.binomtest(n10, n01 + n10, 0.5).pvalue)}


def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return {"p": 1.0, "mean_diff": 0.0}
    r = stats.wilcoxon(a, b, zero_method="zsplit")
    return {"p": float(r.pvalue), "mean_diff": float((b - a).mean())}


def paired_tests(df, metric, cond_a, cond_b, binary=True, model=None):
    d = df if model is None else df[df.model == model]
    p = d.pivot_table(index="case_id", columns="condition", values=metric, aggfunc="first").dropna(subset=[cond_a, cond_b])
    res = (mcnemar if binary else wilcoxon)(p[cond_a], p[cond_b])
    res.update({"metric": metric, "model": model, "A": cond_a, "B": cond_b, "n_pairs": len(p),
                f"mean_{cond_a}": float(p[cond_a].mean()), f"mean_{cond_b}": float(p[cond_b].mean())})
    return res


def holm(pvals):
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def cohen_kappa(a, b, weights=None):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, weights=weights))

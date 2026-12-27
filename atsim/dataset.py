"""Load reference projects, inject labelled bugs, simulate, and build pilot cases."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .analyze import report, simulate
from .circuit import Circuit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_projects(root=DATA / "projects"):
    out = {}
    for d in sorted(Path(root).iterdir()):
        if not (d / "project.json").exists():
            continue
        p = json.loads((d / "project.json").read_text())
        p["code"] = (d / "sketch.ino").read_text()
        p["circuit"] = json.loads((d / "circuit.json").read_text())
        out[p["id"]] = p
    return out


def load_bugs(path=DATA / "bugs.json"):
    return json.loads(Path(path).read_text())


def apply_code_patch(code: str, patch):
    for old, new in patch:
        if old not in code:
            raise ValueError(f"code patch target not found: {old!r}")
        code = code.replace(old, new)
    return code


def apply_circuit_patch(circ: dict, patch: dict):
    c = copy.deepcopy(circ)
    norm = lambda x: sorted(x)
    for rm in patch.get("remove", []):
        before = len(c["connections"])
        c["connections"] = [x for x in c["connections"] if norm(x) != norm(rm)]
        if len(c["connections"]) == before:
            raise ValueError(f"circuit patch: connection not found {rm}")
    c["connections"] += [list(x) for x in patch.get("add", [])]
    rmc = set(patch.get("remove_components", []))
    c["components"] = [x for x in c["components"] if x["id"] not in rmc]
    c["components"] += patch.get("add_components", [])
    return c


def build_case(project: dict, bug: dict):
    code = apply_code_patch(project["code"], bug.get("code_patch", []))
    circ = apply_circuit_patch(project["circuit"], bug.get("circuit_patch", {}))
    return make_case(project, code, circ, bug)


def make_case(project: dict, code: str, circ: dict, bug: dict):
    """Simulate a (buggy) project state and package everything the prompts and scorers need."""
    sim = simulate(code, circ, project)
    exposed = (not sim.compiled) or (not all(t[1] for t in sim.tests)) or any(
        f.severity in ("error", "warning") for f in sim.findings)
    return {
        "bug_id": bug.get("id"), "project_id": project["id"], "category": bug["category"],
        "fix_location": bug.get("fix_location", "code"), "level": project["level"],
        "visible_in_code_only": bug.get("visible_in_code_only", bug.get("fix_location", "code") == "code" and bug["category"] != "pin_mismatch"),
        "task_en": project["task_en"], "task_ar": project["task_ar"],
        "code": code, "circuit": circ, "circuit_text": Circuit.from_json(circ).describe(),
        "compiled": sim.compiled, "compile_output": sim.compile_output or "Compilation successful (no errors).",
        "sim_report": report(sim, circ),
        "tests": [{"name": n, "passed": ok, "detail": m} for n, ok, m in sim.tests],
        "findings": [f.text() for f in sim.findings],
        "simulator_exposes_bug": exposed,
        "question_en": bug.get("question_en", ""), "question_ar": bug.get("question_ar", ""),
        "true_cause": bug["true_cause"], "fix": bug["fix"],
        "reference_hint_en": bug.get("reference_hint_en", ""), "reference_hint_ar": bug.get("reference_hint_ar", ""),
        "diagnosis_keywords": bug.get("diagnosis_keywords", [[]]),
        "reference_code": project["code"], "reference_circuit": project["circuit"],
    }


def build_cases(projects=None, bugs=None, languages=("en", "ar")):
    projects = projects or load_projects()
    bugs = bugs or load_bugs()
    cases = []
    for b in bugs:
        base = build_case(projects[b["project"]], b)
        for lang in languages:
            c = dict(base)
            c["lang"] = lang
            c["case_id"] = f"{b['id']}_{lang}"
            c["question"] = base[f"question_{lang}"]
            c["task"] = base[f"task_{lang}"]
            c["reference_hint"] = base[f"reference_hint_{lang}"]
            cases.append(c)
    return cases


def save_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

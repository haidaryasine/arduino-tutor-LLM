"""Generate the Jupyter notebooks (keeps them in sync with the atsim package)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def nb(cells, gpu=False):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"] = {"gpuType": "T4", "provenance": []}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


SETUP = code('''
# --- Setup: Google Colab (project kept on Google Drive) or local Jupyter ------
# On Colab the project lives in  MyDrive/arduino-tutor-thesis  so every result survives a disconnect.
# First time: upload arduino-tutor-thesis.zip to the top of My Drive. To update the CODE later, upload a newer
# zip to the same place: code folders are refreshed automatically, your data/ and results/ are never touched.
import os, sys, glob, zipfile, shutil
IN_COLAB = "google.colab" in sys.modules
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = "/content/drive/MyDrive"
    ROOT, ZIP = f"{DRIVE}/arduino-tutor-thesis", f"{DRIVE}/arduino-tutor-thesis.zip"
    CODE = ("atsim/", "notebooks/", "tools/", "docs/", "README.md", "requirements.txt", "data/projects/", "data/bugs.json")
    stamp = f"{ROOT}/.code_from_zip"
    if os.path.exists(ZIP) and (not os.path.isdir(ROOT) or not os.path.exists(stamp)
                                or os.path.getmtime(ZIP) > float(open(stamp).read() or 0)):
        with zipfile.ZipFile(ZIP) as z:
            fresh = not os.path.isdir(ROOT)
            for m in z.namelist():
                rel = m.split("/", 1)[1] if "/" in m else ""
                if rel and (fresh or rel.startswith(CODE)):
                    z.extract(m, DRIVE)
        os.makedirs(ROOT, exist_ok=True)
        open(stamp, "w").write(str(os.path.getmtime(ZIP)))
        print("code refreshed from", ZIP)
    assert os.path.isdir(ROOT), "Upload arduino-tutor-thesis.zip to the top of your Google Drive (My Drive) first."
    os.chdir(ROOT)
elif not os.path.isdir("atsim"):
    zips = glob.glob("arduino-tutor-thesis*.zip")
    zipfile.ZipFile(zips[0]).extractall(".")
    os.chdir("arduino-tutor-thesis")
sys.path.insert(0, os.getcwd())
for mod in [m for m in sys.modules if m == "atsim" or m.startswith("atsim.")]:
    del sys.modules[mod]          # pick up refreshed code without restarting
assert shutil.which("g++"), "g++ is required for the simulator (preinstalled on Colab/Linux; on Windows use WSL or MinGW-w64)"
os.makedirs("results", exist_ok=True)
print("project root:", os.getcwd())
''')

# ============================================================== notebook 01
nb01 = nb([
    md('''
# 01 · Pilot dataset and simulator grounding

**Thesis:** *Grounding small language models in simulator state for Arabic/English hint generation in Arduino programming education*

This notebook builds the pilot benchmark and shows the **information gap** that motivates the thesis, **without any language model**:

1. Six reference Arduino Uno projects (Levels 1–3, PCEval-style), each with code, a logical circuit, a scripted scenario and automatic behaviour tests.
2. 27 labelled novice bugs in five categories (compile, logic, pin mismatch, wiring, timing), each with a learner question in **English and Arabic** and a reference hint.
3. The `atsim` co-simulator: the sketch is compiled against a host-side Arduino mock and run in virtual time, and inputs (buttons, potentiometer, light sensor) are driven by the circuit netlist. It produces the **simulator report** used in prompt condition **C**.

**Preliminary result (no LLM needed):** how much of the bug evidence a code-only tutor can see at all.
'''),
    SETUP,
    code('''
import json, pandas as pd
from atsim.dataset import load_projects, load_bugs, build_cases, save_jsonl
from atsim.analyze import simulate, report
pd.set_option("display.max_colwidth", 120)

projects = load_projects()
rows = []
for pid, p in projects.items():
    r = simulate(p["code"], p["circuit"], p)
    rows.append({"project": pid, "level": p["level"], "concepts": ", ".join(p["concepts"]),
                 "compiles": r.compiled, "behaviour tests": f"{sum(t[1] for t in r.tests)}/{len(r.tests)}",
                 "wiring issues": sum(f.severity in ("error", "warning") for f in r.findings)})
pd.DataFrame(rows)
'''),
    md("Sanity check: every **reference** project must compile, pass all its behaviour tests and have no wiring issues. Below is the simulator report for one reference project."),
    code('''
p = projects["p2_button_led"]
print(report(simulate(p["code"], p["circuit"], p), p["circuit"]))
'''),
    md('''
## Bug catalogue

Each bug is a minimal **patch** to the code and/or the circuit of a reference project, with a ground-truth cause and fix. Bugs were chosen to cover common novice error types reported in the physical-computing literature (PCEval's finding that LLMs fail most on pin assignments and breadboard wiring motivates the *wiring* and *pin_mismatch* categories).
'''),
    code('''
cases = build_cases(projects, load_bugs(), languages=("en", "ar"))
df = pd.DataFrame(cases)
bugs = df[df.lang == "en"]
display(pd.crosstab(bugs.category, bugs.project_id, margins=True))
bugs[["bug_id", "project_id", "category", "fix_location", "true_cause"]]
'''),
    md('''
## Simulator coverage

A bug is **exposed** if the sketch fails to compile, a behaviour test fails, or the wiring check reports an error or warning. Every pilot bug must be exposed: otherwise the label could not be checked automatically.
'''),
    code('''
cov = bugs.assign(failed_tests=bugs.tests.apply(lambda t: sum(not x["passed"] for x in t)),
                  wiring_flags=bugs.findings.apply(lambda f: sum(("[ERROR]" in x or "[WARNING]" in x) for x in f)))
print("exposed by simulator:", int(bugs.simulator_exposes_bug.sum()), "/", len(bugs))
cov[["bug_id", "category", "compiled", "failed_tests", "wiring_flags", "simulator_exposes_bug"]]
'''),
    md('''
## Preliminary result 1: what can each tutor condition *see*?

| Condition | Input to the tutor |
|---|---|
| **A** code only | task, learner code, learner question (a plain chatbot) |
| **B** + toolchain | A + compiler output + circuit netlist |
| **C** + simulator | B + simulator report (wiring check, observed behaviour, behaviour tests) |

For each bug we check whether the **evidence of the true cause** is present in the input:
- **A**: only if an expert could find the cause from the code alone (`visible_in_code_only`). Wiring bugs, and pin mismatches (where the code is only wrong *relative to* the wiring), are invisible.
- **B**: the faulty element is present either in the code or in the netlist, but must be *inferred*. Compile errors are stated explicitly.
- **C**: explicitly stated by the simulator, as a failed test or a wiring finding.
'''),
    code('''
def evidence(row):
    return pd.Series({
        "A: cause in input": row.visible_in_code_only,
        "B: cause in input": True,
        "B: stated explicitly": not row.compiled,
        "C: stated explicitly": row.simulator_exposes_bug,
    })
ev = bugs.join(bugs.apply(evidence, axis=1))
summary = ev.groupby("category")[["A: cause in input", "B: cause in input", "B: stated explicitly", "C: stated explicitly"]].mean().round(2)
summary.loc["ALL"] = ev[["A: cause in input", "B: cause in input", "B: stated explicitly", "C: stated explicitly"]].mean().round(2)
summary
'''),
    md('''
**Reading the table.** A code-only tutor (condition A) cannot, even in principle, see the cause of *wiring* bugs or of code–circuit *pin mismatches*: it can only guess. Conditions B and C make that evidence available, and C states it explicitly. Whether a **small** model actually *uses* the evidence, and whether it turns it into a good *hint* rather than a full solution, is the empirical question that notebooks 02–03 test.
'''),
    md("## The three prompts for one case\n\nIdentical system prompt (tutoring policy); only the grounding block changes."),
    code('''
from atsim.prompts import messages
case = next(c for c in cases if c["case_id"] == "B17_en")
for cond in "ABC":
    m = messages(case, cond)
    print(f"================ CONDITION {cond}  ({len(m[1]['content'])} chars) ================")
    print(m[1]["content"][-1400:] if cond == "C" else m[1]["content"][:900])
'''),
    code('''
os.makedirs("results", exist_ok=True)
save_jsonl(cases, "data/pilot_cases.jsonl")
summary.to_csv("results/prelim_evidence_by_category.csv")
print("saved data/pilot_cases.jsonl with", len(cases), "cases (", len(bugs), "bugs x 2 languages)")
'''),
    md('''
## Optional: automatic bug injection for the larger dataset

`atsim.mutate` applies 16 generic mutation operators (11 code, 5 circuit) and keeps only mutants that the simulator shows to be broken (**simulator-verified labels**). This is how the training and test sets for fine-tuning (notebook 04) are scaled up.
'''),
    code('''
from atsim.mutate import generate_mutants
muts = [m for p in projects.values() for m in generate_mutants(p, max_per_op=2)]
mdf = pd.DataFrame(muts)
print(len(mdf), "verified mutants from", len(projects), "projects")
pd.crosstab(mdf.operator, mdf.category)
'''),
])

# ============================================================== notebook 02
nb02 = nb([
    md('''
# 02 · Pilot experiment E1: does grounding help a small model give better hints?

**Design:** within-case comparison. Every model receives every case under all three conditions (A, B, C), with greedy decoding (deterministic) and the same tutoring system prompt.

| Factor | Levels |
|---|---|
| Model size (Qwen3.5 family) | **4B** (main tutor) · 2B (smaller deployment) · 9B (larger open reference) · optional API reference |
| Grounding condition | A code only · B + compiler & circuit · C + simulator report |
| Language | English · Arabic |
| Cases | 27 bugs × 2 languages = 54 |

Output: `results/generations.jsonl` (one row per model × condition × case), scored in notebook 03.

**Thinking mode** is switched **off** for all tutor runs: hints are short, and latency matters on a school server. Decoding is greedy (deterministic), so the A/B/C comparison is reproducible. Qwen's recommended sampling settings are therefore not used; the thesis states this.

**Runtime:** Colab T4 GPU, roughly 20–30 min for 162 hints with the 4B model. Re-running resumes where it stopped.
'''),
    SETUP,
    code('''
# Qwen3.5 needs a recent transformers (main branch); restart the runtime once after this cell if asked
!pip -q install -U "git+https://github.com/huggingface/transformers" accelerate bitsandbytes peft openai
import transformers; print("transformers", transformers.__version__)
'''),
    code('''
from atsim.dataset import load_jsonl
from atsim.experiment import run_generations
cases = load_jsonl("data/pilot_cases.jsonl")

CONDITIONS = ["A", "B", "C"]
LANGS = ["en", "ar"]          # set to ["en"] for a quicker first run
LIMIT = None                  # e.g. 6 for a smoke test
cases = [c for c in cases if c["lang"] in LANGS][:LIMIT]
OUT = "results/generations.jsonl"
print(len(cases), "cases x", len(CONDITIONS), "conditions")
'''),
    md("## Main tutor: Qwen3.5-4B (no fine-tuning, prompting only, thinking off)"),
    code('''
from atsim.models import HFModel
tutor = HFModel("Qwen/Qwen3.5-4B", load_in_4bit=False, enable_thinking=False)
print(tutor.name)
run_generations(tutor, cases, CONDITIONS, OUT)
'''),
    code('''
# free GPU memory before loading another model
import gc, torch
del tutor; gc.collect(); torch.cuda.empty_cache()
'''),
    md('''
## Size and deployment variants

* **Qwen3.5-2B**: how small can the tutor get before hint quality drops?
* **Qwen3.5-4B in 4-bit**: does quantizing for the school server change hint quality?
* **Qwen3.5-4B with thinking on** (optional, exploratory): does reasoning help diagnosis enough to justify the extra latency?
'''),
    code('''
VARIANTS = {
    "2b":       dict(model_id="Qwen/Qwen3.5-2B", load_in_4bit=False),
    "4b-4bit":  dict(model_id="Qwen/Qwen3.5-4B", load_in_4bit=True),
    "4b-think": dict(model_id="Qwen/Qwen3.5-4B", load_in_4bit=False, enable_thinking=True),
}
RUN_VARIANTS = []          # e.g. ["2b", "4b-4bit"]
for v in RUN_VARIANTS:
    m = HFModel(**VARIANTS[v])
    run_generations(m, cases, CONDITIONS, OUT)
    del m; gc.collect(); torch.cuda.empty_cache()
'''),
    md('''
## Optional: larger reference models (the upper bound the small model is compared with)

* the larger open model of the same family, `Qwen/Qwen3.5-9B` in 4-bit (fits a T4), and/or
* an API model (Gemini through your Google AI Studio key, stored in Colab Secrets as `GEMINI_API_KEY`).
'''),
    code('''
RUN_9B = False
if RUN_9B:
    q9 = HFModel("Qwen/Qwen3.5-9B", load_in_4bit=True)
    run_generations(q9, cases, CONDITIONS, OUT)
    del q9; gc.collect(); torch.cuda.empty_cache()

RUN_API = False
if RUN_API:
    from atsim.models import api_model             # key from Colab Secrets: GEMINI_API_KEY
    ref = api_model("gemini-4-hydrogen", provider="gemini", max_tokens=2048)
    run_generations(ref, cases, CONDITIONS, OUT)
'''),
    md("## Look at the outputs side by side"),
    code('''
import pandas as pd
from IPython.display import display, Markdown
gen = pd.DataFrame(load_jsonl(OUT))
print(gen.groupby(["model", "condition"]).size())
show = "B17_en"   # missing pull-down resistor (wiring bug: invisible in condition A)
c = next(x for x in load_jsonl("data/pilot_cases.jsonl") if x["case_id"] == show)
display(Markdown(f"**Question:** {c['question']}  \\n**True cause:** {c['true_cause']}"))
for _, r in gen[gen.case_id == show].sort_values(["model", "condition"]).iterrows():
    display(Markdown(f"**{r.model} · condition {r.condition}**\\n\\n> " + r.response.replace(chr(10), chr(10) + "> ")))
'''),
    code('''
# latency per model (relevant for local deployment)
gen.groupby("model")[["latency_s", "new_tokens"]].describe().round(2)
'''),
], gpu=True)

# ============================================================== notebook 03
nb03 = nb([
    md('''
# 03 · Evaluation and statistics

Scores every generated hint with three layers of measurement:

1. **Heuristics** (free, automatic): keyword diagnosis, solution leak, language, length.
2. **LLM judge** with a fixed rubric and access to the ground truth. It is validated against **human ratings** on a blinded subset (Cohen's κ), as in the methodology.
3. **Simulated-student fix check** (optional): a model applies the hint, and the simulator verifies whether the project now works.

Hypothesis tests are paired by case:
- binary outcomes use **exact McNemar**
- ordinal outcomes use **Wilcoxon signed-rank**
- p-values are **Holm**-corrected across the three condition comparisons
- 95% CIs are bootstrapped.

> If `results/generations.jsonl` does not exist yet, the notebook runs in **DEMO mode** on synthetic responses, only to test the pipeline. Demo numbers are **not results**.
'''),
    SETUP,
    code('''
if IN_COLAB:
    !pip -q install openai
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from atsim.dataset import load_jsonl, load_projects
from atsim import evaluate as ev

cases = {c["case_id"]: c for c in load_jsonl("data/pilot_cases.jsonl")}
GEN = Path("results/generations.jsonl")
DEMO = not GEN.exists()
if DEMO:
    print("DEMO MODE: synthetic responses (pipeline test only, NOT results)")
    rows = []
    for cid, c in cases.items():
        generic = {"en": "Check your code carefully line by line. What do you expect each line to do?",
                   "ar": "راجع الكود بعناية سطرًا بسطر. ماذا تتوقع أن يفعل كل سطر؟"}[c["lang"]]
        code_ok = c["visible_in_code_only"]
        rows += [{"model": "demo", "condition": "A", "case_id": cid, "response": c["reference_hint"] if code_ok and c["category"] == "compile" else generic},
                 {"model": "demo", "condition": "B", "case_id": cid, "response": c["reference_hint"] if (code_ok or c["category"] == "compile") else generic},
                 {"model": "demo", "condition": "C", "case_id": cid, "response": c["reference_hint"]}]
    gen = pd.DataFrame(rows)
else:
    gen = pd.DataFrame(load_jsonl(GEN))
meta = pd.DataFrame(cases.values())[["case_id", "bug_id", "project_id", "category", "lang", "fix_location", "visible_in_code_only", "question", "true_cause", "fix"]]
df = gen.drop(columns=[c for c in ["bug_id", "project_id", "category", "lang"] if c in gen]).merge(meta, on="case_id")
print(df.groupby(["model", "condition"]).size())
'''),
    md("## 1 · Heuristic scores"),
    code('''
H = df.apply(lambda r: pd.Series(ev.heuristic_scores(cases[r.case_id], r.response)), axis=1)
df = pd.concat([df.drop(columns=[c for c in H.columns if c in df]), H], axis=1)
ev.summary_table(df, ["kw_diagnosis", "leak_heur", "lang_ok_heur", "has_question", "words"])
'''),
    md('''
## 2 · LLM judge

Uses a strong model through an OpenAI-compatible API with the rubric in `atsim/prompts.py` (`JUDGE_PROMPT`). Results are cached in `results/judged.jsonl`.
**Validity:** the judge is only trusted after agreement with the human ratings (section 3) is acceptable (κ ≥ 0.6).
'''),
    code('''
import time
RUN_JUDGE = False
PROVIDER = "gemini"            # key from Colab Secrets: GEMINI_API_KEY (or "openai" with OPENAI_API_KEY)
JUDGE_MODEL = "gemini-4-carbon"  # must differ from the tutors AND from the teacher used for fine-tuning
PAUSE = 2                      # seconds between calls; raise if you see rate-limit (429) errors
JCACHE = Path("results/judged.jsonl")

def load_judged():
    return {(r["model"], r["condition"], r["case_id"]): r for r in load_jsonl(JCACHE)} if JCACHE.exists() else {}

if RUN_JUDGE:
    from atsim.models import api_model
    judge_model = api_model(JUDGE_MODEL, provider=PROVIDER, max_tokens=2048)
    done = load_judged()
    todo = [r for _, r in df.iterrows() if (r.model, r.condition, r.case_id) not in done]
    t0, errors = time.time(), 0
    print(f"{len(done)} already graded, {len(todo)} to go")
    with JCACHE.open("a") as f:
        for i, r in enumerate(todo, 1):
            j = ev.judge(judge_model, cases[r.case_id], r.response)
            f.write(json.dumps({"model": r.model, "condition": r.condition, "case_id": r.case_id,
                                "judge": JUDGE_MODEL, **j}, ensure_ascii=False) + "\\n"); f.flush()
            errors += "judge_error" in j
            el = time.time() - t0
            print(f"[{len(done) + i}/{len(df)}] {r.case_id} {r.condition} diag={j.get('j_diagnosis', 'ERR')} "
                  f"leak={j.get('j_reveals_solution', '-')} | {el / i:.1f}s/hint, ~{el / i * (len(todo) - i) / 60:.0f} min left, errors={errors}", flush=True)
            time.sleep(PAUSE)

judged = load_judged()
if judged:
    J = pd.DataFrame(judged.values())
    df = df.drop(columns=[c for c in J.columns if c.startswith("j_")], errors="ignore").merge(J, on=["model", "condition", "case_id"], how="left")
else:
    print("No judge scores yet: using the keyword heuristic as a stand-in for 'correct diagnosis' (exploratory only).")
    df["j_correct"] = (df.kw_diagnosis >= 0.5).astype(int)
    df["j_reveals_solution"] = df.leak_heur
print(len(judged), "hints graded by the judge")
'''),
    md('''
## 3 · Blinded human annotation (inter-rater reliability)

Export a shuffled sheet with model and condition hidden. Two raters (you and a second instructor) fill it in independently using `docs/annotation_guide.md`. Then load the ratings to compute:
- inter-rater κ between the two humans
- κ between the humans and the LLM judge
'''),
    code('''
sheet, key = ev.annotation_sheet(df.assign(response=df.response), n_per_cell=None)
Path("results").mkdir(exist_ok=True)
sheet.to_csv("results/annotation_sheet_rater1.csv", index=False, encoding="utf-8-sig")
sheet.to_csv("results/annotation_sheet_rater2.csv", index=False, encoding="utf-8-sig")
key.to_csv("results/annotation_key_DO_NOT_SHARE.csv", index=False)
print(len(sheet), "items exported for blind rating")
'''),
    code('''
# after rating: put the filled files in results/ as annotation_rater1_filled.csv / annotation_rater2_filled.csv
f1, f2 = Path("results/annotation_rater1_filled.csv"), Path("results/annotation_rater2_filled.csv")
if f1.exists() and f2.exists():
    r1, r2 = pd.read_csv(f1), pd.read_csv(f2)
    m = r1.merge(r2, on="item_id", suffixes=("_1", "_2")).merge(pd.read_csv("results/annotation_key_DO_NOT_SHARE.csv"), on="item_id")
    for col in ["diagnosis(0-2)", "reveals_solution(0/1)", "unsupported_claim(0/1)"]:
        a, b = m[col + "_1"].astype(int), m[col + "_2"].astype(int)
        print(f"human-human kappa {col}: {ev.cohen_kappa(a, b, weights='linear' if 'diagnosis' in col else None):.2f}")
    if "j_diagnosis" in df:
        mm = m.merge(df[["model", "condition", "case_id", "j_diagnosis"]], on=["model", "condition", "case_id"])
        print("human1-judge kappa diagnosis:", round(ev.cohen_kappa(mm["diagnosis(0-2)_1"].astype(int), mm.j_diagnosis.astype(int), "linear"), 2))
else:
    print("waiting for filled annotation sheets")
'''),
    md("## 4 · Main results table (mean [95% bootstrap CI])"),
    code('''
METRICS = [m for m in ["j_correct", "j_diagnosis", "j_location", "j_reveals_solution", "j_unsupported_claim", "j_actionable", "j_language_ok", "j_clarity", "leak_heur", "words"] if m in df]
main = ev.summary_table(df, METRICS)
main.to_csv("results/table_main.csv", index=False)
main
'''),
    md('''
## 5 · Hypothesis tests: H1 (grounding improves diagnosis)

H1: correct diagnosis rate C > A and B > A.
H1b: grounding does not increase solution leakage.
'''),
    code('''
tests = []
for model in df.model.unique():
    for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
        tests.append(ev.paired_tests(df, "j_correct", a, b, binary=True, model=model))
        tests.append(ev.paired_tests(df, "j_reveals_solution", a, b, binary=True, model=model))
        if "j_diagnosis" in df:
            tests.append(ev.paired_tests(df, "j_diagnosis", a, b, binary=False, model=model))
T = pd.DataFrame(tests)
T["p_holm"] = T.groupby(["model", "metric"]).p.transform(lambda p: ev.holm(p.tolist()))
T.to_csv("results/table_tests.csv", index=False)
T[["model", "metric", "A", "B", "n_pairs"] + [c for c in T.columns if c.startswith("mean_")] + ["p", "p_holm"]].round(4)
'''),
    md("## 6 · Where does grounding help? (by bug category and language)"),
    code('''
fig, axes = plt.subplots(1, df.model.nunique(), figsize=(6 * df.model.nunique(), 4), squeeze=False)
for ax, (model, g) in zip(axes[0], df.groupby("model")):
    t = g.pivot_table(index="category", columns="condition", values="j_correct", aggfunc="mean")
    t.plot.bar(ax=ax, rot=0, ylim=(0, 1), title=f"{model}: correct diagnosis rate")
    ax.set_ylabel("proportion correct"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig("results/fig_by_category.png", dpi=200); plt.show()

by_lang = df.pivot_table(index=["model", "lang"], columns="condition", values="j_correct", aggfunc="mean").round(2)
by_lang.to_csv("results/table_by_language.csv")
by_lang
'''),
    md('''
## 7 · Optional: simulated-student fix check

A separate model plays the learner: it receives the buggy project and the hint, and returns a corrected project. The simulator then checks whether all behaviour tests pass. This is an objective, execution-based measure of hint usefulness that adapts Phung et al.'s student-model validation to physical computing.
'''),
    code('''
RUN_STUDENT = False
if RUN_STUDENT:
    from atsim.models import api_model
    student = api_model("gemini-3.8-flash", provider="gemini", max_tokens=4096)
    projects = load_projects()
    sub = df[df.lang == "en"]
    res = [ev.student_fix_check(student, cases[r.case_id], r.response, projects[r.project_id]) for _, r in sub.iterrows()]
    sub = sub.assign(**pd.DataFrame(res, index=sub.index))
    display(sub.pivot_table(index="model", columns="condition", values="fixed", aggfunc="mean").round(2))
'''),
    code('''
df.to_csv("results/scored_hints.csv", index=False, encoding="utf-8-sig")
print("saved results/scored_hints.csv")
'''),
])

# ============================================================== notebook 04
nb04 = nb([
    md('''
# 04 · Experiment E2: QLoRA fine-tuning of Qwen3.5-4B for grounded hinting

**Hypotheses**
- **H2:** fine-tuning on tutor-quality hints improves diagnosis and reduces solution leakage compared with prompting alone.
- **H3:** fine-tuning and grounding interact: a model trained *with* simulator reports uses them better.

**2 × 3 design:** {base, fine-tuned} × {A, B, C}. Two adapters are trained: **SFT-A**, whose inputs are code-only prompts, and **SFT-C**, whose inputs are grounded prompts. Each is evaluated under all conditions.

**Validity safeguards**
- The split is **by project**: test projects are never seen in training. This measures generalisation to new projects, not memorised bugs.
- Labels are simulator-verified mutants. Teacher-drafted hints are human-reviewed before training.
- Hyperparameters are chosen on validation only. Results are reported over **3 seeds**.
- The loss covers only the assistant tokens (prompt masking).

> With only the 6 pilot projects this notebook is a **pipeline smoke test**. For the thesis, add more projects to `data/projects/` (e.g. converted from the PCEval benchmark's 50 projects) before the real run.
'''),
    SETUP,
    code('''
!pip -q install -U "git+https://github.com/huggingface/transformers" accelerate bitsandbytes peft openai
import json, random, pandas as pd
from pathlib import Path
from atsim.dataset import load_projects, make_case, save_jsonl, load_jsonl
from atsim.mutate import generate_mutants
from atsim.prompts import TEACHER_PROMPT, messages
from atsim.models import parse_json
projects = load_projects()
print(list(projects))
'''),
    md('''
## 0 · Settings

This is set up for the **full experiment** (`SMOKE = False`: all teacher calls, 3 epochs × 3 seeds per adapter). `SMOKE = True` runs everything small (about 30 teacher calls, 20 training steps per adapter) to check the pipeline on a new GPU. Work already done is cached and skipped, so an interrupted run can simply be started again.
'''),
    code('''
SMOKE = False
PROVIDER = "gemini"                 # API key from Colab Secrets: GEMINI_API_KEY
TEACHER_MODEL = "gemini-4-hydrogen" # writes the training hints; the judge (notebook 03) must be a DIFFERENT model
BASE = "Qwen/Qwen3.5-4B"            # model being fine-tuned
MAX_PER_OP = 3 if SMOKE else 8      # bugs per mutation operator per project
SEEDS = [13] if SMOKE else [13, 42, 2027]

import torch
gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
assert gpu, "No GPU: Runtime > Change runtime type > L4 (or A100)"
mem = gpu.total_memory / 2**30
BF16 = torch.cuda.is_bf16_supported()
# same effective batch (16) on every GPU, so results are comparable
BATCH, ACCUM = (8, 2) if mem > 60 else (4, 4) if mem > 20 else (2, 8)
print(f"GPU: {gpu.name}, {mem:.0f} GB, bf16={BF16} -> batch {BATCH} x accumulation {ACCUM}")
'''),
    md("## 1 · Split by project"),
    code('''
# Pilot split (pipeline smoke test). For the thesis: ~70% train / 10% val / 20% test projects, stratified by level.
SPLIT = {
    "train": ["p1_blink", "p3_traffic_light", "p5_pot_dimmer", "p6_night_light"],
    "val":   ["p4_button_buzzer"],
    "test":  ["p2_button_led"],
}
assert not (set(SPLIT["train"]) & set(SPLIT["test"]))
'''),
    md("## 2 · Generate simulator-verified bugs for train/val projects"),
    code('''
raw = {}
for split in ("train", "val"):
    raw[split] = []
    for pid in SPLIT[split]:
        for i, m in enumerate(generate_mutants(projects[pid], max_per_op=MAX_PER_OP, seed=0)):
            case = make_case(projects[pid], m["code"], m["circuit"], {**m, "id": f"{pid}_{m['operator']}_{i}"})
            case["operator"] = m["operator"]
            raw[split].append(case)
    print(split, len(raw[split]), pd.Series([c["category"] for c in raw[split]]).value_counts().to_dict())
'''),
    md('''
## 3 · Teacher-drafted questions and hints (EN + AR), then human review

A strong model writes a learner question and a graded hint from the **ground truth and the simulator report**. You then review and correct a sample, at least 20%, before training. Corrections are logged, so the thesis can report the teacher's error rate.
'''),
    code('''
import time
RUN_TEACHER = True
PAUSE = 1                         # seconds between calls; raise if you see rate-limit (429) errors
TCACHE = Path("data/teacher_hints.jsonl")
if RUN_TEACHER:
    from atsim.models import api_model
    teacher = api_model(TEACHER_MODEL, provider=PROVIDER, max_tokens=2048, temperature=0.3)
    done = {r["bug_id"] for r in load_jsonl(TCACHE)} if TCACHE.exists() else set()
    todo = [(s_, c) for s_ in ("train", "val") for c in raw[s_] if c["bug_id"] not in done]
    if SMOKE:
        todo = todo[:30]
    t0, errors = time.time(), 0
    print(f"{len(done)} already written, {len(todo)} to go")
    with TCACHE.open("a") as f:
        for i, (split, c) in enumerate(todo, 1):
            prompt = TEACHER_PROMPT.format(task=c["task_en"], code=c["code"], circuit_text=c["circuit_text"],
                                           compile_output=c["compile_output"], sim_report=c["sim_report"],
                                           category=c["category"], true_cause=c["true_cause"], fix=c["fix"])
            try:
                d = parse_json(teacher.generate([{"role": "user", "content": prompt}]))
                assert all(k in d for k in ("question_en", "question_ar", "hint_en", "hint_ar"))
                f.write(json.dumps({"bug_id": c["bug_id"], "split": split, "teacher": TEACHER_MODEL, **d}, ensure_ascii=False) + "\\n"); f.flush()
            except Exception as e:
                errors += 1
            el = time.time() - t0
            print(f"[{i}/{len(todo)}] {c['bug_id']} | {el / i:.1f}s/item, ~{el / i * (len(todo) - i) / 60:.0f} min left, errors={errors}", flush=True)
            time.sleep(PAUSE)
if TCACHE.exists():
    T = pd.DataFrame(load_jsonl(TCACHE))
    T.sample(min(len(T), 40), random_state=0).to_csv("data/teacher_review_sample.csv", index=False, encoding="utf-8-sig")
    print(len(T), "teacher items; review sample written to data/teacher_review_sample.csv")
'''),
    md("## 4 · Build SFT datasets (SFT-A and SFT-C)"),
    code('''
def build_sft(split, condition):
    th = {r["bug_id"]: r for r in load_jsonl(TCACHE)} if TCACHE.exists() else {}
    rows = []
    for c in raw[split]:
        t = th.get(c["bug_id"])
        if not t:
            continue
        for lang in ("en", "ar"):
            cc = dict(c, lang=lang, question=t[f"question_{lang}"], task=c[f"task_{lang}"])
            rows.append({"messages": messages(cc, condition) + [{"role": "assistant", "content": t[f"hint_{lang}"]}]})
    return rows

sft = {cond: {s: build_sft(s, cond) for s in ("train", "val")} for cond in ("A", "C")}
for cond in sft:
    print(f"SFT-{cond}:", {s: len(v) for s, v in sft[cond].items()})
'''),
    md('''
## 5 · QLoRA training (Transformers + PEFT, loss on assistant tokens only)

Qwen3.5 is a hybrid model: Gated DeltaNet and gated-attention layers, plus a vision encoder. Rather than hand-writing layer names, `lora_target_regex` adapts **every linear layer of the language model** and leaves the vision tower and output head frozen. It prints the layer names it found. Training prompts use the chat template with **thinking off**, matching inference.

**First run a smoke test** (`SMOKE = True`: 20 steps on a handful of examples) to confirm that 4-bit loading and LoRA work on the hybrid layers before the full schedule.
'''),
    code('''
import torch, math
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from atsim.models import load_base, chat_text, lora_target_regex

HP = dict(r=16, alpha=32, dropout=0.05, lr=2e-4, epochs=3, batch=BATCH, grad_accum=ACCUM, max_len=2048)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token

def encode(ex):
    prompt = chat_text(tok, ex["messages"][:-1], add_generation_prompt=True, enable_thinking=False)
    full = prompt + ex["messages"][-1]["content"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"][: HP["max_len"]]
    labels = [-100] * len(p_ids) + ids[len(p_ids):]
    return {"input_ids": ids, "labels": labels[: len(ids)]}

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda x, v: x + [v] * (n - len(x))
    return {"input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])}

def train_adapter(train_rows, val_rows, out_dir, seed):
    set_seed(seed)
    _, model = load_base(BASE, load_in_4bit=True, for_training=True)
    model = prepare_model_for_kbit_training(model)
    target, leaves = lora_target_regex(model)
    print("LoRA on language-model layers:", leaves)
    model = get_peft_model(model, LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"],
                                             task_type="CAUSAL_LM", target_modules=target))
    model.print_trainable_parameters()
    if SMOKE:
        train_rows, val_rows = train_rows[:16], val_rows[:4]
    args = TrainingArguments(output_dir=out_dir, per_device_train_batch_size=HP["batch"], gradient_accumulation_steps=HP["grad_accum"],
                             per_device_eval_batch_size=HP["batch"], learning_rate=HP["lr"], num_train_epochs=HP["epochs"],
                             max_steps=20 if SMOKE else -1, lr_scheduler_type="cosine", warmup_ratio=0.05, gradient_checkpointing=True,
                             logging_steps=5, eval_strategy="no" if SMOKE else "epoch", save_strategy="no" if SMOKE else "epoch",
                             save_total_limit=2, load_best_model_at_end=not SMOKE, metric_for_best_model="eval_loss",
                             report_to="none", seed=seed, bf16=BF16, fp16=not BF16, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, data_collator=collate,
                      train_dataset=[encode(r) for r in train_rows], eval_dataset=[encode(r) for r in val_rows])
    last = get_last_checkpoint(out_dir) if os.path.isdir(out_dir) else None
    if last:
        print("resuming from", last)  # a disconnected run continues from its last saved epoch
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    print(f"trained in {(time.time() - t0) / 60:.1f} min")
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    log = pd.DataFrame(trainer.state.log_history); log.to_csv(f"{out_dir}/log_history.csv", index=False)
    del model, trainer; torch.cuda.empty_cache()
    return log
'''),
    code('''
import time
RUN_TRAIN = True
def adapter_dir(cond, seed):        # smoke adapters are kept apart from the real ones
    return f"adapters/{'smoke_' if SMOKE else ''}sft{cond}_seed{seed}"

if RUN_TRAIN:
    for cond in ("A", "C"):
        for seed in SEEDS:
            out = adapter_dir(cond, seed)
            if Path(out, "adapter_config.json").exists():
                continue
            log = train_adapter(sft[cond]["train"], sft[cond]["val"], out, seed)
            losses = log.loss.dropna()
            print(f"SFT-{cond} seed {seed}: training loss {losses.iloc[0]:.3f} -> {losses.iloc[-1]:.3f}"
                  + ("" if SMOKE else f", best eval loss {log.eval_loss.min():.3f}"))
'''),
    md('''
## 6 · Evaluate adapters on the held-out test projects

The fine-tuned models go through exactly the same pipeline as the baseline:
- generate under conditions A/B/C, on pilot cases from **test projects only**
- score with notebook 03

The test cases are the hand-written pilot bugs of the held-out project(s). This also checks transfer from automatically generated training bugs to authentic novice bugs.
'''),
    code('''
RUN_EVAL = True
# smoke runs write to their own file, so notebook 03 never scores smoke adapters as real results
EVAL_OUT = "results/generations_smoke.jsonl" if SMOKE else "results/generations.jsonl"
if RUN_EVAL:
    from atsim.models import HFModel
    from atsim.experiment import run_generations
    test_cases = [c for c in load_jsonl("data/pilot_cases.jsonl") if c["project_id"] in SPLIT["test"]]
    for cond in ("A", "C"):
        for seed in SEEDS:
            m = HFModel(BASE, load_in_4bit=True, adapter=adapter_dir(cond, seed))
            run_generations(m, test_cases, ["A", "B", "C"], EVAL_OUT)
            del m; torch.cuda.empty_cache()
    base = HFModel(BASE, load_in_4bit=True)   # same quantization as adapters, for a fair comparison
    run_generations(base, test_cases, ["A", "B", "C"], EVAL_OUT)
    print("wrote", EVAL_OUT)
'''),
], gpu=True)

OUT.mkdir(exist_ok=True)
for name, book in [("01_dataset_and_simulator.ipynb", nb01), ("02_pilot_generation.ipynb", nb02),
                   ("03_evaluation_and_statistics.ipynb", nb03), ("04_finetune_qlora.ipynb", nb04)]:
    (OUT / name).write_text(json.dumps(book, indent=1, ensure_ascii=False))
    print("wrote", OUT / name)

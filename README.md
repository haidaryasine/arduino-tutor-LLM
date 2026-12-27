# Arduino AI Tutor — thesis research package

**Thesis:** *Grounding Small Language Models in Simulator State for Arabic/English Hint Generation in Arduino Programming Education*
Haidar A. Yasine · MEng AI & ML, American University of Beirut · Advisor: Dr. Mariette Awad

This package turns the tutor idea into controlled experiments. It contains:
- a bilingual bug benchmark
- a co-simulator that grounds the tutor
- notebooks that measure whether grounding and fine-tuning make a small model a better tutor

## Quick start (Google Colab)

1. From a clone of this repository, build the zip that the notebooks expect:
   ```bash
   git archive --prefix=arduino-tutor-thesis/ -o ../arduino-tutor-thesis.zip HEAD
   ```
   Upload `arduino-tutor-thesis.zip` to the **top of My Drive**. The first cell of every notebook mounts Drive and works in `MyDrive/arduino-tutor-thesis`, so results survive disconnects. Uploading a newer zip later refreshes only the code; `data/` and `results/` are never overwritten.
2. In Colab, add your Google AI Studio key under **Secrets** (key icon) as `GEMINI_API_KEY` and allow notebook access. Never type the key into a notebook: it would be committed with the file.
3. Run the notebooks:
   - `01_dataset_and_simulator` needs a CPU only.
   - `02_pilot_generation` needs a GPU (L4 recommended on Colab Pro, T4 on free).
   - `03_evaluation_and_statistics` needs a CPU; the judge uses the API.
   - `04_finetune_qlora` needs a GPU. It is set to the full experiment (`SMOKE = False`); on a new GPU, set `SMOKE = True` first for a quick check. Batch size adapts to the GPU automatically, and an interrupted training run resumes from its last saved epoch.

**Running locally:** you need Python 3.10+ and `g++`, which comes with Linux and macOS (`xcode-select --install`). On Windows use WSL or MinGW-w64. Install the dependencies with `pip install -r requirements.txt`.

## What is where

| Path | Contents |
|---|---|
| `data/projects/` | 6 reference projects: `sketch.ino`, `circuit.json` (PCEval-style netlist), `project.json` (AR/EN task, scenario, behaviour tests) |
| `data/bugs.json` | 27 authored bugs: code/circuit patch, AR/EN learner question, true cause, fix, AR/EN reference hint |
| `data/pilot_cases.jsonl` | 54 pilot cases (27 bugs × 2 languages), with compiler output and simulator report precomputed |
| `atsim/circuit.py` | netlist, wiring checks (LED polarity, resistors, pin conflicts, pull resistors, dividers), input stimulus |
| `atsim/mock/` | host-side Arduino Uno API, run in virtual time |
| `atsim/runtime.py` | compile (Arduino defaults, warnings off) and run |
| `atsim/analyze.py` | trace → observations, behaviour tests, simulator report (condition C) |
| `atsim/mutate.py` | 16 bug-injection operators with simulator verification (training data) |
| `atsim/models.py` | model loading (Qwen3.5 multimodal or text-only), thinking off, LoRA target discovery, API back-end |
| `atsim/prompts.py` | tutor system prompt, conditions A/B/C, judge rubric, simulated-student and teacher prompts |
| `atsim/evaluate.py` | heuristics, LLM judge, fix check, annotation sheet, McNemar, Wilcoxon, Holm, bootstrap, κ |
| `results/` | pilot outputs: 162 generated hints, LLM-judge scores, blank rating sheets, tables and figure |
| `docs/annotation_guide.md` | instructions for the two human raters |
| `tools/build_notebooks.py` | regenerates the notebooks |

## Status

- **Done:** simulator, pilot benchmark, and the grounding pilot (Qwen3.5-4B, 54 cases × 3 prompt conditions, graded by an LLM judge).
- **Not done:** human ratings, and fine-tuning. No fine-tuning results are included. The judge has not yet been validated against human raters, so the pilot results are preliminary.

## Using the simulator directly

```python
from atsim.dataset import load_projects
from atsim.analyze import simulate, report
p = load_projects()["p2_button_led"]
code = p["code"].replace("==", "=", 1)          # inject a bug
res = simulate(code, p["circuit"], p)
print(report(res, p["circuit"]))                 # what the tutor sees in condition C
```

## Adding projects

To add a project, create a folder in `data/projects/` with the three files. The behaviour test types are:
- `blink`
- `follow` (LED follows button)
- `tone_follow`
- `sequence`
- `pwm_follow`
- `threshold`
- `serial`

The reference project must pass all its tests (notebook 01 checks this). Supported components:
- Arduino Uno
- LED
- Resistor
- Button
- Potentiometer
- Photoresistor
- Buzzer

## Known simplifications

- The host `int` is 32-bit; on the AVR it is 16-bit, so 16-bit overflow bugs are not reproduced.
- No interrupts, timers or third-party libraries.
- A floating input is modelled as a random level that changes every 40–640 ms.

Cross-check a sample of cases on Wokwi or real hardware, and report the agreement in the thesis.

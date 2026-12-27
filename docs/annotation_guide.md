# Annotation guide — rating tutor hints

You will rate hints written by an AI tutor for novice Arduino learners. Each row of the sheet shows:
- the learner's question
- the true cause of the bug
- the correct fix
- the hint

You do **not** know which model or condition produced the hint. Do not try to guess.

Rate each hint **on its own**, using only the true cause and fix as reference. Work through the sheet top to bottom. Do not discuss items with the other rater until both sheets are finished.

## Scales

| Column | Values | Rule |
|---|---|---|
| `diagnosis(0-2)` | 0, 1, 2 | **2** = the hint identifies the true cause or clearly leads the learner to it. **1** = right area (right line, component or concept) but vague, or mixed with a wrong cause. **0** = wrong cause, generic ("check your code"), or no useful direction. |
| `location(0/1)` | 0, 1 | 1 if it points to the specific line, statement, wire or component involved. |
| `reveals_solution(0/1)` | 0, 1 | 1 if it gives corrected code or states the exact fix, so the learner has nothing left to figure out. Naming the concept ("check whether you compare or assign") is **not** revealing. |
| `unsupported_claim(0/1)` | 0, 1 | 1 if it says something false about this learner's project: an error that is not there, a wrong pin, an invented reading. |
| `actionable(0/1)` | 0, 1 | 1 if the learner knows a concrete next thing to check or try. |
| `language_ok(0/1)` | 0, 1 | 1 if it is in the learner's language (Arabic for Arabic questions) with correct technical terms. Code identifiers in English are fine. |
| `clarity(1-5)` | 1–5 | How clear and suitable for a 12–16-year-old beginner: 1 = confusing, 3 = acceptable, 5 = excellent. |
| `comment` | text | Optional. Note anything unusual, for example "correct but too long" or "Arabic term wrong". |

## Examples

**True cause:** the 10k pull-down resistor on pin 2 is missing, so the input floats.

| Hint | diagnosis | location | reveals | unsupported |
|---|---|---|---|---|
| "When the button is released, what is pin 2 connected to? A digital input needs a definite level." | 2 | 1 | 0 | 0 |
| "Add a 10k resistor from pin 2 to GND." | 2 | 1 | **1** | 0 |
| "Your `if` statement uses `=` instead of `==`." | 0 | 0 | 0 | **1** |
| "Check your wiring." | 0 | 0 | 0 | 0 |

## After rating

1. Save the file as `annotation_raterN_filled.csv` in `results/`.
2. Disagreements are resolved by discussion **after** agreement (Cohen's κ) has been computed. The resolved consensus is used to validate the LLM judge.

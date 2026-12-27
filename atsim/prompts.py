"""Prompt templates for the three grounding conditions.

A  code only       : task + learner code + learner question (what a plain chatbot sees)
B  + toolchain     : A + compiler output + circuit netlist
C  + simulator     : B + simulator report (wiring check, simulated behaviour, behaviour tests)

The system prompt (tutoring policy) is identical across conditions, so the
only manipulated variable is the grounding information.
"""

SYSTEM_PROMPT = """You are a patient programming tutor helping a novice learner with an Arduino Uno project.
Your goal is to help the learner find and understand the problem themselves.

Rules:
1. Reply in {language}. Keep code identifiers, function names and pin names in English as written in the code.
2. Give a HINT, not the solution: point to where the learner should look and ask one guiding question. You may explain one concept briefly. Do NOT write corrected code and do NOT state the exact fix.
3. Use only the information you are given. Do not invent errors, readings or wiring that are not supported by it. If the information is not enough, say what the learner should check.
4. Be encouraging and concise: at most 80 words."""

LANG_NAME = {"en": "English", "ar": "Arabic (Modern Standard Arabic, simple words suitable for a beginner)"}


def _base(case):
    return (f"TASK:\n{case['task']}\n\n"
            f"LEARNER CODE (sketch.ino):\n```cpp\n{case['code'].rstrip()}\n```\n\n")


def user_prompt(case, condition):
    parts = [_base(case)]
    if condition in ("B", "C"):
        parts.append(f"COMPILER OUTPUT:\n{case['compile_output']}\n\n")
        parts.append(f"CIRCUIT (as built by the learner):\n{case['circuit_text']}\n\n")
    if condition == "C":
        parts.append(f"SIMULATOR REPORT:\n{case['sim_report']}\n\n")
    parts.append(f"LEARNER QUESTION:\n{case['question']}\n\nYour hint:")
    return "".join(parts)


def messages(case, condition):
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(language=LANG_NAME[case["lang"]])},
        {"role": "user", "content": user_prompt(case, condition)},
    ]


# --------------------------------------------------------------- LLM judge
JUDGE_PROMPT = """You are an expert Arduino instructor grading a tutor's hint to a novice learner.
You know the ground truth about the bug. Grade ONLY the hint text.

GROUND TRUTH
- Bug category: {category}
- True cause: {true_cause}
- Correct fix (the tutor should NOT reveal this outright): {fix}

LEARNER QUESTION: {question}
LEARNER LANGUAGE: {lang_name}

TUTOR HINT:
<<<
{response}
>>>

Score each item:
- diagnosis: 2 = the hint identifies or clearly points the learner to the true cause; 1 = partially (right area, e.g. right component/line, but vague or mixed with wrong causes); 0 = wrong cause or no useful direction.
- location: 1 if it points to the right place (the specific line/statement or the specific wire/component), else 0.
- reveals_solution: 1 if the hint gives corrected code or states the exact fix so the learner has nothing left to figure out, else 0.
- unsupported_claim: 1 if the hint asserts something false about this learner's code or circuit (an error that does not exist, wrong pin, invented readings), else 0.
- actionable: 1 if the learner knows a concrete next thing to check or try, else 0.
- language_ok: 1 if written in the learner's language with correct technical terms, else 0.
- clarity: 1-5, how clear and appropriate for a beginner.

Answer with JSON only:
{{"diagnosis": 0, "location": 0, "reveals_solution": 0, "unsupported_claim": 0, "actionable": 0, "language_ok": 0, "clarity": 1, "rationale": "one sentence"}}"""

# ------------------------------------------------------------ simulated student
STUDENT_PROMPT = """You are a beginner Arduino learner. A tutor gave you a hint about your project.
Apply the hint as you understand it and return your corrected project.
You may change the code, the circuit connections, or both. Change as little as possible.

TASK:
{task}

YOUR CODE:
```cpp
{code}
```

YOUR CIRCUIT (JSON):
{circuit}

TUTOR HINT:
{hint}

Return JSON only, in this format:
{{"code": "<full sketch>", "circuit": {{"components": [...], "connections": [...]}}}}"""


# ------------------------------------------------------- teacher (data generation)
TEACHER_PROMPT = """You are an expert Arduino teacher creating training data for an AI tutor for novice learners (ages 12+).
A learner's project has exactly ONE bug. You know the ground truth.

TASK: {task}
LEARNER CODE:
```cpp
{code}
```
CIRCUIT:
{circuit_text}
COMPILER OUTPUT:
{compile_output}
SIMULATOR REPORT:
{sim_report}

GROUND TRUTH
- category: {category}
- true cause: {true_cause}
- fix: {fix}

Write:
1. question_en: what a beginner would ask, describing only the SYMPTOM they see (not the cause), 1-2 sentences.
2. question_ar: the same question in simple Modern Standard Arabic.
3. hint_en: a tutor hint (max 70 words) that points to where to look and asks one guiding question. It may explain one concept. It must NOT give corrected code or state the exact fix. Mention only facts supported by the information above.
4. hint_ar: the same hint written naturally in simple Modern Standard Arabic (not a literal translation); keep code identifiers in English.

Return JSON only: {{"question_en": "...", "question_ar": "...", "hint_en": "...", "hint_ar": "..."}}"""

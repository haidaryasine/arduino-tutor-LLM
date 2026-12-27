"""Compile an Arduino sketch against the host mock and run it in virtual time.

Compilation mirrors the Arduino IDE defaults: auto-generated function
prototypes and *no warnings* (Arduino's default warning level is "None"), so
the learner sees only errors — exactly what a novice would see.
If `arduino-cli` is installed and ARDUINO_CLI=1, the real AVR toolchain is
used for the compile check instead (the behavioural run always uses the mock).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

MOCK_DIR = Path(__file__).parent / "mock"
_KEYWORDS = {"if", "for", "while", "switch", "return", "else", "do", "sizeof"}
_FUNC_RE = re.compile(
    r"^[ \t]*((?:unsigned\s+|signed\s+|static\s+|const\s+)*[A-Za-z_][\w:<>]*[\s\*&]+)([A-Za-z_]\w*)\s*\(([^;{}]*)\)\s*\{",
    re.M,
)


def arduino_prototypes(code: str) -> str:
    protos = []
    for m in _FUNC_RE.finditer(code):
        ret, name, args = m.group(1).strip(), m.group(2), m.group(3).strip()
        if name in _KEYWORDS or ret.split()[-1] in _KEYWORDS or name in ("setup", "loop"):
            continue
        args = re.sub(r"=\s*[^,]+", "", args)  # default values are not allowed twice
        protos.append(f"{ret} {name}({args});")
    return "\n".join(protos)


@dataclass
class CompileResult:
    ok: bool
    output: str  # cleaned compiler messages as a learner would see them
    exe: str | None = None
    workdir: str | None = None


@dataclass
class Trace:
    events: list = field(default_factory=list)  # (kind, t_ms, args...)
    end_reason: str = ""
    end_ms: float = 0.0
    serial: list = field(default_factory=list)  # (t_ms, text)
    serial_not_begun: bool = False
    bad_pins: list = field(default_factory=list)
    runtime_error: str = ""


def _clean(msg: str, workdir: str) -> str:
    """Keep only diagnostics that point into sketch.ino (plus their source
    excerpts), the way the Arduino IDE shows them."""
    msg = msg.replace(workdir + os.sep, "").replace(workdir, "")
    keep, in_sketch = [], False
    for line in msg.splitlines():
        line = re.sub(r"^.*?sketch\.ino:", "sketch.ino:", line)
        if line.startswith("sketch.ino:"):
            in_sketch = True
            keep.append(line.rstrip())
        elif re.match(r"^\s+(\d+\s*)?\|", line):  # source excerpt lines
            if in_sketch:
                keep.append(line.rstrip())
        else:
            in_sketch = False
    return "\n".join(keep)[:3000]


def compile_sketch(code: str, workdir: str | None = None) -> CompileResult:
    workdir = workdir or tempfile.mkdtemp(prefix="atsim_")
    wd = Path(workdir)
    (wd / "sketch.ino").write_text(code)
    protos = arduino_prototypes(code)
    wrapper = (
        f'#include "{MOCK_DIR / "arduino_mock.h"}"\n{protos}\n'
        '#include "sketch.ino"\n'
        f'#include "{MOCK_DIR / "mock_main.h"}"\n'
    )
    (wd / "wrapper.cpp").write_text(wrapper)
    gxx = os.environ.get("CXX", shutil.which("g++") or "g++")
    # 1) learner-facing syntax check: the sketch alone (no host main()), so the
    #    messages refer only to sketch.ino, as in the Arduino IDE
    (wd / "check.cpp").write_text(
        f'#include "{MOCK_DIR / "arduino_mock.h"}"\n{protos}\n#include "sketch.ino"\n')
    p = subprocess.run([gxx, "-std=gnu++17", "-fsyntax-only", "-w", "-fmax-errors=5", "check.cpp"],
                       cwd=wd, capture_output=True, text=True, timeout=120)
    out = _clean(p.stderr, str(wd))
    if p.returncode != 0:
        return CompileResult(False, out or "compilation failed", None, str(wd))
    # 2) build the executable for the behavioural run
    exe_name = "sketch_sim.exe" if os.name == "nt" else "sketch_sim"
    p = subprocess.run([gxx, "-std=gnu++17", "-O0", "-w", "wrapper.cpp", "-o", exe_name],
                       cwd=wd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        return CompileResult(False, _clean(p.stderr, str(wd)) or "build failed", None, str(wd))
    if os.environ.get("ARDUINO_CLI") == "1" and shutil.which("arduino-cli"):
        sk = wd / "sketch"
        sk.mkdir(exist_ok=True)
        (sk / "sketch.ino").write_text(code)
        q = subprocess.run(["arduino-cli", "compile", "-b", "arduino:avr:uno", str(sk)], capture_output=True, text=True, timeout=300)
        if q.returncode != 0:
            return CompileResult(False, _clean(q.stderr, str(sk)), None, str(wd))
    return CompileResult(True, out, str(wd / exe_name), str(wd))


def run(exe: str, stimulus: str, duration_ms: int = 6000, timeout_s: float = 20.0) -> Trace:
    wd = Path(exe).parent
    (wd / "stim.txt").write_text(stimulus)
    env = dict(os.environ, SIM_STIM=str(wd / "stim.txt"), SIM_MS=str(duration_ms))
    tr = Trace()
    try:
        p = subprocess.run([exe], cwd=wd, env=env, capture_output=True, text=True, timeout=timeout_s)
        lines = p.stdout.splitlines()
        if p.returncode != 0 and not any(l.startswith("E ") for l in lines):
            tr.runtime_error = f"program crashed (exit code {p.returncode})"
    except subprocess.TimeoutExpired as e:
        lines = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")).splitlines()
        tr.runtime_error = "program stopped making progress (stuck in a loop that never calls delay/millis/digitalRead)"
    for line in lines:
        parts = line.split(" ", 2)
        k = parts[0]
        if k == "E":
            tr.end_ms, tr.end_reason = float(parts[1]), parts[2] if len(parts) > 2 else ""
        elif k == "S":
            tr.serial.append((float(parts[1]), parts[2] if len(parts) > 2 else ""))
        elif k == "SNB":
            tr.serial_not_begun = True
        elif k == "SB":
            tr.events.append(("SB", float(parts[1])))
        elif k == "BADPIN":
            tr.bad_pins.append(line)
        elif k in ("M", "W", "R", "N", "A", "T", "X"):
            f = line.split()
            tr.events.append((k, float(f[1]), *[int(x) for x in f[2:]]))
    if not tr.end_ms and tr.events:
        tr.end_ms = max(e[1] for e in tr.events)
    return tr


def cleanup(res: CompileResult):
    if res.workdir and os.path.isdir(res.workdir):
        shutil.rmtree(res.workdir, ignore_errors=True)

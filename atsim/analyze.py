"""Interpret a simulation trace against the circuit: component timelines,
observations, behaviour tests, and the simulator report used in condition C.

The report states *observations* (what happened, which facts are true about
the wiring), never fixes — the tutor model must still reason from them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .circuit import PWM_PINS, Circuit, pin_label
from .runtime import Trace, cleanup, compile_sketch, run

VISIBLE_MS = 20.0  # pulses shorter than this are not visible to the eye
MODE_NAME = {0: "INPUT", 1: "OUTPUT", 2: "INPUT_PULLUP"}


# ----------------------------------------------------------------- timelines
def pin_brightness_timeline(trace: Trace, pin: int, end_ms: float):
    """Piecewise-constant brightness (0..1) an LED on `pin` would show.
    Returns list of (t_start, t_end, level, note)."""
    mode, level, note = 0, 0.0, ""
    segs, t0 = [], 0.0
    written_high = False
    for ev in trace.events:
        k, t = ev[0], ev[1]
        if len(ev) < 3 or ev[2] != pin or k not in ("M", "W", "A"):
            continue
        if k == "M":
            new_mode = ev[3]
        else:
            new_mode = mode if k == "W" else 1
        if k == "W":
            written_high = bool(ev[3])
        new_level, new_note = level, note
        if k == "A":
            eff, req = ev[3], ev[4]
            new_level = eff / 255.0
            new_note = "pwm" if pin in PWM_PINS else "nonpwm"
            if pin in PWM_PINS and req > 255:
                new_note = "wrapped"
        elif new_mode == 1:
            new_level, new_note = (1.0 if written_high else 0.0), ""
        else:
            new_level, new_note = (0.03 if written_high else 0.0), ("pullup_only" if written_high else "")
        mode = new_mode
        if (new_level, new_note) != (level, note):
            if t > t0:
                segs.append((t0, t, level, note))
            t0, level, note = t, new_level, new_note
    segs.append((t0, end_ms, level, note))
    return [s for s in segs if s[1] > s[0]]


def level_at(segs, t):
    for a, b, lv, _ in segs:
        if a <= t < b:
            return lv
    return segs[-1][2] if segs else 0.0


def tone_timeline(trace: Trace, pin: int, end_ms: float):
    segs, on, t0, freq = [], False, 0.0, 0
    for ev in trace.events:
        if ev[0] not in ("T", "X") or ev[2] != pin:
            continue
        t = ev[1]
        if ev[0] == "T":
            if not on:
                segs.append((t0, t, 0))
                t0, on = t, True
            freq = ev[3]
            if ev[4]:  # tone with duration
                segs.append((t0, t + ev[4], freq))
                t0, on = t + ev[4], False
        else:
            if on:
                segs.append((t0, t, freq))
                t0, on = t, False
    segs.append((t0, end_ms, freq if on else 0))
    return [s for s in segs if s[1] > s[0]]


def fmt_s(ms):
    return f"{ms / 1000:.2f}s"


def describe_segments(segs, end_ms, on_thr=0.5):
    """Summarise an on/off timeline in plain words."""
    on = [(a, b) for a, b, lv, _ in segs if lv >= on_thr]
    off = [(a, b) for a, b, lv, _ in segs if lv < on_thr]
    on_ms = sum(b - a for a, b in on)
    if not on:
        return "never ON"
    if not off or on_ms >= end_ms - 1e-6:
        return "ON the whole time (never turned off)"
    vis_off = [x for x in off if x[1] - x[0] >= VISIBLE_MS]
    vis_on = [x for x in on if x[1] - x[0] >= VISIBLE_MS]
    if not vis_off and not vis_on:
        return (f"switches ON/OFF {len(on)} times, faster than the eye can see (every ON and OFF period is shorter than "
                f"{VISIBLE_MS:.0f} ms), so it looks dimly lit, ON {100 * on_ms / end_ms:.0f}% of the time")
    if not vis_off:
        return (f"switches ON/OFF {len(off)} times, but every OFF period is shorter than {VISIBLE_MS:.0f} ms, "
                f"so it looks continuously ON (ON {100 * on_ms / end_ms:.1f}% of the time)")
    if not vis_on:
        return (f"switches ON/OFF {len(on)} times, but every ON period is shorter than {VISIBLE_MS:.0f} ms, "
                "so it looks OFF or very dim")
    if len(on) > 8:
        durs = sorted(b - a for a, b in on)
        offs = sorted(b - a for a, b in off)
        return (f"blinks: {len(on)} ON periods, typical ON {durs[len(durs) // 2]:.0f} ms, "
                f"typical OFF {offs[len(offs) // 2]:.0f} ms")
    parts = ", ".join(f"{fmt_s(a)}–{fmt_s(b)}" for a, b in on[:6])
    return f"ON during {parts}" + (" ..." if len(on) > 6 else "")


# ---------------------------------------------------------------- simulation
@dataclass
class SimResult:
    compiled: bool
    compile_output: str
    findings: list = field(default_factory=list)
    trace: Trace | None = None
    observations: list = field(default_factory=list)
    tests: list = field(default_factory=list)  # (name, passed, message)
    duration_ms: int = 0

    @property
    def all_pass(self):
        return self.compiled and all(t[1] for t in self.tests) and not any(f.severity in ("error", "warning") for f in self.findings)


def simulate(code: str, circuit_json: dict, project: dict, keep=False) -> SimResult:
    circ = Circuit.from_json(circuit_json)
    findings = circ.static_findings()
    comp = compile_sketch(code)
    res = SimResult(comp.ok, comp.output, findings)
    if not comp.ok:
        cleanup(comp)
        return res
    scen = project.get("scenario", {})
    dur = int(scen.get("duration_ms", 6000))
    res.duration_ms = dur
    tr = run(comp.exe, circ.stimulus(scen), dur)
    if not keep:
        cleanup(comp)
    res.trace = tr
    res.observations = observe(tr, circ, scen, dur)
    res.tests = run_tests(project.get("tests", []), tr, circ, scen, dur)
    return res


def observe(tr: Trace, circ: Circuit, scen: dict, dur: int):
    obs = []
    if tr.runtime_error:
        obs.append(tr.runtime_error)
    for b in tr.bad_pins:
        obs.append(f"invalid pin number used: {b}")
    modes = {}
    for ev in tr.events:
        if ev[0] == "M" and ev[2] not in modes:
            modes[ev[2]] = ev[3]
    if modes:
        obs.append("pinMode set by the program: " + ", ".join(f"{pin_label(p)}={MODE_NAME.get(m, m)}" for p, m in sorted(modes.items())))
    else:
        obs.append("the program never calls pinMode")
    written = sorted({ev[2] for ev in tr.events if ev[0] in ("W", "A", "T")})
    read = sorted({ev[2] for ev in tr.events if ev[0] in ("R", "N")})
    connected = circ.connected_pins()
    for p in written:
        if p not in connected:
            obs.append(f"the program drives {pin_label(p)}, but nothing in the circuit is connected to {pin_label(p)}")
    for p in read:
        if p not in connected:
            obs.append(f"the program reads {pin_label(p)}, but nothing in the circuit is connected to {pin_label(p)} (the input is floating, readings are random)")
    for p in written:
        if any(ev[0] == "W" and ev[2] == p and ev[3] == 1 for ev in tr.events) and modes.get(p, 0) != 1 \
                and not any(ev[0] in ("A", "T") and ev[2] == p for ev in tr.events):
            obs.append(f"{pin_label(p)} is written HIGH but was never set to OUTPUT, so it only enables the weak internal pull-up (an LED would be very dim)")
    # inputs as seen by the program
    for p, info in circ.digital_inputs().items():
        reads = [ev for ev in tr.events if ev[0] == "R" and ev[2] == p]
        if reads:
            presses = scen.get("buttons", {}).get(info["button"], [])
            changes = max(0, len(reads) - 1)
            spont = sum(1 for ev in reads[1:] if not _near_edge(presses, ev[1], 30))
            vals = sorted({ev[3] for ev in reads})
            msg = (f"button {info['button']} was pressed {len(presses)} times ("
                   + ", ".join(f"{fmt_s(a)}–{fmt_s(b)}" for a, b in presses) + f"); digitalRead({pin_label(p)}) ")
            if changes == 0:
                msg += f"always returned {'HIGH' if vals[0] else 'LOW'}"
            else:
                msg += f"changed value {changes} times"
                if spont:
                    msg += f", {spont} of them at moments when the button was not pressed or released (random changes)"
            obs.append(msg)
    for p in read:
        vals = [ev[3] for ev in tr.events if ev[0] == "N" and ev[2] == p]
        if vals:
            obs.append(f"analogRead({pin_label(p)}) returned values between {min(vals)} and {max(vals)}")
    # outputs
    leds = circ.led_paths()
    for lid, i in leds.items():
        name = lid + (f" ({i['color']})" if i["color"] else "")
        if i["status"] in ("reversed", "reversed_power", "open_cathode", "unconnected"):
            obs.append(f"{name}: stays dark the whole time (see wiring findings)")
            continue
        if i["status"] == "always_on":
            obs.append(f"{name}: ON the whole time (powered directly from 5V)")
            continue
        segs = pin_brightness_timeline(tr, i["pin"], dur)
        notes = {s[3] for s in segs}
        desc = describe_segments(segs, dur)
        if "pullup_only" in notes and not any(s[2] >= 0.5 for s in segs):
            desc = "only very dim (pin is HIGH but not OUTPUT)"
        elif notes & {"pwm", "wrapped", "nonpwm"}:
            step = 500 if dur <= 8000 else 1000
            samples = ", ".join(f"{t / 1000:g}s:{level_at(segs, t):.2f}" for t in range(250, dur, step))
            desc = f"set with analogWrite; brightness over time (fraction of full): {samples}"
            if "nonpwm" in notes:
                desc += f". {pin_label(i['pin'])} is not a PWM pin on the Uno, so analogWrite can only switch it fully ON or OFF"
            if "wrapped" in notes:
                desc += ". analogWrite received values above 255, which wrap around (e.g. 300 behaves like 44)"
        obs.append(f"{name} on {pin_label(i['pin'])}: {desc}")
    for bid, i in circ.buzzers().items():
        if i["pin"] is None:
            continue
        segs = tone_timeline(tr, i["pin"], dur)
        on = [(a, b, f) for a, b, f in segs if f]
        if not on:
            obs.append(f"{bid} on {pin_label(i['pin'])}: never sounds")
        else:
            obs.append(f"{bid} on {pin_label(i['pin'])}: sounds during " + ", ".join(f"{fmt_s(a)}–{fmt_s(b)} ({f} Hz)" for a, b, f in on[:6]))
    if tr.serial_not_begun:
        obs.append("Serial.print/println was called, but Serial.begin() was never called, so nothing appears in the Serial Monitor")
    elif tr.serial:
        sample = ", ".join(s for _, s in tr.serial[:8])
        obs.append(f"Serial Monitor shows {len(tr.serial)} line(s), first ones: {sample}")
    return obs


# ------------------------------------------------------------ behaviour tests
def _sample_times(dur, step=50):
    return [t for t in range(25, dur, step)]


def _in(intervals, t, guard=0):
    return any(a + guard <= t < b for a, b in intervals)


def _near_edge(intervals, t, guard):
    return any(abs(t - a) < guard or abs(t - b) < guard for a, b in intervals)


def run_tests(specs, tr: Trace, circ: Circuit, scen: dict, dur: int):
    out = []
    leds = circ.led_paths()

    def led_segs(lid):
        i = leds.get(lid)
        if not i or i["status"] not in ("ok", "always_on") or i["pin"] is None and i["status"] != "always_on":
            return [(0, dur, 0.0, "")]
        if i["status"] == "always_on":
            return [(0, dur, 1.0, "")]
        return pin_brightness_timeline(tr, i["pin"], dur)

    def visible_on(segs, t):
        """LED considered ON at t if, within a 40 ms window, it is ON >60% of the time."""
        win, on = 40.0, 0.0
        for a, b, lv, _ in segs:
            lo, hi = max(a, t - win / 2), min(b, t + win / 2)
            if hi > lo:
                on += (hi - lo) * lv
        return on / win > 0.6

    for s in specs:
        typ = s["type"]
        try:
            if typ == "blink":
                segs = led_segs(s["led"])
                on = [(a, b) for a, b, lv, _ in segs if lv >= 0.5 and b - a >= VISIBLE_MS]
                off = [(a, b) for a, b, lv, _ in segs if lv < 0.5 and b - a >= VISIBLE_MS]
                ok_on = [b - a for a, b in on if b < dur - 1]
                ok_off = [b - a for a, b in off if a > 1 and b < dur - 1]
                tol = s.get("tol", 0.2)
                good = (len(ok_on) >= 1 and len(ok_off) >= 1
                        and all(abs(d - s["on_ms"]) <= tol * s["on_ms"] for d in ok_on)
                        and all(abs(d - s["off_ms"]) <= tol * s["off_ms"] for d in ok_off))
                out.append((f"{s['led']} blinks {s['on_ms']} ms ON / {s['off_ms']} ms OFF", good,
                            "" if good else f"observed visible ON periods {[round(x) for x in ok_on][:5]} ms, OFF periods {[round(x) for x in ok_off][:5]} ms"))
            elif typ == "follow":
                segs = led_segs(s["led"])
                presses = scen.get("buttons", {}).get(s["button"], [])
                bad = [t for t in _sample_times(dur) if not _near_edge(presses, t, 120)
                       and visible_on(segs, t) != (_in(presses, t) != s.get("invert", False))]
                out.append((f"{s['led']} is ON exactly while {s['button']} is pressed", not bad,
                            "" if not bad else f"mismatch at {len(bad)} of {len(_sample_times(dur))} sample times, e.g. t={bad[0] / 1000:.2f}s"))
            elif typ == "tone_follow":
                bz = circ.buzzers().get(s["buzzer"], {})
                segs = tone_timeline(tr, bz["pin"], dur) if bz.get("pin") is not None else [(0, dur, 0)]
                presses = scen.get("buttons", {}).get(s["button"], [])
                bad = [t for t in _sample_times(dur) if not _near_edge(presses, t, 120)
                       and any(a <= t < b and bool(f) != _in(presses, t) for a, b, f in segs)]
                out.append((f"{s['buzzer']} sounds exactly while {s['button']} is pressed", not bad,
                            "" if not bad else f"mismatch at {len(bad)} sample times, e.g. t={bad[0] / 1000:.2f}s"))
            elif typ == "sequence":
                steps, period = s["steps"], sum(st[1] for st in s["steps"])
                bad = []
                for t in _sample_times(dur, 100):
                    ph, acc, expect = t % period, 0, None
                    for name, d in steps:
                        if acc <= ph < acc + d:
                            expect = name
                            if ph - acc < 150 or acc + d - ph < 150:
                                expect = None  # skip transition boundaries
                            break
                        acc += d
                    if expect is None:
                        continue
                    lit = {lid for lid in s["leds"] if visible_on(led_segs(lid), t)}
                    if lit != {expect}:
                        bad.append((t, expect, sorted(lit)))
                msg = "" if not bad else f"e.g. at t={bad[0][0] / 1000:.1f}s expected only {bad[0][1]} ON, observed ON: {bad[0][2] or 'none'}"
                out.append((f"lights follow the sequence {' -> '.join(f'{n} {d / 1000:g}s' for n, d in steps)}", not bad, msg))
            elif typ == "pwm_follow":
                segs = led_segs(s["led"])
                pots = scen.get("pots", {}).get(s["pot"], [])
                bad = []
                for k, (t, pos) in enumerate(pots):
                    t_next = pots[k + 1][0] if k + 1 < len(pots) else dur
                    tm = (t + t_next) / 2
                    lv = level_at(segs, tm)
                    if abs(lv - pos) > s.get("tol", 0.12):
                        bad.append((pos, round(lv, 2)))
                out.append((f"{s['led']} brightness follows {s['pot']} position", not bad,
                            "" if not bad else "knob position -> observed brightness: " + ", ".join(f"{p:.2f}->{l:.2f}" for p, l in bad)))
            elif typ == "threshold":
                segs = led_segs(s["led"])
                light = sorted(scen.get("light", {}).get(s["sensor"], []), key=lambda x: x[0])
                bad = []
                for t in _sample_times(dur, 100):
                    cur = None
                    for tt, v in light:
                        if tt <= t:
                            cur, since = v, tt
                    if cur is None or t - since < s.get("latency_ms", 400):
                        continue
                    if visible_on(segs, t) != (cur == s.get("on_when", "dark")):
                        bad.append((t, cur))
                out.append((f"{s['led']} is ON only when it is {s.get('on_when', 'dark')}", not bad,
                            "" if not bad else f"wrong at {len(bad)} sample times, e.g. t={bad[0][0] / 1000:.1f}s ({bad[0][1]})"))
            elif typ == "serial":
                ok = len(tr.serial) > 0
                out.append(("readings are printed to the Serial Monitor", ok, "" if ok else "nothing was printed"))
            else:
                out.append((typ, False, "unknown test type"))
        except Exception as e:  # a broken circuit should fail, not crash
            out.append((typ, False, f"test could not run: {e}"))
    return out


# ------------------------------------------------------------------ reports
def report(res: SimResult, circuit_json: dict, include_tests=True) -> str:
    """Text block for prompt condition C (everything the simulator knows)."""
    lines = ["WIRING CHECK:"]
    issues = [f for f in res.findings if f.severity in ("error", "warning")]
    infos = [f for f in res.findings if f.severity == "info"]
    lines += [f"- {f.text()}" for f in issues] or ["- no wiring errors found"]
    lines += [f"- {f.text()}" for f in infos]
    if not res.compiled:
        lines.append("SIMULATION: not run, because the sketch does not compile.")
        return "\n".join(lines)
    lines.append(f"SIMULATION ({res.duration_ms / 1000:g} s with scripted inputs):")
    lines += [f"- {o}" for o in res.observations]
    if include_tests:
        lines.append("BEHAVIOUR TESTS (expected behaviour from the task):")
        lines += [f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" — {msg}" if msg else "") for name, ok, msg in res.tests]
    return "\n".join(lines)

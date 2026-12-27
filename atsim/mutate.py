"""Rule-based bug injection (mutation operators) for building the larger
training / test sets. Each operator yields (code, circuit, label) variants;
`generate_mutants` keeps only mutants that the simulator shows to be broken,
so every label is simulator-verified.
"""
from __future__ import annotations

import copy
import random
import re

from .analyze import simulate
from .circuit import Circuit, pin_label


def _lines(code):
    return code.split("\n")


def _label(category, cause, fix, location="code"):
    return {"category": category, "true_cause": cause, "fix": fix, "fix_location": location}


# ------------------------------------------------------------- code operators
def op_drop_pinmode_output(code, circ):
    for i, l in enumerate(_lines(code)):
        m = re.match(r"\s*pinMode\((\w+),\s*OUTPUT\);", l)
        if m:
            ls = _lines(code); del ls[i]
            yield "\n".join(ls), circ, _label("logic", f"pinMode({m.group(1)}, OUTPUT) is missing, so the pin is never configured as an output.", f"Add pinMode({m.group(1)}, OUTPUT) in setup().")


def op_assign_in_condition(code, circ):
    for m in re.finditer(r"if \(([^()]*?)==([^()]*?)\)", code):
        new = code[:m.start()] + m.group(0).replace("==", "=", 1) + code[m.end():]
        yield new, circ, _label("logic", f"The condition '{m.group(0)}' was written with '=' (assignment) instead of '==' (comparison).", "Use '==' in the comparison.")


def op_flip_comparison(code, circ):
    for m in re.finditer(r"if \(([^()]*?)\s([<>])\s([^()]*?)\)", code):
        flipped = m.group(0).replace(f" {m.group(2)} ", " > " if m.group(2) == "<" else " < ", 1)
        yield code[:m.start()] + flipped + code[m.end():], circ, _label("logic", f"The comparison in '{flipped}' is reversed.", f"Use '{m.group(0)}'.")


def op_change_pin_constant(code, circ):
    for m in re.finditer(r"const int (\w+) = (A?)(\d+);", code):
        name, a, n = m.group(1), m.group(2), int(m.group(3))
        for new_n in ([n + 1, n - 1] if not a else [n + 1]):
            if new_n < 0 or (not a and new_n > 13) or (a and new_n > 5) or (not a and new_n < 2):
                continue
            new = code[:m.start()] + f"const int {name} = {a}{new_n};" + code[m.end():]
            yield new, circ, _label("pin_mismatch", f"The code sets {name} to {a}{new_n}, but the component is wired to {a}{n}.", f"Set {name} to {a}{n} (or move the wire).")


def op_drop_delay(code, circ):
    ls = _lines(code)
    for i, l in enumerate(ls):
        m = re.match(r"\s*delay\((\d+)\);", l)
        if m:
            new = ls[:i] + ls[i + 1:]
            yield "\n".join(new), circ, _label("timing", f"The delay({m.group(1)}) on line {i + 1} is missing, so that state lasts only microseconds.", f"Restore delay({m.group(1)}).")


def op_scale_delay(code, circ):
    for m in re.finditer(r"delay\((\d+)\)", code):
        n = int(m.group(1))
        for new_n, why in ((max(1, n // 1000), "far too short (delay() uses milliseconds)"), (n * 50, "far too long")):
            if new_n == n:
                continue
            new = code[:m.start()] + f"delay({new_n})" + code[m.end():]
            yield new, circ, _label("timing", f"delay({new_n}) is {why}; the intended value is delay({n}).", f"Use delay({n}).")


def op_drop_serial_begin(code, circ):
    m = re.search(r"\n\s*Serial\.begin\(\d+\);", code)
    if m and "Serial.print" in code:
        yield code[:m.start()] + code[m.end():], circ, _label("logic", "Serial.begin() is missing in setup(), so nothing is printed.", "Add Serial.begin(9600) in setup().")


def op_drop_semicolon(code, circ):
    ls = _lines(code)
    for i, l in enumerate(ls):
        if l.rstrip().endswith(");") and not l.strip().startswith("//"):
            new = ls.copy(); new[i] = l.rstrip()[:-1]
            yield "\n".join(new), circ, _label("compile", f"Missing semicolon at the end of line {i + 1}: '{l.strip()}'.", "Add ';' at the end of the statement.")


def op_wrong_case(code, circ):
    for fn in ("digitalWrite", "pinMode", "analogRead", "analogWrite", "digitalRead", "delay"):
        bad = fn.lower() if fn != fn.lower() else fn.capitalize()
        for m in re.finditer(re.escape(fn) + r"\(", code):
            new = code[:m.start()] + bad + code[m.start() + len(fn):]
            yield new, circ, _label("compile", f"'{bad}' is a misspelling of '{fn}' (C++ is case-sensitive).", f"Write {fn}.")
            break


def op_typo_constant(code, circ):
    for m in re.finditer(r"const int (\w+) =", code):
        name = m.group(1)
        uses = [u for u in re.finditer(r"\b" + name + r"\b", code) if u.start() != m.start(1)]
        if uses and len(name) > 3:
            u = uses[0]
            typo = name[:2] + name[3:]
            yield code[:u.start()] + typo + code[u.end():], circ, _label("compile", f"'{typo}' is not declared; it is a misspelling of the constant {name}.", f"Use {name}.")


def op_drop_closing_brace(code, circ):
    idx = code.rstrip().rfind("}")
    if idx > 0:
        yield code[:idx] + code[idx + 1:], circ, _label("compile", "The closing brace '}' of the last function is missing.", "Add the missing '}'.")


# ---------------------------------------------------------- circuit operators
def _replace_conn(circ, old, new):
    c = copy.deepcopy(circ)
    c["connections"] = [new if sorted(x) == sorted(old) else x for x in c["connections"]]
    return c


def op_reverse_led(code, circ):
    for comp in circ["components"]:
        if comp["type"].lower() != "led":
            continue
        lid = comp["id"]
        c = copy.deepcopy(circ)
        for conn in c["connections"]:
            for k in (0, 1):
                if conn[k] == f"{lid}.anode":
                    conn[k] = f"{lid}.cathode__"
                elif conn[k] == f"{lid}.cathode":
                    conn[k] = f"{lid}.anode"
            for k in (0, 1):
                conn[k] = conn[k].replace("cathode__", "cathode")
        yield code, c, _label("wiring", f"{lid} is inserted backwards (anode and cathode swapped).", f"Turn {lid} around.", "circuit")


def op_remove_led_resistor(code, circ):
    C = Circuit.from_json(circ)
    for lid, info in C.led_paths().items():
        if info["status"] != "ok" or not info["resistors"]:
            continue
        rid = info["resistors"][0]
        ends = [x for x in circ["connections"] if any(t.startswith(rid + ".") for t in x)]
        others = [t for x in ends for t in x if not t.startswith(rid + ".")]
        if len(others) != 2:
            continue
        c = copy.deepcopy(circ)
        c["connections"] = [x for x in c["connections"] if x not in ends] + [others]
        c["components"] = [x for x in c["components"] if x["id"] != rid]
        yield code, c, _label("wiring", f"{lid} has no current-limiting resistor ({rid} was removed).", f"Put a resistor (e.g. 220 ohm) in series with {lid}.", "circuit")


def op_move_wire(code, circ):
    ard = next(c["id"] for c in circ["components"] if c["type"].lower().startswith("arduino"))
    used = Circuit.from_json(circ).connected_pins()
    for conn in circ["connections"]:
        for k in (0, 1):
            m = re.fullmatch(ard + r"\.pin(\d+)", conn[k])
            if m:
                n = int(m.group(1))
                for nn in (n + 1, n - 1):
                    if 2 <= nn <= 13 and nn not in used:
                        new = list(conn); new[k] = f"{ard}.pin{nn}"
                        yield code, _replace_conn(circ, conn, new), _label(
                            "pin_mismatch", f"The wire for {conn[1 - k]} is on pin {nn}, but the code uses pin {n}.",
                            f"Move the wire to pin {n} (or change the code).", "circuit")
                        break


def op_remove_pull_resistor(code, circ):
    C = Circuit.from_json(circ)
    for p, info in C.digital_inputs().items():
        if info["pull"] in ("U", "D"):
            net = C.net(f"{C.arduino}.pin{p}")
            for r, a, b in C.resistors():
                if net in (a, b):
                    c = copy.deepcopy(circ)
                    c["connections"] = [x for x in c["connections"] if not any(t.startswith(r["id"] + ".") for t in x)]
                    c["components"] = [x for x in c["components"] if x["id"] != r["id"]]
                    kind = "pull-down" if info["pull"] == "D" else "pull-up"
                    yield code, c, _label("wiring", f"The {kind} resistor on {pin_label(p)} is missing, so the input floats.", f"Add the {kind} resistor.", "circuit")


def op_disconnect_gnd(code, circ):
    for conn in circ["connections"]:
        if any(t.endswith(".gnd") for t in conn):
            other = next(t for t in conn if not t.endswith(".gnd"))
            c = copy.deepcopy(circ)
            c["connections"] = [x for x in c["connections"] if x != conn]
            yield code, c, _label("wiring", f"{other} is not connected to GND.", f"Connect {other} to GND.", "circuit")


CODE_OPS = [op_drop_pinmode_output, op_assign_in_condition, op_flip_comparison, op_change_pin_constant,
            op_drop_delay, op_scale_delay, op_drop_serial_begin, op_drop_semicolon, op_wrong_case,
            op_typo_constant, op_drop_closing_brace]
CIRCUIT_OPS = [op_reverse_led, op_remove_led_resistor, op_move_wire, op_remove_pull_resistor, op_disconnect_gnd]


def generate_mutants(project, max_per_op=3, seed=0, verify=True):
    """All verified single-fault mutants of one project."""
    rng = random.Random(seed)
    out = []
    for op in CODE_OPS + CIRCUIT_OPS:
        variants = list(op(project["code"], project["circuit"]))
        rng.shuffle(variants)
        kept = 0
        for code, circ, label in variants:
            if kept >= max_per_op:
                break
            if code == project["code"] and circ == project["circuit"]:
                continue
            if verify:
                sim = simulate(code, circ, project)
                exposed = (not sim.compiled) or (not all(t[1] for t in sim.tests)) or any(
                    f.severity in ("error", "warning") for f in sim.findings)
                if not exposed:
                    continue  # equivalent mutant: the simulator cannot tell it apart
            out.append({"project_id": project["id"], "operator": op.__name__, "code": code, "circuit": circ, **label})
            kept += 1
    return out

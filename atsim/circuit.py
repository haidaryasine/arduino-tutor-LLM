"""Circuit model: netlist construction, static electrical checks and stimulus generation.

Circuits use a PCEval-style *logical* JSON format::

    {"components": [{"id": "led1", "type": "LED", "properties": {"color": "red"}}, ...],
     "connections": [["arduino1.pin8", "r1.pin1"], ["r1.pin2", "led1.anode"], ...]}

Supported component types and terminals
    Arduino Uno   pin0..pin13, a0..a5, 5v, 3.3v, gnd
    LED           anode, cathode
    Resistor      pin1, pin2           (properties.ohms)
    Button        pin1, pin2           (momentary push button, 2-terminal model)
    Potentiometer pin1, wiper, pin2    (properties.ohms)
    Photoresistor pin1, pin2           (LDR; bright ~1 kOhm, dark ~50 kOhm)
    Buzzer        pos, neg             (piezo)
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

ARDUINO_TYPES = {"arduino uno", "arduino"}
PWM_PINS = {3, 5, 6, 9, 10, 11}
LDR_OHMS = {"bright": 1_000.0, "dim": 10_000.0, "dark": 50_000.0}


def pin_label(p: int) -> str:
    return f"A{p - 14}" if p >= 14 else f"pin {p}"


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


@dataclass
class Finding:
    severity: str  # "error" (breaks behaviour) | "warning" (unsafe / bad practice) | "info"
    component: str
    message: str

    def text(self):
        return f"[{self.severity.upper()}] {self.component}: {self.message}"


@dataclass
class Circuit:
    components: list
    connections: list
    _uf: _UF = field(default_factory=_UF, repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_json(cls, data):
        if isinstance(data, str):
            data = json.loads(data)
        c = cls(copy.deepcopy(data["components"]), copy.deepcopy(data["connections"]))
        c._build()
        return c

    def to_json(self):
        return {"components": self.components, "connections": self.connections}

    def _build(self):
        self._uf = _UF()
        self.by_id = {c["id"]: c for c in self.components}
        self.arduino = next((c["id"] for c in self.components if c["type"].lower() in ARDUINO_TYPES), None)
        for a, b in self.connections:
            self._uf.union(self._norm(a), self._norm(b))
        # all GND pins (gnd, gnd1, gnd2...) are one net; same for 5V
        if self.arduino:
            gnds = [t for t in self._uf.p if t.startswith(self.arduino + ".gnd")]
            for g in gnds:
                self._uf.union(g, f"{self.arduino}.gnd")
            self._uf.find(f"{self.arduino}.gnd")
            self._uf.find(f"{self.arduino}.5v")

    def _norm(self, term: str) -> str:
        comp, _, t = term.partition(".")
        t = t.lower().strip().replace("pin_", "pin")
        if len(t) > 1 and t[0] == "d" and t[1:].isdigit():
            t = "pin" + t[1:]
        elif t.isdigit():
            t = "pin" + t
        return f"{comp}.{t}"

    # ------------------------------------------------------------- net helpers
    def net(self, term: str):
        return self._uf.find(self._norm(term))

    def term_connected(self, term: str) -> bool:
        t = self._norm(term)
        return any(self._norm(a) == t or self._norm(b) == t for a, b in self.connections)

    def net_members(self, net):
        return [t for t in list(self._uf.p) if self._uf.find(t) == net]

    def gnd(self):
        return self.net(f"{self.arduino}.gnd")

    def vcc(self):
        return self.net(f"{self.arduino}.5v")

    def arduino_pins_in(self, net):
        """Arduino signal pins (0..19) whose terminal lies in this net."""
        out = []
        for t in self.net_members(net):
            comp, _, name = t.partition(".")
            if comp != self.arduino:
                continue
            if name.startswith("pin") and name[3:].isdigit():
                out.append(int(name[3:]))
            elif name.startswith("a") and name[1:].isdigit():
                out.append(14 + int(name[1:]))
        return sorted(set(out))

    def net_kind(self, net):
        if not self.arduino:
            return None
        if net == self.gnd():
            return "GND"
        if net == self.vcc():
            return "5V"
        pins = self.arduino_pins_in(net)
        if pins:
            return ("PIN", pins)
        return None

    def comps(self, typ):
        return [c for c in self.components if c["type"].lower() == typ]

    def terms(self, cid, names):
        return [self.net(f"{cid}.{n}") for n in names]

    def resistors(self):
        out = []
        for r in self.comps("resistor"):
            a, b = self.terms(r["id"], ["pin1", "pin2"])
            if self.term_connected(f"{r['id']}.pin1") and self.term_connected(f"{r['id']}.pin2"):
                out.append((r, a, b))
        return out

    def _reach(self, net, want, allow_resistor=True):
        """Return (kind, resistors_used) if `net` reaches a net of kind in `want`
        directly or through exactly one resistor; else (None, None)."""
        k = self.net_kind(net)
        if k and (k if isinstance(k, str) else "PIN") in want:
            return k, []
        if allow_resistor:
            for r, a, b in self.resistors():
                other = b if a == net else a if b == net else None
                if other is None:
                    continue
                k2 = self.net_kind(other)
                if k2 and (k2 if isinstance(k2, str) else "PIN") in want:
                    return k2, [r["id"]]
        return None, None

    # ---------------------------------------------------------- component roles
    def led_paths(self):
        """For each LED: which Arduino pin drives it and whether the path is valid."""
        res = {}
        for led in self.comps("led"):
            lid = led["id"]
            an, ca = self.terms(lid, ["anode", "cathode"])
            a_ok = self.term_connected(f"{lid}.anode")
            c_ok = self.term_connected(f"{lid}.cathode")
            ak, ar = self._reach(an, {"PIN", "5V", "GND"}) if a_ok else (None, None)
            ck, cr = self._reach(ca, {"PIN", "5V", "GND"}) if c_ok else (None, None)
            info = {"id": lid, "color": led.get("properties", {}).get("color", ""), "pin": None,
                    "status": "ok", "resistors": (ar or []) + (cr or []), "always": None}
            if isinstance(ak, tuple) and ck == "GND":
                info["pin"] = ak[1][0]
            elif ak == "5V" and ck == "GND":
                info["status"] = "always_on"
            elif isinstance(ck, tuple) and ak == "GND":
                info["pin"] = ck[1][0]
                info["status"] = "reversed"
            elif ak == "GND" and ck == "5V":
                info["status"] = "reversed_power"
            elif isinstance(ak, tuple) and ck is None:
                info["pin"] = ak[1][0]
                info["status"] = "open_cathode"
            else:
                info["status"] = "unconnected"
            res[lid] = info
        return res

    def buzzers(self):
        res = {}
        for bz in self.comps("buzzer"):
            p, n = self.terms(bz["id"], ["pos", "neg"])
            pk, _ = self._reach(p, {"PIN", "5V", "GND"})
            nk, _ = self._reach(n, {"PIN", "5V", "GND"})
            info = {"id": bz["id"], "pin": None, "status": "ok"}
            if isinstance(pk, tuple) and nk == "GND":
                info["pin"] = pk[1][0]
            elif isinstance(nk, tuple) and pk == "GND":
                info["pin"] = nk[1][0]  # piezo is not polarised enough to matter here
            else:
                info["status"] = "unconnected"
            res[bz["id"]] = info
        return res

    def digital_inputs(self):
        """Arduino pins touched by a button, with how the button drives them
        and which external pull resistor exists. {pin: {...}}"""
        res = {}
        for b in self.comps("button"):
            n1, n2 = self.terms(b["id"], ["pin1", "pin2"])
            for na, nb in ((n1, n2), (n2, n1)):
                k = self.net_kind(na)
                if isinstance(k, tuple):
                    for p in k[1]:
                        other = self.net_kind(nb)
                        drive = "H" if other == "5V" else "L" if other == "GND" else None
                        res[p] = {"button": b["id"], "pressed_drives": drive, "pull": self.external_pull(na)}
        return res

    def external_pull(self, net):
        for r, a, b in self.resistors():
            other = b if a == net else a if b == net else None
            if other is None:
                continue
            k = self.net_kind(other)
            if k == "5V":
                return "U"
            if k == "GND":
                return "D"
        return "N"

    def analog_sources(self):
        """Arduino analog pins with the elements forming a divider on them."""
        res = {}
        for p in range(14, 20):
            node = self.net(f"{self.arduino}.a{p - 14}")
            if not self.term_connected(f"{self.arduino}.a{p - 14}"):
                continue
            elems = []
            for pot in self.comps("potentiometer"):
                if self.net(f"{pot['id']}.wiper") == node and self.term_connected(f"{pot['id']}.wiper"):
                    top = self.net_kind(self.net(f"{pot['id']}.pin1")) if self.term_connected(f"{pot['id']}.pin1") else None
                    bot = self.net_kind(self.net(f"{pot['id']}.pin2")) if self.term_connected(f"{pot['id']}.pin2") else None
                    elems.append({"kind": "pot", "id": pot["id"], "top": top, "bot": bot,
                                  "ohms": float(pot.get("properties", {}).get("ohms", 10_000))})
            for ldr in self.comps("photoresistor"):
                a, b = self.terms(ldr["id"], ["pin1", "pin2"])
                if node in (a, b) and self.term_connected(f"{ldr['id']}.pin1") and self.term_connected(f"{ldr['id']}.pin2"):
                    other = b if a == node else a
                    elems.append({"kind": "ldr", "id": ldr["id"], "to": self.net_kind(other)})
            for r, a, b in self.resistors():
                if node in (a, b):
                    other = b if a == node else a
                    elems.append({"kind": "res", "id": r["id"], "to": self.net_kind(other),
                                  "ohms": float(r.get("properties", {}).get("ohms", 10_000))})
            res[p] = elems
        return res

    @staticmethod
    def analog_value(elems, pot_pos=None, light=None):
        """Nodal solution for the analog node; None means floating."""
        g_sum, i_sum = 0.0, 0.0
        for e in elems:
            if e["kind"] == "pot":
                pos = (pot_pos or {}).get(e["id"], 0.5)
                legs = [(e["top"], e["ohms"] * max(1e-3, 1 - pos)), (e["bot"], e["ohms"] * max(1e-3, pos))]
            elif e["kind"] == "ldr":
                legs = [(e["to"], LDR_OHMS[(light or {}).get(e["id"], "bright")])]
            else:
                legs = [(e["to"], e["ohms"])]
            for to, ohms in legs:
                v = 5.0 if to == "5V" else 0.0 if to == "GND" else None
                if v is None:
                    continue
                g_sum += 1 / ohms
                i_sum += v / ohms
        if g_sum == 0:
            return None
        return int(round(i_sum / g_sum / 5.0 * 1023))

    # ------------------------------------------------------------ static checks
    def static_findings(self):
        f = []
        if not self.arduino:
            return [Finding("error", "circuit", "no Arduino board in the circuit")]
        leds = self.led_paths()
        for lid, i in leds.items():
            name = f"{lid}" + (f" ({i['color']})" if i["color"] else "")
            if i["status"] == "reversed":
                f.append(Finding("error", name, f"LED is connected backwards: the cathode (-) side goes to {pin_label(i['pin'])} and the anode (+) side goes to GND, so current cannot flow through it"))
            elif i["status"] == "reversed_power":
                f.append(Finding("error", name, "LED is connected backwards between 5V and GND"))
            elif i["status"] == "open_cathode":
                f.append(Finding("error", name, "the LED cathode (-) is not connected to GND, so the circuit is open"))
            elif i["status"] == "always_on":
                f.append(Finding("error", name, "the LED anode side goes to 5V instead of an Arduino pin, so the program cannot control it (always on)"))
            elif i["status"] == "unconnected":
                f.append(Finding("error", name, "LED is not connected between an Arduino pin and GND"))
            if i["status"] in ("ok", "always_on") and not i["resistors"]:
                f.append(Finding("warning", name, "there is no current-limiting resistor in series with the LED (too much current for the LED and the Arduino pin)"))
        # pin conflicts: several LEDs/buzzers on the same Arduino pin
        users = {}
        for lid, i in leds.items():
            if i["pin"] is not None:
                users.setdefault(i["pin"], []).append(lid)
        for bid, i in self.buzzers().items():
            if i["pin"] is not None:
                users.setdefault(i["pin"], []).append(bid)
        for p, us in users.items():
            if len(us) > 1:
                f.append(Finding("error", pin_label(p), f"pin conflict: {pin_label(p)} drives several components at once ({', '.join(us)})"))
        for bid, i in self.buzzers().items():
            if i["status"] != "ok":
                f.append(Finding("error", bid, "buzzer is not connected between an Arduino pin and GND"))
        # buttons
        btn_pins = self.digital_inputs()
        for b in self.comps("button"):
            touching = [p for p, i in btn_pins.items() if i["button"] == b["id"]]
            if not touching:
                f.append(Finding("error", b["id"], "button is not connected to any Arduino pin"))
        for p, i in btn_pins.items():
            if i["pressed_drives"] is None:
                f.append(Finding("error", i["button"], f"the other side of the button is not connected to 5V or GND, so pressing it does not change {pin_label(p)}"))
            if i["pressed_drives"] == "H" and i["pull"] != "D":
                f.append(Finding("error", pin_label(p), f"{i['button']} connects {pin_label(p)} to 5V when pressed, but no pull-down resistor holds the pin LOW when it is released (the input floats or stays HIGH, so pressing changes nothing reliable)"))
            elif i["pressed_drives"] == "L" and i["pull"] == "N":
                f.append(Finding("info", pin_label(p), f"{i['button']} connects {pin_label(p)} to GND when pressed and there is no external resistor; this only works if the code uses INPUT_PULLUP"))
        # analog dividers
        for p, elems in self.analog_sources().items():
            if not elems:
                continue
            for e in elems:
                if e["kind"] == "pot" and (e["top"] is None or e["bot"] is None):
                    end = "pin1" if e["top"] is None else "pin2"
                    f.append(Finding("error", e["id"], f"potentiometer {end} is not connected to 5V/GND, so the wiper on {pin_label(p)} cannot change voltage"))
            if any(e["kind"] == "ldr" for e in elems) and not any(e["kind"] == "res" for e in elems):
                f.append(Finding("error", pin_label(p), "the photoresistor has no fixed resistor forming a voltage divider, so the reading on this pin barely changes with light"))
        # pins shorted together
        seen = {}
        for t in list(self._uf.p):
            pins = self.arduino_pins_in(self._uf.find(t))
            if len(pins) > 1:
                seen[tuple(pins)] = 1
        for pins in seen:
            f.append(Finding("error", "arduino", f"pins {', '.join(pin_label(p) for p in pins)} are wired together (short)"))
        if self.vcc() == self.gnd():
            f.append(Finding("error", "arduino", "5V is shorted to GND"))
        return f

    def connected_pins(self):
        """Arduino pins that have something attached."""
        out = set()
        for a, b in self.connections:
            for t in (self._norm(a), self._norm(b)):
                comp, _, n = t.partition(".")
                if comp == self.arduino:
                    if n.startswith("pin") and n[3:].isdigit():
                        out.add(int(n[3:]))
                    elif n.startswith("a") and n[1:].isdigit():
                        out.add(14 + int(n[1:]))
        return out

    # --------------------------------------------------------------- stimulus
    def stimulus(self, scenario):
        """Produce stimulus lines for the mock runtime from a scenario:
        {"duration_ms":..., "buttons": {"button1": [[t_on, t_off], ...]},
         "pots": {"pot1": [[t, pos], ...]}, "light": {"ldr1": [[t, "bright"|"dark"], ...]}}"""
        lines = []
        for p, i in self.digital_inputs().items():
            lines.append(f"PULL {p} {i['pull']}")
            presses = scenario.get("buttons", {}).get(i["button"], [])
            lines.append(f"D {p} 0 Z")
            if i["pressed_drives"]:
                for on, off in presses:
                    lines.append(f"D {p} {on} {i['pressed_drives']}")
                    lines.append(f"D {p} {off} Z")
        for p in set(range(0, 14)) - set(self.digital_inputs()):
            lines.append(f"PULL {p} {self.external_pull(self.net(f'{self.arduino}.pin{p}')) if self.term_connected(f'{self.arduino}.pin{p}') else 'N'}")
        # analog: evaluate the divider at every scenario change point
        pots = scenario.get("pots", {})
        light = scenario.get("light", {})
        times = sorted({0} | {t for v in pots.values() for t, _ in v} | {t for v in light.values() for t, _ in v})

        def at(series, t, default):
            cur = default
            for tt, v in sorted(series, key=lambda x: x[0]):
                if tt <= t:
                    cur = v
            return cur

        for p, elems in self.analog_sources().items():
            for t in times:
                pp = {k: at(v, t, 0.5) for k, v in pots.items()}
                ll = {k: at(v, t, "bright") for k, v in light.items()}
                val = self.analog_value(elems, pp, ll) if elems else None
                lines.append(f"AZ {p} {t}" if val is None else f"AN {p} {t} {val}")
        return "\n".join(lines) + "\n"

    def describe(self):
        """Human-readable netlist used in prompt condition B."""
        lines = ["Components:"]
        for c in self.components:
            props = c.get("properties") or {}
            ps = ", ".join(f"{k}={v}" for k, v in props.items())
            lines.append(f"- {c['id']}: {c['type']}" + (f" ({ps})" if ps else ""))
        lines.append("Connections (wire from -> to):")
        for a, b in self.connections:
            lines.append(f"- {a} -> {b}")
        return "\n".join(lines)

"""atsim — Arduino Tutor SIMulation toolkit for the thesis
"Grounding small language models in simulator state for Arduino hint generation".

Modules
    circuit   netlist model, static wiring checks, stimulus generation
    runtime   compile a sketch against a host-side Arduino mock and run it in virtual time
    analyze   interpret traces, behaviour tests, simulator report (prompt condition C)
    dataset   load projects, inject labelled bugs, build pilot cases
    prompts   prompt templates for conditions A / B / C
    evaluate  automatic scoring, LLM-judge, statistics
"""
from .analyze import report, simulate  # noqa: F401
from .circuit import Circuit  # noqa: F401

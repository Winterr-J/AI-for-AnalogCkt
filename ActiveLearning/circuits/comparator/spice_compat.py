"""Comparator-only recovery for PySpice 1.5/ngspice 46 notice false-positives.

No callback or solver setting is patched.  An analysis is recovered only when
ngspice produced a complete, finite plot and its stderr contains *only* the
observed nonfatal stepping notices.  Unknown/fatal messages preserve the
original PySpice exception.
"""

from __future__ import annotations

import math
import re
from typing import Any, MutableSequence

import numpy as np
import PySpice
from PySpice.Spice.NgSpice.Shared import NgSpiceCommandError

from ActiveLearning.onboarding.generic_testbench import (
    probe_node_voltage,
    probe_voltage_source_branch_current,
)


_NOTICES = frozenset({
    "Note: Starting dynamic gmin stepping",
    "Note: Dynamic gmin stepping completed",
    "Warning: Dynamic gmin stepping failed",
    "Note: Starting true gmin stepping",
    "Note: True gmin stepping completed",
    "Warning: True gmin stepping failed",
    "Note: Starting source stepping",
    "Note: Source stepping completed",
})
_ROWS = re.compile(r"No\. of Data Rows\s*:\s*(\d+)")


def _messages_allow_recovery(stderr: str, stdout: str, expected_rows: int) -> bool:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines or any(line not in _NOTICES for line in lines):
        return False
    if "Warning: Dynamic gmin stepping failed" in lines and not (
        "Note: True gmin stepping completed" in lines or
        "Note: Source stepping completed" in lines
    ):
        return False
    if ("Warning: True gmin stepping failed" in lines and
            "Note: Source stepping completed" not in lines):
        return False
    if not ("Note: Dynamic gmin stepping completed" in lines or
            "Note: True gmin stepping completed" in lines or
            "Note: Source stepping completed" in lines):
        return False
    if re.search(r"\b(error|fatal|aborted|failed|singular|timestep too small)\b", stdout, re.I):
        return False
    rows = _ROWS.findall(stdout)
    return len(rows) == 1 and int(rows[0]) == expected_rows


def _expected_grid(sweep: slice) -> np.ndarray:
    start, stop, step = map(float, (sweep.start, sweep.stop, sweep.step))
    if not all(math.isfinite(x) for x in (start, stop, step)) or step == 0:
        raise ValueError("invalid DC sweep specification")
    count = round((stop - start) / step) + 1
    if count < 2 or count > 100_000 or abs(start + (count - 1) * step - stop) > abs(step) * 0.001:
        raise ValueError("DC sweep endpoints are not aligned")
    return start + np.arange(count, dtype=float) * step


def _checked_vector(value: Any, count: int) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != count or not np.all(np.isfinite(array)):
        raise ValueError("missing, incomplete or nonfinite ngspice vector")
    return array


def _validate_analysis(
    analysis: Any, *, input_node: str, output_node: str, supply_source: str,
    expected_input: np.ndarray, require_supply_branch: bool,
) -> None:
    count = len(expected_input)
    x = _checked_vector(probe_node_voltage(analysis, input_node), count)
    _checked_vector(probe_node_voltage(analysis, output_node), count)
    if require_supply_branch:
        _checked_vector(probe_voltage_source_branch_current(analysis, supply_source), count)
    if not np.allclose(x, expected_input, rtol=0.0, atol=1e-7):
        raise ValueError("ngspice input vector does not cover requested sweep")
    for values in (*analysis.nodes.values(), *getattr(analysis, "branches", {}).values()):
        _checked_vector(values, count)


def run_comparator_analysis(
    simulator: Any, *, method: str, input_node: str, output_node: str,
    supply_source: str, input_v: float | None = None, source: str | None = None,
    sweep: slice | None = None, stage: str,
    recovery_events: MutableSequence[dict[str, Any]] | None = None,
) -> Any:
    """Run a Comparator OP/DC and accept only verified notice-only recovery."""

    if method == "op":
        if input_v is None:
            raise ValueError("OP input voltage is required")
        expected = np.asarray([float(input_v)])
        run = simulator.operating_point
    elif method == "dc":
        if source is None or sweep is None:
            raise ValueError("DC source and sweep are required")
        expected = _expected_grid(sweep)
        run = lambda: simulator.dc(**{source: sweep})
    else:
        raise ValueError(f"unsupported Comparator analysis {method!r}")
    try:
        analysis = run()
    except NgSpiceCommandError as original:
        event = {"stage": stage, "original_error": f"{type(original).__name__}: {original}",
                 "recovered": False, "stderr": "", "stdout": ""}
        if recovery_events is not None:
            recovery_events.append(event)
        shared = getattr(simulator, "_ngspice_shared", None)
        if shared is None:
            event["rejection"] = "ngspice shared instance unavailable"
            raise
        event["stderr"], event["stdout"] = str(shared.stderr), str(shared.stdout)
        if PySpice.__version__.split(".")[:2] != ["1", "5"] or shared.ngspice_version != 46:
            event["rejection"] = "unconfirmed PySpice/ngspice version"
            raise
        if not _messages_allow_recovery(event["stderr"], event["stdout"], len(expected)):
            event["rejection"] = "unrecognized diagnostic or incomplete row count"
            raise
        try:
            plot_name = shared.last_plot
            if not str(plot_name).casefold().startswith(method):
                raise ValueError("ngspice plot type does not match requested analysis")
            analysis = shared.plot(simulator, plot_name).to_analysis()
            _validate_analysis(
                analysis, input_node=input_node, output_node=output_node,
                supply_source=supply_source, expected_input=expected,
                require_supply_branch=method == "op" or stage == "op_continuation",
            )
        except Exception as validation_error:
            event["rejection"] = f"{type(validation_error).__name__}: {validation_error}"
            raise original from validation_error
        event["recovered"] = True
        event["validated_rows"] = len(expected)
        return analysis
    _validate_analysis(
        analysis, input_node=input_node, output_node=output_node,
        supply_source=supply_source, expected_input=expected,
        require_supply_branch=method == "op" or stage == "op_continuation",
    )
    return analysis

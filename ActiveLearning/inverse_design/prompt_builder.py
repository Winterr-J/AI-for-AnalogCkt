"""Render structured inverse-design inputs into deterministic prompts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_PROMPT_DIR = Path(__file__).parent / "prompts"
_GENERIC_PROMPT_PATH = _PROMPT_DIR / "generic_inverse_design_v1.txt"
_CIRCUIT_TEMPLATE_FILES = {
    "currentmirror": "current_mirror_v1.txt",
    "opamp": "opamp_v1.txt",
    "comparator": "comparator_static_v1.txt",
    "filter": "filter_lpf_v1.txt",
    "scfilter": "sc_filter_two_point_v2.txt",
    "voltagereference": "voltage_reference_v1.txt",
    "ldo": "ldo_v1.txt",
    "samplehold": "sample_hold_v1.txt",
    "pa": "pa_v1.txt",
    "scintegrator": "sc_integrator_v1.txt",
    "oscillator": "oscillator_ring_v1.txt",
}
_STRUCTURED_SECTIONS = (
    "circuit_info",
    "parameter_space",
    "target_specs",
    "best_known_anchor",
    "context_samples",
)
_OSCILLATOR_CONTEXT_METRICS = (
    "oscillation_frequency_hz", "frequency_error", "output_vpp", "period_relative_std",
)


def _load_template(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _get_circuit_template(circuit_type: Any, oscillator_mode: str | None = None,
                          circuit_id: str | None = None) -> str:
    normalized = "".join(
        character for character in str(circuit_type).casefold() if character.isalnum()
    )
    filename = _CIRCUIT_TEMPLATE_FILES.get(normalized)
    if normalized == "oscillator" and oscillator_mode == "lc_differential":
        filename = ("oscillator_lc_differential_general_v1.txt"
                    if circuit_id == "circuit_0970" else "oscillator_lc_differential_v1.txt")
    elif normalized == "oscillator" and oscillator_mode == "lc_single_ended":
        filename = "oscillator_lc_single_ended_v1.txt"
    if filename is None:
        raise ValueError(
            f"Unsupported circuit type for inverse-design prompt: {circuit_type!r}"
        )
    return _load_template(_PROMPT_DIR / "circuit_types" / filename)


def _compact_oscillator_input(inverse_input: Mapping[str, Any]) -> dict[str, Any]:
    """Compact only the reviewed Oscillator prompt representation."""
    circuit_info = inverse_input["circuit_info"]
    target_hz = float(circuit_info["target_frequency_hz"])
    compact_context = [{
        "sample_id": sample.get("sample_id"),
        "params": sample["params"],
        "metrics": {name: sample["metrics"].get(name)
                    for name in _OSCILLATOR_CONTEXT_METRICS},
        "functional_valid": sample.get("functional_valid", sample.get("functional_feasible")),
    } for sample in inverse_input["context_samples"]]
    anchor = inverse_input["best_known_anchor"]
    context_ids = {sample.get("sample_id") for sample in compact_context}
    compact_anchor = (
        {"sample_id": anchor["sample_id"], "context_reference": anchor["sample_id"]}
        if isinstance(anchor, Mapping) and anchor.get("sample_id") in context_ids
        else anchor
    )
    return {
        "circuit_info": {
            "circuit_type": circuit_info["circuit_type"],
            "circuit_id": circuit_info.get("circuit_id"),
            "oscillator_mode": circuit_info.get("oscillator_mode"),
        },
        "parameter_space": inverse_input["parameter_space"],
        "target_specs": {
            "target_frequency": {"value": target_hz / 1.0e6, "unit": "MHz"},
            "objective": {"metric": "frequency_error", "direction": "minimize"},
            "constraints": inverse_input["target_specs"],
        },
        "best_known_anchor": compact_anchor,
        "context_samples": compact_context,
    }


def build_inverse_design_prompt(inverse_input: Mapping[str, Any]) -> str:
    """Serialize structured input and append its circuit-specific guidance."""

    circuit_type = inverse_input["circuit_info"]["circuit_type"]
    if inverse_input["circuit_info"].get("prompt_version") == "generic_compact_v1":
        from ActiveLearning.compact_prompt_v1 import build_inverse_prompt

        return _append_current_mirror_failures(build_inverse_prompt(inverse_input), inverse_input)
    normalized = "".join(
        character for character in str(circuit_type).casefold() if character.isalnum()
    )
    rendered_input = (
        _compact_oscillator_input(inverse_input)
        if normalized == "oscillator" else inverse_input
    )
    # SampleHold starts with a deliberately compact, self-contained prompt;
    # other circuit types retain their established generic + guidance format.
    if normalized == "samplehold":
        prompt = _get_circuit_template(circuit_type)
        for section in _STRUCTURED_SECTIONS:
            prompt = prompt.replace(
                f"{{{section}}}",
                json.dumps(inverse_input[section], ensure_ascii=False,
                           sort_keys=True, separators=(",", ":")),
            )
        return prompt.rstrip() + "\n"

    generic_prompt = _load_template(_GENERIC_PROMPT_PATH)
    for section in _STRUCTURED_SECTIONS:
        serialized = json.dumps(
            rendered_input[section],
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        generic_prompt = generic_prompt.replace(f"{{{section}}}", serialized)

    production_ldo = (circuit_type == "LDO" and
                      inverse_input["circuit_info"].get("configuration_id") == "LDO_0512_S0_V1")
    if production_ldo:
        # The generic DESIGN TASK treats every metric as an equal feasibility
        # threshold. Replace only that section for the frozen LDO formulation.
        start = generic_prompt.index("DESIGN TASK\n") + len("DESIGN TASK\n")
        end = generic_prompt.index("PARAMETER RULES\n")
        generic_prompt = generic_prompt[:start] + (
            "==================================================\n"
            "Use only the measured historical context above. Minimize the main-supply "
            "no-load iq_main_no_load_a while preserving the three hard constraints "
            "in target_specs. The Iq target in target_specs is a success threshold, not a fourth "
            "hard feasibility constraint. A measured point above that Iq threshold "
            "may still be constraint-feasible and useful. Never claim predicted "
            "feasibility or copy Profiling samples. Propose one validated 22-variable "
            "seed in the approved bounds.\n\n"
            "==================================================\n"
        ) + generic_prompt[end:]
    if inverse_input["circuit_info"].get("configuration_id") == (
            "ag626_camenzind_fig7_20_area50_ideal_core_s0_v1"):
        circuit_prompt = _load_template(
            _PROMPT_DIR / "circuit_types" / "voltage_reference_ag626_v1.txt")
    else:
        circuit_prompt = ("" if circuit_type == "LDO" and not production_ldo
                          else _get_circuit_template(
                              circuit_type, inverse_input["circuit_info"].get("oscillator_mode"),
                              inverse_input["circuit_info"].get("circuit_id")))
    if production_ldo:
        specs = inverse_input["target_specs"]
        constraints = ("output_voltage_error", "line_regulation_v_per_v", "load_regulation_ohm")
        objective = "iq_main_no_load_a"
        if set(specs) != {*constraints, objective} or any(
            specs[name]["operator"] != "<=" for name in (*constraints, objective)
        ):
            raise ValueError("LDO inverse prompt requires the frozen four-metric roles")
        circuit_prompt = circuit_prompt.replace(
            "{hard_constraints}", "\n".join(
                f"{name} <= {specs[name]['value']}" for name in constraints
            )
        ).replace(
            "{success_target}", f"{objective} <= {specs[objective]['value']}"
        )
    prompt = generic_prompt.rstrip() + ("\n\n" + circuit_prompt.strip() if circuit_prompt else "") + "\n"
    return _append_current_mirror_failures(prompt, inverse_input)


def _append_current_mirror_failures(prompt, inverse_input):
    failures = inverse_input.get("failure_context")
    if inverse_input["circuit_info"].get("circuit_type") != "CurrentMirror" or not failures:
        return prompt
    return prompt + (
        "\nRecent simulation-invalid points are negative evidence. "
        "Prefer regions supported by valid measured samples and avoid proposing parameters "
        "very close to repeatedly failed points. "
        "Do not interpret failed points as performance measurements.\n"
        + json.dumps({"failure_context": failures}, ensure_ascii=False,
                     sort_keys=True, separators=(",", ":")) + "\n"
    )

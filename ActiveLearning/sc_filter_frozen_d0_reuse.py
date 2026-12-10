"""Strict historical SCFilter calibration-D0 reuse without rewriting its freeze.

Calibration generation still uses run_calibration.require_freeze().  A completed
D0 may be reused only when its bytes and the circuit-specific identities still
match, and every live source drift has been explicitly reviewed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ActiveLearning.InitializeD0.evaluator.sc_filter_factory import (
    SCFilterParameterizedFactory, sha256,
)
from ActiveLearning.diagnostics.sc_filter_target_calibration_d0_v1 import run_calibration


_FROZEN_PLAN_SHA256 = "b3afad931f3a722f031f65a7f83b49ee205dd49044e3bbf1260648f9d4d9c308"
_FROZEN_D0_SHA256 = {
    "circuit_0647": "b92ac306cdcc90b385ca0044a18e26dd64b89a126adef2ef3bb43bcc05ed8a55",
    "circuit_0650": "ed6048687234c8e8b46119c0bf61057287539bd6a9582ef508c3c1e99ca55d62",
}


_REVIEWED_SOURCE_DRIFT = {
    "ActiveLearning/InitializeD0/d0_builder.py": {
        "historical_sha256": "245d76da70f5249c7e20c09a97c18e4dda7d739c0670648dc75a6fbdf0a07eb9",
        "current_sha256": "1f2819cb78d2f3facaf45c1235bcfb290b8fefbd86c9c9ce88a36359b0d80b13",
        "classification": "runtime/general-framework change",
        "reason": (
            "D0 orchestration, record formatting, and other-circuit support changed; "
            "the frozen SCFilter V3 sampling plan, parameter hashes, measurement "
            "configuration, and saved D0 bytes are independently checked. "
            "Regeneration remains subject to require_freeze()."
        ),
    },
    "ActiveLearning/onboarding/auto_config.py": {
        "historical_sha256": "73874d016412d9bbb7848b32b6912fe5e099ca94e9ec9c30967a4aa3cd20f0bd",
        "current_sha256": "7a8ed849a15880870161d5ce260c469116d93b2fa623b407bc338b3d7a6ca894",
        "classification": "runtime/general-framework change",
        "reason": (
            "Additional non-SCFilter builders and dispatch were added; the "
            "SCFilter builder remains delegated to onboarding/sc_filter.py. "
            "The resulting circuit plan and measurement identity are checked."
        ),
    },
}


def _check_vcont1_identity(circuit_id: str) -> None:
    if circuit_id != "circuit_0650":
        return
    factory = SCFilterParameterizedFactory(circuit_id)
    rt, _, _ = run_calibration.runtime(circuit_id)
    variables = rt.param_template["optimization_space"]["variables"]
    if ("VCONT1" in variables or "VCONT1" in factory.nominal_params
            or "VCONT1" in factory.fixture.get("bias_v", {})
            or "VCONT1" in factory.fixture.get("bias_a", {})):
        raise RuntimeError("VCONT1 became an optimization variable or fixture source")
    deck = str(factory(factory.nominal_params, run_calibration.PROBES[circuit_id][0]))
    if any(line.split()[0].upper() == "VVCONT1" for line in deck.splitlines() if line.strip()):
        raise RuntimeError("VCONT1 became an independent voltage source")


def validate_frozen_calibration_reuse(
    circuit_id: str, *, expected_d0_sha256: str,
) -> dict[str, Any]:
    """Validate one finished calibration D0 for AL, without allowing new drift.

    This deliberately does not call require_freeze(): that guard asserts exact
    calibration-generation provenance and must continue to reject live drift.
    """
    if circuit_id not in _FROZEN_D0_SHA256 or circuit_id not in run_calibration.IDS:
        raise RuntimeError("SCFilter circuit is outside the frozen calibration plan")
    freeze_path = run_calibration.HERE / "plan_freeze.json"
    d0_path = run_calibration.records_path(circuit_id)
    if not freeze_path.is_file() or not d0_path.is_file():
        raise RuntimeError("frozen calibration freeze or D0 is missing")
    if sha256(freeze_path) != _FROZEN_PLAN_SHA256:
        raise RuntimeError("historical calibration plan freeze SHA-256 mismatch")
    historical = json.loads(freeze_path.read_text(encoding="utf-8"))
    current = run_calibration.snapshot()
    if (historical.get("schema") != "sc_filter_target_calibration_d0_v1"
            or set(historical) != set(current)):
        raise RuntimeError("historical calibration schema changed")
    for key in historical:
        if key not in {"source_sha256", "circuits"} and historical[key] != current[key]:
            raise RuntimeError(f"calibration global identity changed: {key}")
    frozen_circuit = historical["circuits"][circuit_id]
    live_circuit = current["circuits"][circuit_id]
    if frozen_circuit != live_circuit:
        changed = [key for key in frozen_circuit if frozen_circuit.get(key) != live_circuit.get(key)]
        raise RuntimeError(f"SCFilter frozen circuit identity changed: {changed}")

    old_sources = historical["source_sha256"]
    live_sources = current["source_sha256"]
    if set(old_sources) != set(live_sources):
        raise RuntimeError("calibration source inventory changed")
    accepted_drift = []
    for path in sorted(old_sources):
        old, new = old_sources[path], live_sources[path]
        if old == new:
            continue
        reviewed = _REVIEWED_SOURCE_DRIFT.get(path)
        if (reviewed is None or old != reviewed["historical_sha256"]
                or new != reviewed["current_sha256"]):
            raise RuntimeError(f"unreviewed calibration source or physical-asset drift: {path}")
        accepted_drift.append({
            "status": "SOURCE_DRIFT_ACCEPTED_FOR_REUSE", "path": path,
            "historical_sha256": old, "current_sha256": new,
            "classification": reviewed["classification"], "reason": reviewed["reason"],
        })

    if (expected_d0_sha256 != _FROZEN_D0_SHA256[circuit_id]
            or sha256(d0_path) != _FROZEN_D0_SHA256[circuit_id]):
        raise RuntimeError("frozen calibration D0 SHA-256 mismatch")
    records = run_calibration.read_records(circuit_id)
    if len(records) != 20 or len(records) != len(frozen_circuit["sample_ids"]):
        raise RuntimeError("frozen calibration D0 row count mismatch")
    for index, record in enumerate(records):
        if (record.get("sample_id") != frozen_circuit["sample_ids"][index]
                or record.get("sampling_source") != frozen_circuit["sample_classes"][index]
                or run_calibration.canonical_hash(record.get("params")) !=
                frozen_circuit["params_sha256"][index]):
            raise RuntimeError(f"frozen calibration D0 parameter identity mismatch at {index}")
    _check_vcont1_identity(circuit_id)
    return {
        "status": "FROZEN_CALIBRATION_REUSE_VALID",
        "circuit_id": circuit_id,
        "plan_freeze_sha256": sha256(freeze_path),
        "d0_sha256": sha256(d0_path),
        "row_count": len(records),
        "dimensions": frozen_circuit["dimensions"],
        "fixture_sha256": frozen_circuit["fixture_sha256"],
        "required_frequencies_hz": frozen_circuit["required_frequencies_hz"],
        "measurement_config_sha256": frozen_circuit["measurement_config_sha256"],
        "historical_overlap": frozen_circuit["historical_overlap"],
        "source_drift": accepted_drift,
    }

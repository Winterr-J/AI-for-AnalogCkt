"""Initialize a configured D0 dataset from an AutoConfig runtime."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from ActiveLearning.InitializeD0 import build_runtime_d0, save_d0_dataset


def _functional_config(data_config: Mapping[str, Any], adapter: Any) -> dict[str, Any]:
    configured = data_config.get("functional_config")
    if configured is not None:
        return dict(configured)
    if not hasattr(adapter, "vout_nominal"):
        return {}
    nominal = float(adapter.vout_nominal)
    return {
        "compliance_vout_start": max(0.05, nominal - 1.0),
        "compliance_vout_stop": nominal + 1.0,
        "compliance_points": 11,
        "reference_scales": (0.8, 1.0, 1.2),
    }


def initialize_configured_d0(
    runtime: Any,
    experiment_config: Mapping[str, Any],
    target_specs: Mapping[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Build and persist D0 using only AutoConfig structure and experiment settings."""

    destination = Path(output_path)
    if destination.suffix.casefold() != ".jsonl":
        raise ValueError("configured D0 path must end in .jsonl")
    data_config = dict(experiment_config.get("data") or {})
    executor = (runtime.testbench_config.get("_d0_executor")
                if getattr(runtime, "circuit_type", None) in {"SampleHold", "Oscillator"}
                else None)
    sc_checkpoint = (runtime.testbench_config.get("_sc_amplifier_d0_checkpoint")
                     if getattr(runtime, "circuit_type", None) == "SCAmplifier" else None)
    if getattr(runtime, "circuit_type", None) == "SCAmplifier" and sc_checkpoint is None:
        raise ValueError("SCAmplifier D0 requires a bound persistent physical checkpoint")
    resumable = (executor is not None
                 and hasattr(executor, "allowed_new_records")
                 and hasattr(executor, "persist_record")
                 and hasattr(executor, "validate_resume_records"))
    if data_config.get("d0_mode") == "reuse":
        raise ValueError("reuse D0 mode cannot initialize a new dataset")
    manifest_path = destination.with_name(destination.stem + "_initialization.json")
    csv_path = destination.with_suffix(".csv")
    if destination.exists() and not resumable:
        raise FileExistsError(f"configured D0 output already exists: {destination}")
    if csv_path.exists():
        raise FileExistsError(f"configured D0 CSV already exists: {csv_path}")
    if data_config.get("d0_mode") == "independent" and manifest_path.exists():
        raise FileExistsError(f"configured D0 manifest already exists: {manifest_path}")
    resume_records: list[dict[str, Any]] = []
    if destination.exists():
        try:
            resume_records = [json.loads(line) for line in
                              destination.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError) as error:
            raise ValueError("SampleHold D0 checkpoint JSONL is unreadable") from error
        if not resume_records:
            raise ValueError("SampleHold D0 checkpoint JSONL is empty")
        executor.validate_resume_records(resume_records, destination)
    initial_anchor = data_config.get("initial_anchor")
    if data_config.get("d0_mode") == "independent" and initial_anchor is None:
        raise ValueError("independent D0 requires an explicit initial_anchor")
    if (getattr(runtime, "circuit_type", None) in {"LDO", "SCIntegrator", "SCAmplifier", "Oscillator", "PA"}
            and isinstance(initial_anchor, Mapping)
            and initial_anchor.get("source") == "nominal"
            and "params" not in initial_anchor):
        variables = set(runtime.param_template["optimization_space"]["variables"])
        initial_anchor = {
            **initial_anchor,
            "params": {
                item["name"]: item["nominal_value"]
                for item in runtime.param_template["parameters"]
                if item["name"] in variables
            },
        }
    if getattr(runtime, "circuit_type", None) == "SCIntegrator":
        from ActiveLearning.onboarding.sc_integrator import validate_sc_integrator_s0

        validate_sc_integrator_s0(experiment_config, runtime.circuit_id, runtime=runtime)
        native_root = destination.parent / f"{destination.stem}_native"
        # A new D0 invocation may never inherit a prior run's attempt state.
        # An existing native root will then be rejected by the backend itself.
        runtime.testbench_config.pop("_sc_integrator_backend", None)
        runtime.testbench_config.update({
            "_sc_integrator_output_directory": str(native_root),
            "_sc_integrator_max_physical_attempts":
                experiment_config["sc_integrator_execution"]["d0_max_physical_attempts"],
        })
    book625_plan = None
    if (getattr(runtime, "circuit_type", None), getattr(runtime, "circuit_id", None)) == (
            "VoltageReference", "circuit_0489"):
        from ActiveLearning.book625_target import (
            configure_runtime_target, prepare_independent_d0)

        book625_plan = prepare_independent_d0(runtime, experiment_config)
        configure_runtime_target(runtime, experiment_config)
    sampling_mode = str(data_config.get("sampling_mode", "v3"))
    if sampling_mode == "v4" and "local_radius" not in data_config:
        raise ValueError("D0 V4 requires data.local_radius to be configured")
    seed = int(data_config.get("seed", 42))
    settings = {
        "sampling_mode": sampling_mode,
        "seed": seed,
        "n_samples": int(data_config.get("n_samples", 20)),
        "n_local": int(data_config.get("n_local", 10)),
        "n_global": int(data_config.get("n_global", 9)),
        "local_radius": (
            float(data_config["local_radius"])
            if "local_radius" in data_config
            else (None if sampling_mode == "v4" else 0.05)
        ),
        "local_factor": float(data_config.get("local_factor", 1.25)),
    }
    if getattr(runtime, "circuit_type", None) == "Mixer":
        runtime.testbench_config["targets"] = dict(target_specs)
        runtime.testbench_config["_mixer_output_root"] = str(
            destination.parent / f"{destination.stem}_native"
        )
    if getattr(runtime, "circuit_type", None) == "SCAmplifier":
        if data_config.get("global_sampling_scale") != "log":
            raise ValueError("SCAmplifier requires explicit log-global sampling")
        settings["global_scale"] = "log"
    if getattr(runtime, "circuit_type", None) == "Oscillator":
        if data_config.get("global_sampling_scale") != "log" or executor is None:
            raise ValueError("Oscillator Limited D0 requires reviewed log sampler and checkpoint")
        settings["global_scale"] = "log"
    ldo_selection = None
    if getattr(runtime, "circuit_type", None) == "LDO":
        from ActiveLearning.InitializeD0.evaluator.ldo_selection import compile_runtime_ldo_selection

        ldo_selection = compile_runtime_ldo_selection(runtime)
        if dict(target_specs) != ldo_selection.target_specs:
            raise ValueError("LDO D0 target contract mismatch")
    started = perf_counter()
    max_new_records = executor.allowed_new_records(resume_records) if resumable else None
    record_callback = ((lambda record: executor.persist_record(record, destination))
                       if resumable else None)
    if sc_checkpoint is not None:
        record_callback = sc_checkpoint.persist_record
    records = build_runtime_d0(
        runtime,
        functional_config=_functional_config(data_config, runtime.adapter),
        target_specs=target_specs,
        initial_anchor=initial_anchor,
        resume_records=resume_records,
        max_new_records=max_new_records,
        record_callback=record_callback,
        **settings,
    )
    if getattr(runtime, "circuit_type", None) == "Oscillator":
        executor.validate_resume_records(records, destination)
    if sc_checkpoint is not None:
        sc_checkpoint.verify_complete()
    if experiment_config.get("production_integration") == "ldo_0512_l5c_v1":
        for record in records:
            record.update({
                "circuit_type": "LDO",
                "circuit_id": "circuit_0512",
                "benchmark_version": experiment_config["benchmark_version"],
                "data_source": "independent_d0_new_evaluation",
                "sampling_seed": seed,
                "sampling_mode": sampling_mode,
            })
    if getattr(runtime, "circuit_type", None) == "SCIntegrator":
        for record in records:
            record.update({
                "circuit_type": "SCIntegrator",
                "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "target_profile_id": experiment_config["sc_integrator_target"]["profile_id"],
                "K_target": experiment_config["sc_integrator_target"]["k_target"],
                "data_source": "independent_d0_new_evaluation",
                "sampling_seed": seed,
                "sampling_mode": sampling_mode,
            })
    if getattr(runtime, "circuit_type", None) == "LNA":
        for record in records:
            record.update({
                "circuit_type": "LNA",
                "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "data_source": "independent_d0_new_evaluation",
                "sampling_seed": seed,
                "sampling_mode": sampling_mode,
            })
    if getattr(runtime, "circuit_type", None) == "Mixer":
        for record in records:
            record.update({
                "circuit_type": "Mixer", "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "data_source": "independent_d0_new_evaluation",
                "sampling_seed": seed, "sampling_mode": sampling_mode,
            })
    if book625_plan is not None:
        from ActiveLearning.book625_target import finalize_d0_records

        book625_metadata = finalize_d0_records(
            records, book625_plan, runtime, experiment_config)
    complete = len(records) == settings["n_samples"]
    if resumable and not complete:
        paused_for_review = executor.allowed_new_records(records) == 0
        return {
            "records": records,
            "artifacts": {"jsonl": destination.resolve()},
            "sampling": settings,
            "d0_mode": data_config.get("d0_mode", "configured"),
            "anchor_sample_id": (
                str(initial_anchor["sample_id"]) if initial_anchor is not None else None
            ),
            "complete": False,
            "paused_for_review": paused_for_review,
        }
    save_kwargs = ({"reuse_existing_jsonl": True}
                   if resumable or sc_checkpoint is not None else {})
    artifacts = save_d0_dataset(
        records, destination.parent, destination.stem, **save_kwargs,
    )
    if artifacts["jsonl"].resolve() != destination.resolve():
        raise RuntimeError("D0 persistence path does not match configured d0_path")
    if data_config.get("d0_mode") == "independent":
        metadata = {
            "d0_mode": "independent",
            "target_source": ("unfrozen_exploratory" if target_specs is None else
                              experiment_config.get("target_source", "user_specified")),
            "anchor_source": initial_anchor.get("source", "profiling"),
            "anchor_sample_id": str(initial_anchor["sample_id"]),
            "seed": seed,
            "sampling": settings,
            "records": len(records),
            "logical_candidate_evaluations": sum(
                record["status"].get("parameter_valid") is True for record in records
            ),
            "elapsed_seconds": perf_counter() - started,
            "generated_config": "../" + str(
                (experiment_config.get("target_provenance") or {}).get(
                    "generated_config", "active_learning_config.yaml"
                )
            ),
            "artifacts": {name: path.name for name, path in artifacts.items()},
        }
        if ldo_selection is not None:
            metadata["selected_metrics"] = list(ldo_selection.plan.selected_metrics)
            metadata["target_specs"] = ldo_selection.target_specs
            metadata["measurement"] = dict(runtime.testbench_config["measurement"])
            if experiment_config.get("production_integration") == "ldo_0512_l5c_v1":
                from hashlib import sha256

                repo = Path(__file__).resolve().parents[1]
                metadata.update({
                    "circuit_type": "LDO",
                    "circuit_id": "circuit_0512",
                    "benchmark_version": experiment_config["benchmark_version"],
                    "s0_sha256": sha256((repo / "ActiveLearning/experiments/LDO/circuit_0512/s0_v1.yaml")
                                        .read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                    "stage_ab_approval_sha256": experiment_config["parameter_space_identity"]["approval_sha256"],
                    "records_sha256": sha256(destination.read_bytes()).hexdigest(),
                    "profiling_samples_imported": False,
                })
        if getattr(runtime, "circuit_type", None) == "SCIntegrator":
            from ActiveLearning.onboarding.sc_integrator import historical_vector_overlaps

            metadata.update({
                "circuit_type": "SCIntegrator",
                "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "target_profile_id": experiment_config["sc_integrator_target"]["profile_id"],
                "K_target": experiment_config["sc_integrator_target"]["k_target"],
                "target_specs": dict(target_specs),
                "fixture_sha256": experiment_config["sc_integrator_target"]["fixture_sha256"],
                "records_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "physical_attempt_ledger": f"{destination.stem}_native/physical_attempt_ledger.jsonl",
                "profiling_samples_imported": False,
                "historical_parameter_vector_overlap": historical_vector_overlaps(
                    records, runtime.circuit_id),
            })
        if getattr(runtime, "circuit_type", None) == "LNA":
            metadata.update({
                "circuit_type": "LNA", "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "target_specs": dict(target_specs),
                "formal_target_receipt_sha256": experiment_config["formal_target_receipt_sha256"],
                "records_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "physical_attempt_root": "physical_attempts",
                "profiling_samples_imported": False,
            })
        if getattr(runtime, "circuit_type", None) == "Mixer":
            metadata.update({
                "circuit_type": "Mixer", "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "target_specs": dict(target_specs),
                "records_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "physical_attempt_root": f"{destination.stem}_native",
                "physical_attempt_budget": settings["n_samples"],
                "profiling_samples_imported": False,
            })
        if getattr(runtime, "circuit_type", None) == "Oscillator":
            metadata.update({
                "circuit_type": "Oscillator",
                "circuit_id": runtime.circuit_id,
                "experiment_id": experiment_config["experiment_id"],
                "target_specs": dict(target_specs or {}) if target_specs is not None else None,
                "frequency_target_hz": experiment_config["frequency_target_hz"],
                "config_sha256": hashlib.sha256(executor.config_path.read_bytes()).hexdigest(),
                "candidate_manifest_sha256": hashlib.sha256(
                    executor.manifest_path.read_bytes()).hexdigest(),
                "records_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "physical_attempt_ledger": "native/physical_attempts.jsonl",
                "physical_attempt_budget": len(executor.rows),
                "profiling_samples_imported": False,
            })
            if experiment_config.get("limited_d0_observation") is not None:
                metadata["limited_d0_observation"] = experiment_config[
                    "limited_d0_observation"]
        if sc_checkpoint is not None:
            native_times = [
                (record.get("diagnostics") or {}).get("total_spice_runtime_seconds")
                for record in records
            ]
            metadata.update({
                "circuit_type": "SCAmplifier", "circuit_id": runtime.circuit_id,
                "configuration_id": experiment_config["configuration_id"],
                "target_specs": dict(target_specs),
                "records_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "candidate_plan_sha256": runtime.testbench_config["d0_candidate_plan_sha256"],
                "physical_attempts": sc_checkpoint.attempts_reported,
                "physical_attempt_budget": sc_checkpoint.max_physical_attempts,
                "physical_attempt_ledger": "native/physical_attempt_ledger.jsonl",
                "native_spice_runtime_seconds": (
                    sum(native_times) if all(isinstance(value, (int, float))
                                             and value >= 0 for value in native_times) else None
                ),
                "total_evaluator_runtime_seconds": sum(
                    float(record.get("evaluation_runtime_seconds", 0.0)) for record in records
                ),
                "profiling_samples_imported": False,
            })
        if book625_plan is not None:
            metadata.update(book625_metadata)
            metadata["records_sha256"] = hashlib.sha256(
                destination.read_bytes()).hexdigest()
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        artifacts["manifest"] = manifest_path
        if getattr(runtime, "circuit_type", None) == "SampleHold":
            if executor is None:
                raise RuntimeError("SampleHold D0 batch executor missing at finalization")
            artifacts["batch_completion"] = executor.finalize(destination, len(records))
    return {
        "records": records,
        "artifacts": {name: path.resolve() for name, path in artifacts.items()},
        "sampling": settings,
        "d0_mode": data_config.get("d0_mode", "configured"),
        "anchor_sample_id": (
            str(initial_anchor["sample_id"]) if initial_anchor is not None else None
        ),
        "complete": True,
        "paused_for_review": False,
    }

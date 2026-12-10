"""Source-locked, deliberately narrow V1 Oscillator candidate-to-topology binding.

No sampling or simulation is performed by this module. Stage A/B variables that
cannot be mapped to an independent primitive value are enumerated and rejected
as optimizer inputs, not silently assigned candidate-dependent defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from ActiveLearning.InitializeD0.validation.parameter_validator import validate_parameters
from ActiveLearning.onboarding.oscillator import ROOT, load_oscillator_measurement


SCHEMA_PATH = ROOT / "ActiveLearning/circuit_types/Oscillator/candidate_schema_v1.json"
SCHEMA_0970_PATH = ROOT / "ActiveLearning/circuit_types/Oscillator/candidate_schema_0970_v1.json"
_NAME = re.compile(r"^(M\d+)_(W_um|L_um)$|^([RCL]\d+)_([RCL]_(?:ohm|f|h))$")
_FIELD = {"W_um": "W", "L_um": "L", "R_ohm": "R", "C_f": "C", "L_h": "L"}
_UNIT = {"W_um": "um", "L_um": "um", "R_ohm": "ohm", "C_f": "F", "L_h": "H"}


class OscillatorBindingError(ValueError):
    """A candidate or frozen Stage A/B binding is not fully resolved."""


@dataclass(frozen=True)
class OscillatorVariable:
    name: str
    element: str
    field: str
    nominal: float
    lower: float
    upper: float
    unit: str
    range_source: str


class OscillatorCandidateSchema:
    def __init__(self, circuit_id: str, repository_root: str | Path = ROOT):
        self.root = Path(repository_root).resolve(strict=True)
        if self.root != ROOT.resolve(strict=True):
            raise OscillatorBindingError("Oscillator V1 schema is bound to this reviewed repository root")
        self.circuit_id = circuit_id
        # Keep the three frozen MOS-circuit schema bytes and hashes unchanged.
        raw = (SCHEMA_0970_PATH if circuit_id == "circuit_0970" else SCHEMA_PATH).read_bytes()
        manifest = json.loads(raw)
        if manifest.get("schema") != "oscillator_native_candidate_v1":
            raise OscillatorBindingError("unrecognized oscillator candidate schema")
        try:
            entry = manifest["circuits"][circuit_id]
        except KeyError as error:
            raise OscillatorBindingError(f"candidate schema unavailable: {circuit_id}") from error
        self.schema_sha256 = hashlib.sha256(raw).hexdigest()
        self.measurement = load_oscillator_measurement(circuit_id)
        registry = json.loads((self.root / "ActiveLearning/circuit_types/Oscillator/measurement_configs_v1.json")
                              .read_text(encoding="utf-8"))
        fixture_path = self.root / registry["circuits"][circuit_id]["fixture_path"]
        self.fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        if circuit_id == "circuit_0296":
            if self.measurement.bias_conditions.get("bias_current_a") != -0.0001:
                raise OscillatorBindingError("0296 reviewed negative-current fixture is not selected")
            self.fixture["ib1_a"] = self.measurement.bias_conditions["bias_current_a"]
        base = self.root / "dataset" / circuit_id / "parameters"
        sources = {}
        for name, expected in entry["metadata_sha256"].items():
            path = base / f"{name}.yaml"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise OscillatorBindingError(f"Stage A/B metadata hash mismatch: {name}")
            sources[name] = yaml.safe_load(path.read_text(encoding="utf-8"))
        ideal = sources["ideal_design_space"]
        tunable = sources["tunable_parameters"]
        operating = sources["operating_space"]
        selected = list(entry["ordered_variables"])
        if len(selected) != len(set(selected)) or not selected:
            raise OscillatorBindingError("duplicate or empty candidate variable list")
        original_names = set()
        variables = []
        for name in selected:
            match = _NAME.fullmatch(name)
            if not match:
                raise OscillatorBindingError(f"unrecognized candidate binding: {name}")
            element = match.group(1) or match.group(3)
            suffix = match.group(2) or match.group(4)
            field = _FIELD[suffix]
            original_names.add(f"{element}_{field}")
            metadata = tunable["device_parameters"][element]["tunable_parameters"][field]
            domain = ideal["device_design_space"][element]["parameters"][field]
            if (metadata.get("optimizable") is not True or metadata.get("data_type") != "continuous"
                    or domain.get("data_type") != "continuous"):
                raise OscillatorBindingError(f"selected parameter not continuous/optimizable: {name}")
            nominal = self._fixture_nominal(element, suffix)
            lower, upper = float(domain["minimum"]), float(domain["maximum"])
            if not (math.isfinite(nominal) and math.isfinite(lower) and math.isfinite(upper)
                    and 0 < lower <= nominal <= upper):
                raise OscillatorBindingError(f"invalid candidate bounds or nominal: {name}")
            variables.append(OscillatorVariable(name, element, field, nominal, lower, upper,
                                                _UNIT[suffix], str(domain["constraint_source"])))
        excluded = {name for category, group in entry["excluded_optimizable"].items()
                    if category != "operating_fixture" for name in group}
        marked = {f"{element}_{key}" if not key.endswith("_model") else key
                  for element, device in tunable["device_parameters"].items()
                  for key, item in device["tunable_parameters"].items()
                  if item.get("optimizable") is True}
        if original_names & excluded or marked != original_names | excluded:
            raise OscillatorBindingError("reviewed included/excluded Stage A variables changed")
        operating_marked = {key for key, item in operating.items()
                            if isinstance(item, Mapping) and item.get("optimizable") is True}
        if operating_marked != set(entry["excluded_optimizable"]["operating_fixture"]):
            raise OscillatorBindingError("reviewed Stage B operating fixture variables changed")
        self.variables = tuple(variables)
        self.excluded_optimizable = entry["excluded_optimizable"]
        self.parameter_template = {
            "optimization_space": {"variables": selected},
            "parameters": [{"name": v.name, "variable_type": "continuous",
                            "admissible_range": {"lower": v.lower, "upper": v.upper},
                            "unit": v.unit, "nominal": v.nominal,
                            "nominal_value": v.nominal,
                            "range_source": v.range_source}
                           for v in self.variables],
        }

    def _fixture_nominal(self, element: str, suffix: str) -> float:
        fixture = self.fixture
        if element.startswith("M"):
            return float(fixture["w_m" if suffix == "W_um" else "l_m"]) * 1e6
        if self.circuit_id == "circuit_0673":
            key = {"L_h": "tank_l_h", "C_f": "tank_c_f"}[suffix]
            return float(fixture[key])
        if self.circuit_id == "circuit_0279":
            return float(fixture[{"R_ohm": "r_ohm", "C_f": "c_f"}[suffix]])
        if self.circuit_id == "circuit_0296":
            return float(fixture[f"{element.casefold()}_h" if suffix == "L_h"
                                 else f"{element.casefold()}_f"])
        if self.circuit_id == "circuit_0970":
            group = {"R_ohm": "r_ohm", "L_h": "l_h", "C_f": "c_f"}[suffix]
            return float(fixture[group][element])
        raise OscillatorBindingError("unsupported oscillator circuit")

    def nominal_candidate(self) -> dict[str, float]:
        return {item.name: item.nominal for item in self.variables}

    def _native_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Expand only the explicitly reviewed 0970 symmetric-tank D0 vector."""
        if self.circuit_id == "circuit_0970" and set(params) == {"L0_L_h", "C0_C_f"}:
            inductance, capacitance = params["L0_L_h"], params["C0_C_f"]
            if (isinstance(inductance, bool) or isinstance(capacitance, bool)
                    or not isinstance(inductance, (int, float))
                    or not isinstance(capacitance, (int, float))
                    or not math.isfinite(inductance) or not math.isfinite(capacitance)
                    or not 5e-7 <= inductance <= 2e-6
                    or not 5e-13 <= capacitance <= 2e-12):
                raise OscillatorBindingError("0970 reduced tank candidate outside frozen bounds")
            native = self.nominal_candidate()
            native.update(L0_L_h=inductance, L1_L_h=inductance,
                          C0_C_f=capacitance, C1_C_f=capacitance)
            return native
        return dict(params)

    def validate(self, params: Mapping[str, Any]) -> None:
        if not isinstance(params, Mapping):
            raise OscillatorBindingError("candidate must be a mapping")
        params = self._native_params(params)
        for name, value in params.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise OscillatorBindingError(f"non-numeric candidate value: {name}")
        result = validate_parameters(params, self.parameter_template)
        if not result["parameter_valid"]:
            raise OscillatorBindingError("; ".join(result["violations"]))

    def serialize(self, params: Mapping[str, Any]) -> str:
        self.validate(params)
        params = self._native_params(params)
        return json.dumps({"schema": "oscillator_native_candidate_v1",
                           "circuit_id": self.circuit_id,
                           "params": [[item.name, float(params[item.name])] for item in self.variables]},
                          separators=(",", ":"), allow_nan=False)

    def deserialize(self, payload: str) -> dict[str, float]:
        raw = json.loads(payload)
        if (raw.get("schema") != "oscillator_native_candidate_v1"
                or raw.get("circuit_id") != self.circuit_id
                or not isinstance(raw.get("params"), list)
                or [pair[0] for pair in raw["params"]] != [v.name for v in self.variables]):
            raise OscillatorBindingError("candidate schema/order/identity mismatch")
        params = {name: value for name, value in raw["params"]}
        self.validate(params)
        return {name: float(value) for name, value in params.items()}

    def candidate_sha256(self, params: Mapping[str, Any]) -> str:
        return hashlib.sha256(self.serialize(params).encode("utf-8")).hexdigest()

    def build_circuit(self, params: Mapping[str, Any]) -> Any:
        """Reuse source-generated PySpice builder; never generate a new topology."""
        self.validate(params)
        params = self._native_params(params)
        path = self.root / "dataset" / self.circuit_id / "topology" / f"{self.circuit_id}.py"
        spec = importlib.util.spec_from_file_location(f"oscillator_{self.circuit_id}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fixture = self.fixture
        kwargs: dict[str, Any] = {}
        for item in self.variables:
            value = float(params[item.name])
            key = f"{item.field}_{item.element}" if item.element.startswith("M") else item.element
            kwargs[key] = value * 1e-6 if item.element.startswith("M") else value
        if self.circuit_id in {"circuit_0673", "circuit_0970"}:
            kwargs["VDD"] = (f"PWL(0 0 {fixture['supply_ramp_s']} {fixture['vdd_v']} "
                             f"{fixture['transient']['end_s']} {fixture['vdd_v']})")
        else:
            kwargs["VDD"] = fixture["vdd_v"]
        if self.circuit_id == "circuit_0970":
            kwargs["NPN_MODEL"] = fixture["model"]["name"]
            model = dict(fixture["model"])
            model_type = "NPN"
        elif self.circuit_id == "circuit_0296":
            kwargs.update(VB1=fixture["vb1_v"], IB1=fixture["ib1_a"],
                          NMOS_MODEL=fixture["nmos_model"]["name"])
            model = dict(fixture["nmos_model"])
            model_type = "NMOS"
        else:
            kwargs["NMOS_MODEL"] = fixture["model"]["name"]
            model = dict(fixture["model"])
            model_type = "NMOS"
        circuit = module.build_circuit(**kwargs)
        circuit.model(model.pop("name"), model_type, **model)
        required = (*self.measurement.output_nodes, *self.measurement.phase_nodes)
        if self.measurement.feedback_node:
            required += (self.measurement.feedback_node,)
        nodes = {str(node).casefold() for node in circuit.node_names}
        if any(node.casefold() not in nodes for node in required):
            raise OscillatorBindingError("required output/feedback node missing from built circuit")
        return circuit


__all__ = ["OscillatorBindingError", "OscillatorCandidateSchema", "OscillatorVariable"]

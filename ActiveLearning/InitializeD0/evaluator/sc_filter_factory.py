"""Source-locked parameterized circuit factories for SC Filter native canaries.

Only device values accepted by the original generated PySpice builder are in
the optimization vector. The reviewed external fixture is fixed separately.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parents[3]
NATIVE_DIAG = ROOT / "ActiveLearning/diagnostics/sc_filter_native_integration_canary_v1"
SOURCES = {
    "circuit_0647": {
        "topology_sha256": "dffcf159bf186e132d0ac607732f0b40b5ab21d822e7cc7186e1ef8f15a81e2c",
        "ideal_sha256": "5f19746afff2ad164fb202ba844b967fc0cd2862ee38cd54f861790a0f8b1fca",
        "space_sha256": "dbb7e5ba70de0d82c9e58e916c9d6a727bc676f61876a106265dce927c551ebf",
        "fixture_sha256": "8f69f939c197b861817fd7048330b5983dcf5dff92b5a6a5a5f07a36c5f49328",
    },
    "circuit_0650": {
        "topology_sha256": "b52531c4c434d6b70d8dc5c2ad5f4ccb396a2494750f507e3a4a69de3e024979",
        "ideal_sha256": "da01aa3627e124d73e14c7eafe12529b9b0d359cea9e6fb1c712de552621ce9b",
        "space_sha256": "6f5ca3049208340292d44503160b4375219c69dccee9dbde19d04054be3d1461",
        "fixture_sha256": "b8cccc5869ef11b44820b11962cbbeae0e7d053b7549d63bbb59ad873fdeb00e",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pulse(clock: Mapping[str, Any], phase: str) -> str:
    return (f"PULSE({clock['low_v']:g} {clock['high_v']:g} "
            f"{clock[f'{phase}_delay_s']:g} {clock['rise_s']:g} {clock['fall_s']:g} "
            f"{clock['high_plateau_s']:g} {clock['period_s']:g})")


class SCFilterParameterizedFactory:
    def __init__(self, circuit_id: str):
        if circuit_id not in SOURCES:
            raise ValueError("unsupported SC Filter native circuit")
        self.circuit_id = circuit_id
        self.root = ROOT / "dataset" / circuit_id
        self.topology_path = self.root / "topology" / f"{circuit_id}.py"
        self.ideal_path = self.root / "simulation/parameter/ideal_param.yaml"
        self.space_path = self.root / "parameters/ideal_design_space.yaml"
        self.fixture_path = (NATIVE_DIAG / "fixture_0647.json" if circuit_id == "circuit_0647"
                             else ROOT / "ActiveLearning/diagnostics/sc_filter_0650_canary_v1/fixture.json")
        pinned = SOURCES[circuit_id]
        for path, expected in ((self.topology_path, pinned["topology_sha256"]),
                               (self.ideal_path, pinned["ideal_sha256"]),
                               (self.space_path, pinned["space_sha256"])):
            if sha256(path) != expected:
                raise ValueError(f"SC Filter source identity mismatch: {path}")
        if "fixture_sha256" in pinned and sha256(self.fixture_path) != pinned["fixture_sha256"]:
            raise ValueError("SC Filter historical fixture identity mismatch")
        self.ideal = yaml.safe_load(self.ideal_path.read_text(encoding="utf-8"))
        self.space = yaml.safe_load(self.space_path.read_text(encoding="utf-8"))
        self.fixture = json.loads(self.fixture_path.read_text(encoding="utf-8"))
        if self.fixture["circuit_id"] != circuit_id or self.fixture["source_topology_sha256"] != pinned["topology_sha256"]:
            raise ValueError("SC Filter fixture/source identity mismatch")
        if circuit_id == "circuit_0647" and self.fixture["ideal_parameters_sha256"] != pinned["ideal_sha256"]:
            raise ValueError("SC Filter nominal values changed")
        if circuit_id == "circuit_0650" and ("VCONT1" in self.fixture or self.fixture["internal_clamps"]):
            raise ValueError("VCONT1 internal clamp or fixture source forbidden")
        spec = importlib.util.spec_from_file_location(f"sc_filter_native_{circuit_id}", self.topology_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot import pinned source topology")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.builder = module.build_circuit
        self.nominal_params, self.parameter_bounds, self.bindings = self._device_contract()
        fixed = self._fixed_arguments(50000.0)
        expected_args = set(inspect.signature(self.builder).parameters)
        if set(self.nominal_params) & set(fixed) or set(self.nominal_params) | set(fixed) != expected_args:
            raise ValueError("builder argument identities do not match physical/fixed contract")

    def _device_contract(self) -> tuple[dict[str, float], dict[str, list[float]], list[dict[str, Any]]]:
        nominal: dict[str, float] = {}
        bounds: dict[str, list[float]] = {}
        bindings: list[dict[str, Any]] = []
        for device, values in self.ideal["device_parameters"].items():
            if device.startswith("C"):
                entries = [(device, "C_F", "C", 1.0)]
            elif device.startswith("M"):
                entries = [(f"W_{device}", "W_um", "W", 1e-6),
                           (f"L_{device}", "L_um", "L", 1e-6)]
            elif device.startswith("R"):
                entries = [(device, "R_ohm", "R", 1.0)]
            else:
                continue  # Q AREA/m are fixed at historical implicit defaults.
            for name, source_key, design_key, factor in entries:
                if name in nominal:
                    raise ValueError(f"duplicate parameter binding: {name}")
                spec = self.space["device_design_space"][device]["parameters"][design_key]
                value = float(values[source_key]) * factor
                low, high = float(spec["minimum"]) * factor, float(spec["maximum"]) * factor
                if not (math.isfinite(value) and low <= value <= high):
                    raise ValueError(f"nominal parameter outside design bounds: {name}")
                nominal[name] = value
                bounds[name] = [low, high]
                bindings.append({"parameter": name, "source": f"{self.ideal_path.relative_to(ROOT)}:{device}.{source_key}",
                                 "target_device": device, "physical_field": design_key,
                                 "unit_conversion_factor": factor, "optimization": True,
                                 "nominal_value_si": value, "bounds_si": [low, high]})
        return nominal, bounds, bindings

    def _fixed_arguments(self, frequency_hz: float) -> dict[str, Any]:
        fixture = self.fixture
        clock = fixture["clock"]
        if self.circuit_id == "circuit_0647":
            half = float(fixture["input_differential_sine_amplitude_v"]) / 2
            common = float(fixture["input_common_mode_v"])
            return {"VDD": float(fixture["vdd_v"]),
                    "VIN1": f"SIN({common:g} {half:g} {frequency_hz:g})",
                    "VIN2": f"SIN({common:g} {-half:g} {frequency_hz:g})",
                    "VCLK1": _pulse(clock, "phi1"), "VCLK2": _pulse(clock, "phi2"),
                    "NMOS_MODEL": "NMOS_IDEAL", "NPN_MODEL": "NPN_IDEAL"}
        common = float(fixture["vin1_common_mode_v"])
        amplitude = float(fixture["vin1_sine_amplitude_v"])
        return {"VDD": float(fixture["vdd_v"]),
                "VIN1": f"SIN({common:g} {amplitude:g} {frequency_hz:g})",
                "VCLK1": _pulse(clock, "phi1"), "VCLK2": _pulse(clock, "phi2"),
                "NMOS_MODEL": "NMOS_IDEAL", "PMOS_MODEL": "PMOS_IDEAL",
                **{name: float(value) for name, value in fixture["bias_v"].items()},
                **{name: float(value) for name, value in fixture["bias_a"].items()}}

    def __call__(self, params: Mapping[str, float], frequency_hz: float):
        if set(params) != set(self.nominal_params):
            raise ValueError("SC Filter physical parameter identity mismatch")
        for name, value in params.items():
            low, high = self.parameter_bounds[name]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"SC Filter physical parameter out of bounds: {name}")
        if not math.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("invalid native probe frequency")
        circuit = self.builder(**self._fixed_arguments(float(frequency_hz)), **params)
        models = self.ideal["model_defaults"]
        mos_models = (("NMOS_IDEAL", "NMOS"),) if self.circuit_id == "circuit_0647" else (
            ("NMOS_IDEAL", "NMOS"), ("PMOS_IDEAL", "PMOS"))
        for model_name, kind in mos_models:
            if model_name in models:
                model = models[model_name]
                circuit.model(model_name, kind, LEVEL=model["level"], VTO=model["VTO_V"],
                              KP=model["KP_uA_per_V2"] * 1e-6, LAMBDA=model["LAMBDA_per_V"])
        if self.circuit_id == "circuit_0647":
            model = models["NPN_IDEAL"]
            circuit.model("NPN_IDEAL", "NPN", IS=model["IS"], BF=model["BF"],
                          VAF=model["VAF"], EG=model["EG"], XTI=model["XTI"])
        deck = str(circuit)
        if self.circuit_id == "circuit_0650" and any(
            line.split()[0].upper() == "VVCONT1" for line in deck.splitlines() if line.strip()
        ):
            raise ValueError("source consistency failure: VCONT1 ideal source")
        return circuit


def reviewed_measurement_config(factory: SCFilterParameterizedFactory) -> dict[str, Any]:
    """Canary-proven observation wiring; physical search intentionally disabled."""
    fixture = factory.fixture
    circuit_id = factory.circuit_id
    sample = fixture["measurement"]["sample_window_relative_s"]
    return {"filter_type": "lowpass" if circuit_id == "circuit_0647" else "highpass",
        "parameter_bounds": factory.parameter_bounds,
        "target_cutoff_frequency_hz": 100000.0 if circuit_id == "circuit_0647" else 200000.0,
        "targets": {},
        "measurement": {
            "clock_period_s": fixture["clock"]["period_s"],
            "sample_window_relative_s": sample,
            "warmup_cycles": fixture["measurement"]["warmup_cycles"],
            "input_nodes": fixture["measurement"].get("input_nodes", ["vin1"]),
            "output_nodes": fixture["measurement"].get("output_nodes", ["vout1"]),
            "clock_expectations": {"vclk1": {"state": "low", "threshold_v": 1.65},
                                   "vclk2": {"state": "high", "threshold_v": 1.65}},
            "alias_safe_max_frequency_hz": 450000.0,
            "required_probe_frequencies_hz": [50000.0],
            "coarse_frequencies_hz": [],
            "frequency_search_range_hz": {"min": 25000.0, "max": 400000.0},
            "measurement_quality": {"residual_ratio_max": 0.05,
                                    "front_back_gain_difference_db_max": 0.1},
            "average_power_enabled": True, "power_cycles": 20,
            "power_interpretation": "ideal_model_limited",
            "supply_sources": [{"name": "VDD", "voltage_trace": "vdd",
                                "current_trace": "i_vdd", "branch_name": "vvdd"}],
        }}

"""Validation utilities for Active Learning D0 initialization."""

from .current_mirror_functional_validator import check_current_mirror_functionality
from .excitation_perturbation_policy import (
    ExcitationPerturbationPolicy,
    resolve_excitation_perturbation_policy,
)
from .parameter_validator import validate_parameters
from .spec_validator import check_meets_spec

__all__ = [
    "LDOFunctionalValidator",
    "FilterLPFFunctionalValidator",
    "ComparatorFunctionalValidator",
    "check_current_mirror_functionality",
    "check_meets_spec",
    "check_opamp_functionality",
    "ExcitationPerturbationPolicy",
    "OpAmpFunctionalValidator",
    "SCIntegratorFunctionalValidator",
    "resolve_excitation_perturbation_policy",
    "validate_parameters",
    "VoltageReferenceValidator",
]


def __getattr__(name):
    """Load OpAmp validation only when requested by the OpAmp provider."""

    if name == "LDOFunctionalValidator":
        from . import ldo_functional_validator

        return getattr(ldo_functional_validator, name)
    if name == "ComparatorFunctionalValidator":
        from . import comparator_functional_validator

        return getattr(comparator_functional_validator, name)
    if name in {"OpAmpFunctionalValidator", "check_opamp_functionality"}:
        from . import opamp_functional_validator

        return getattr(opamp_functional_validator, name)
    if name == "FilterLPFFunctionalValidator":
        from . import filter_lpf_functional_validator

        return getattr(filter_lpf_functional_validator, name)
    if name == "SCIntegratorFunctionalValidator":
        from . import sc_integrator_functional_validator

        return getattr(sc_integrator_functional_validator, name)
    if name == "VoltageReferenceValidator":
        from . import voltage_reference_validator

        return getattr(voltage_reference_validator, name)
    raise AttributeError(name)

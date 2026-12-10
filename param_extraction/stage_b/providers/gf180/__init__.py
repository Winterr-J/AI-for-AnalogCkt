"""Stage B GF180 P1 catalog, compatibility and mapping APIs."""

from .catalog import DEFAULT_CATALOG_PATH, GF180DeviceCatalog, GF180Primitive, load_default_catalog
from .compatibility import (
    CompatibilityResult, CompatibilityStatus, GF180CompatibilityRequest,
    PrimitiveCandidate, resolve_compatibility,
)
from .mapping import ConversionStatus, MappingType, ParameterMapping, mappings_for_family
from .derived_parameterization import (
    AUDITED_DERIVED_PRIMITIVES, DerivedParameterization, DerivedStatus,
    ForwardDiagnostic, ForwardEvaluation, ForwardEvaluationStatus,
    ForwardModelType, InverseUniqueness, evaluate_forward,
)
from .derived_search_space import (
    DerivedGeometryVariable, DerivedImplementationBranch,
    DerivedImplementationSpace, EngineeringGeometryEnvelope,
    FixedImplementationParameter, RejectedDerivedBranch,
    construct_derived_implementation_space,
)
from .numerical_domain import (
    ConditionalConstraint, EvidenceKind, NumericalDomain, NumericalDomainStatus,
    NumericalEvidence, normalize_to_si, resolve_numerical_domain,
)
from .provider import (
    ConditionalBranch, DevicePrimitiveDomain, GF180ConditionalSearchSpace, GF180ConditionalVariable,
    GF180RangeProvider, PrimitiveAssignment, PrimitiveImplementationDomain,
    RejectedBranch,
)

__all__ = [
    "CompatibilityResult", "CompatibilityStatus", "ConversionStatus",
    "DEFAULT_CATALOG_PATH", "GF180CompatibilityRequest", "GF180DeviceCatalog",
    "GF180Primitive", "MappingType", "ParameterMapping", "PrimitiveCandidate",
    "ConditionalConstraint", "EvidenceKind", "NumericalDomain",
    "NumericalDomainStatus", "NumericalEvidence", "normalize_to_si",
    "resolve_numerical_domain",
    "ConditionalBranch", "DevicePrimitiveDomain", "GF180ConditionalSearchSpace",
    "GF180ConditionalVariable", "GF180RangeProvider", "PrimitiveAssignment",
    "PrimitiveImplementationDomain", "RejectedBranch",
    "AUDITED_DERIVED_PRIMITIVES", "DerivedParameterization", "DerivedStatus",
    "ForwardDiagnostic", "ForwardEvaluation", "ForwardEvaluationStatus",
    "ForwardModelType", "InverseUniqueness", "evaluate_forward",
    "DerivedGeometryVariable", "DerivedImplementationBranch",
    "DerivedImplementationSpace", "EngineeringGeometryEnvelope",
    "FixedImplementationParameter", "RejectedDerivedBranch",
    "construct_derived_implementation_space",
    "load_default_catalog", "mappings_for_family", "resolve_compatibility",
]

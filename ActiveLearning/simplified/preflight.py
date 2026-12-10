"""Read-only production admission for Simplified V1; no evaluator invocation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import sys
import time

from ActiveLearning.batch_runner_v2.storage import read_json, sha256_file

# Include the normal runtime path and source-loaded geometry, not only M2 files.
REQUIRED_SOURCE = {
    'ActiveLearning/main.py', 'ActiveLearning/active_learning.py',
    'ActiveLearning/experiment_logging.py', 'ActiveLearning/d0_initialization.py',
    'ActiveLearning/common/mmr.py', 'ActiveLearning/common/parameter_similarity.py',
    'ActiveLearning/inverse_design/inverse_designer.py',
    'ActiveLearning/inverse_design/context_selector.py',
    'ActiveLearning/inverse_design/input_builder.py', 'ActiveLearning/inverse_design/prompt_builder.py',
    'ActiveLearning/inverse_design/llm_client.py',
    'ActiveLearning/real_evaluation/real_evaluator.py',
    'ActiveLearning/onboarding/runtime_provider.py', 'ActiveLearning/onboarding/auto_config.py',
    'ActiveLearning/onboarding/models.py', 'ActiveLearning/focused_profiling.py',
    'ActiveLearning/profiling.py', 'ActiveLearning/InitializeD0/sampling/initial_sampler.py',
    'ActiveLearning/InitializeD0/validation/parameter_validator.py',
    'ActiveLearning/batch_runner_v2/storage.py', 'ActiveLearning/batch_runner_v2/al_process.py',
    'ActiveLearning/batch_runner_v2/simplified.py', 'ActiveLearning/batch_runner_v2/simplified_child.py',
    *('ActiveLearning/simplified/' + name + '.py' for name in
      ['__init__', 'candidate_bank', 'candidate_selector', 'geometry', 'orchestrator', 'preflight']),
}
IDENTITY_FIELDS = (
    'job_id', 'circuit_type', 'circuit_id', 'algorithm', 'attempt_directory',
    'release_id', 'source_manifest_sha256', 'source_set_fingerprint',
    'config_path', 'config_sha256', 'd0_path', 'd0_sha256', 'd0_record_count',
    'parameter_template_sha256', 'target_specs_sha256',
    'topology_path', 'topology_sha256', 'ideal_parameter_path', 'ideal_parameter_sha256',
    'performance_template_path', 'performance_template_sha256',
    'candidate_bank_array_path', 'candidate_bank_metadata_path',
    'candidate_bank_metadata_sha256', 'candidate_bank_identity', 'candidate_bank_sha256',
    'N', 'M', 'q', 'mmr_lambda', 'candidate_bank_seed', 'max_iterations', 'stop_on_meets_spec',
    'dependency_visibility',
)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def resolved(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError('Path must be a nonempty string')
    if os.name == 'posix' and (PureWindowsPath(value).drive or '\\' in value):
        raise ValueError('Windows path is not a production POSIX path')
    path = Path(value)
    return (path if path.is_absolute() else Path(base)/path).resolve()


def attempt_directory(manifest, job):
    return resolved(job['output_root'], manifest['repo_root']) / manifest['batch_id'] / job['job_id'] / 'attempt_001'


def verify_release(manifest):
    release = manifest['release']
    root = Path(manifest['repo_root']).resolve(strict=True)
    path = resolved(release['source_manifest_path'], root)
    if sha256_file(path) != release['source_manifest_sha256']:
        raise ValueError('Source manifest SHA256 mismatch')
    data = read_json(path)
    entries = data.get('files')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Source manifest needs nonempty M4 files list')
    mapping = {}
    for row in entries:
        name, digest = row['path'], row['sha256']
        rel = PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name or name in mapping:
            raise ValueError('Invalid/duplicate source manifest path')
        actual = (root/name).resolve(strict=True)
        if not actual.is_relative_to(root) or sha256_file(actual) != digest:
            raise ValueError(f'Source identity mismatch: {name}')
        mapping[name] = digest
    if not REQUIRED_SOURCE.issubset(mapping):
        raise ValueError('Source manifest missing Simplified production dependencies: '
                         + ', '.join(sorted(REQUIRED_SOURCE-set(mapping))))
    # M4's source-set serializer uses its default ensure_ascii=True.
    fingerprint = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if fingerprint != release['source_set_fingerprint'] or fingerprint != data.get('source_set_sha256'):
        raise ValueError('Source-set fingerprint mismatch')
    return {key: release[key] for key in ('release_id', 'source_manifest_sha256', 'source_set_fingerprint')}


def verify_import_root(root):
    # A manifest for a different checkout cannot certify already-imported code.
    if Path(__file__).resolve() != Path(root)/'ActiveLearning/simplified/preflight.py':
        raise ValueError('Imported implementation is outside the manifest checkout')


def dependency_visibility(circuit_type):
    """Import required packages, resolve the library; never run analysis/API."""
    versions = {}
    for name in ('numpy', 'scipy', 'yaml', 'PySpice', 'openai'):
        module = importlib.import_module(name)
        versions[name] = getattr(module, '__version__', 'unknown')
    routes = {
        'CurrentMirror':('current_mirror_evaluator', 'current_mirror_functional_validator'),
        'OpAmp':('opamp_evaluator', 'opamp_functional_validator'),
        'Comparator':('comparator_evaluator', 'comparator_functional_validator'),
        'Filter':('filter_lpf_evaluator', 'filter_lpf_functional_validator'),
    }
    evaluator, validator = routes[circuit_type]
    for name in ('ActiveLearning.InitializeD0.evaluator.'+evaluator,
                 'ActiveLearning.InitializeD0.validation.'+validator):
        importlib.import_module(name)
    from run.single_stage_amplifier.run_ideal_dataset_simulations import _resolve_ngspice_library
    library, _ = _resolve_ngspice_library(platform.system())
    if not Path(library).is_absolute():
        import ctypes.util
        if not ctypes.util.find_library(library) and not ctypes.util.find_library('ngspice'):
            raise ValueError('ngspice bare library name is not discoverable')
    return {'python': platform.python_version(), 'python_executable':sys.executable, 'packages': versions,
            'evaluator_module':evaluator, 'validator_module':validator,
            'ngspice_shared_library': library, 'check': 'visibility_only_no_physical_analysis'}


def preflight_job(manifest, job, *, claimed_launch_sha256=None):
    """Return a structured receipt; writes nothing, including no output mkdir.

    Only the child may revalidate an existing attempt, by supplying the hash
    of its already-exclusive launch identity, bound to this manifest/job.
    """
    started = time.perf_counter()
    receipt = {'schema_version': 'simplified_preflight_v1', 'job_id': job.get('job_id'),
               'circuit_type': job.get('circuit_type'), 'circuit_id': job.get('circuit_id'),
               'algorithm': 'simplified_v1', 'status': 'SIMPLIFIED_PREFLIGHT_BLOCKED',
               'blocking_reasons': [], 'timestamp': datetime.now(timezone.utc).isoformat()}
    stage = 'source_release'
    try:
        receipt.update(verify_release(manifest))
        root = Path(manifest['repo_root']).resolve(strict=True)
        verify_import_root(root)
        stage = 'runtime_guard'
        from ActiveLearning.simplified.orchestrator import SUPPORTED_TYPES, DEFAULTS, configured_algorithm, validate_settings
        if job['circuit_type'] not in SUPPORTED_TYPES:
            raise ValueError('simplified_v1 unsupported-guard/runtime')
        stage = 'output_identity'
        attempt = attempt_directory(manifest, job)
        receipt['attempt_directory'] = str(attempt)
        if attempt.exists():
            if not claimed_launch_sha256:
                raise ValueError('Attempt identity is already occupied; resume/retry prohibited')
            launch_path = attempt/'launch_identity.json'
            if sha256_file(launch_path) != claimed_launch_sha256:
                raise ValueError('Claimed launch identity hash mismatch')
            launch = read_json(launch_path)
            for key, expected in {'batch_id':manifest['batch_id'], 'job_id':job['job_id'],
                                  'attempt_id':'attempt_001', 'manifest_sha256':manifest['manifest_sha256'],
                                  **{k:receipt[k] for k in ('release_id','source_manifest_sha256','source_set_fingerprint')}}.items():
                if launch.get(key) != expected:
                    raise ValueError(f'Claimed launch identity mismatch: {key}')
        elif claimed_launch_sha256:
            raise ValueError('Claimed attempt does not exist')
        stage = 'config'
        config_path = resolved(job['config_path'], root)
        import yaml
        config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
        if not isinstance(config, dict) or configured_algorithm(config) != 'simplified_v1':
            raise ValueError('Explicit simplified_v1 algorithm required')
        active = config.get('active_learning') or {}
        settings = dict(config.get('simplified') or {})
        for key in ('max_iterations', 'stop_on_meets_spec'):
            if key in active:
                if key in settings and settings[key] != active[key]:
                    raise ValueError(f'Conflicting setting: {key}')
                settings[key] = active[key]
        settings = validate_settings(settings)
        if settings != DEFAULTS:
            raise ValueError('Configuration differs from frozen Simplified production settings')
        data = config.get('data') or {}
        if data.get('initialize_if_missing') is not False:
            raise ValueError('Production AL preflight requires initialize_if_missing=false')
        from ActiveLearning import main as entry
        runtime = entry._runtime_for_config(job['circuit_type'], job['circuit_id'], config_path)
        if (runtime.configuration_id or runtime.circuit_type != job['circuit_type']
                or runtime.circuit_id != job['circuit_id']):
            raise ValueError('Unsupported configuration/runtime identity')
        paths, effective, targets, d0_path = entry._resolve_experiment(
            job['circuit_type'], job['circuit_id'], config_path, runtime)
        if configured_algorithm(effective) != 'simplified_v1':
            raise ValueError('Resolved algorithm differs')
        performance = entry._load_yaml(paths['performance_template'])
        metrics = performance['performance_template']['metrics']
        active_metrics = performance['performance_template']['active_metrics']
        if not isinstance(targets, dict) or not targets:
            raise ValueError('Missing targets')
        for name, spec in targets.items():
            value = spec.get('value')
            if (name not in metrics or name not in active_metrics
                    or metrics[name].get('direction') not in ('maximize','minimize')
                    or spec.get('operator') not in ('<','<=','>','>=','==')
                    or isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value)):
                raise ValueError(f'Invalid target: {name}')
        receipt.update(config_path=str(config_path), config_sha256=sha256_file(config_path),
                       target_specs_sha256=canonical_hash(targets))
        stage = 'd0'
        d0_path = Path(d0_path).resolve(strict=True)
        def reject_constant(value):
            raise ValueError(f'Non-finite JSON constant {value}')
        rows = [json.loads(line, parse_constant=reject_constant)
                for line in d0_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if not rows or any(not isinstance(row, dict) or not isinstance(row.get('params'), dict)
                           or not isinstance(row.get('metrics'), dict) or not isinstance(row.get('status'), dict)
                           or not row.get('sample_id') for row in rows):
            raise ValueError('Invalid/empty measured D0 history')
        if len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate D0 sample IDs')
        for row in rows:
            for key in ('circuit_type','circuit_id'):
                if key in row and row[key] != job[key]:
                    raise ValueError('D0 circuit identity mismatch')
        entry._check_independent_d0(effective, d0_path)
        receipt.update(d0_path=str(d0_path), d0_sha256=sha256_file(d0_path), d0_record_count=len(rows))
        stage = 'parameter_geometry'
        from .geometry import Geometry
        geometry = Geometry(runtime.param_template)
        receipt['parameter_template_sha256'] = geometry.fingerprint
        for label, path in [('topology', runtime.topology_path), ('ideal_parameter',runtime.ideal_parameter_path),
                            ('performance_template',paths['performance_template'])]:
            receipt[label+'_path'] = str(Path(path).resolve(strict=True))
            receipt[label+'_sha256'] = sha256_file(Path(path))
        stage = 'candidate_bank'
        banks = effective.get('candidate_bank') or {}
        array = resolved(banks['array_path'], config_path.parent)
        metadata = resolved(banks['metadata_path'], config_path.parent)
        if array.is_relative_to(attempt) or metadata.is_relative_to(attempt):
            raise ValueError('Production bank must be prepared before the attempt')
        from .candidate_bank import load_candidate_bank
        with load_candidate_bank(runtime.param_template, array, metadata) as bank:
            if bank.metadata['bank_size'] != settings['candidate_bank_size'] or bank.metadata['random_seed'] != settings['candidate_bank_seed']:
                raise ValueError('Bank N/seed mismatch')
            identity = hashlib.sha256(json.dumps(bank.metadata, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        receipt.update(candidate_bank_array_path=str(array), candidate_bank_metadata_path=str(metadata),
                       candidate_bank_identity=identity, candidate_bank_sha256=sha256_file(array),
                       candidate_bank_metadata_sha256=sha256_file(metadata),
                       N=settings['candidate_bank_size'], M=settings['retrieval_shortlist_size'], q=settings['spice_batch_size'],
                       **{k:settings[k] for k in ('mmr_lambda','candidate_bank_seed','max_iterations','stop_on_meets_spec')})
        stage = 'dependency_visibility'
        receipt['dependency_visibility'] = dependency_visibility(job['circuit_type'])
        receipt['status'] = 'SIMPLIFIED_PREFLIGHT_PASS'
    except Exception as error:
        receipt['blocking_reasons'].append({'stage':stage, 'error_type':type(error).__name__, 'message':str(error)})
    receipt['preflight_seconds'] = time.perf_counter()-started
    return receipt


def compare_receipts(saved, current):
    if saved.get('status') != 'SIMPLIFIED_PREFLIGHT_PASS' or current.get('status') != 'SIMPLIFIED_PREFLIGHT_PASS':
        raise ValueError('Successful preflight receipt required')
    for key in IDENTITY_FIELDS:
        if key not in saved or saved[key] != current.get(key):
            raise ValueError(f'Preflight identity changed: {key}')

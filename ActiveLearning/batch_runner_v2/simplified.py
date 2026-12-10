"""One-attempt Simplified production batch. No AL implementation lives here.

CLI: python -B -m ActiveLearning.batch_runner_v2.simplified preflight|run --manifest FILE
Production supervision requires POSIX process groups; Windows is offline-only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .storage import atomic_json, append_jsonl, read_json, sha256_file
from ActiveLearning.simplified.preflight import (
    IDENTITY_FIELDS, attempt_directory, compare_receipts, preflight_job, resolved,
)

COST_FIELDS = (
    'candidate_bank_generation_seconds', 'candidate_bank_load_seconds',
    'inverse_design_seconds', 'candidate_retrieval_seconds', 'mmr_selection_seconds',
    'real_spice_seconds', 'dataset_update_seconds', 'total_seconds',
    'input_tokens', 'output_tokens', 'total_tokens', 'llm_calls', 'llm_token_usage_complete',
)
RESULT_FIELDS = (
    'run_id', 'iterations_completed', 'stop_reason', 'meets_spec', 'total_new_samples',
    'candidate_evaluations', 'candidate_evaluation_successes', 'candidate_evaluation_failures',
    'candidate_bank_identity', 'candidate_bank_size', 'retrieval_shortlist_size',
    'spice_batch_size', 'mmr_lambda', 'candidate_bank_seed', *COST_FIELDS,
)


def exclusive_json(path, value):
    """Never overwrite identity/admission evidence, including untracked files."""
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def load_manifest(path, *, require_receipts=False):
    path = Path(path).resolve(strict=True)
    data = read_json(path)
    if data.get('schema_version') != 'simplified_batch_v1':
        raise ValueError('Expected simplified_batch_v1 manifest')
    def label(value):
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', value):
            raise ValueError('Unsafe/empty batch or job identity')
    label(data['batch_id'])
    root = Path(data['repo_root']).resolve(strict=True)
    if not Path(data['repo_root']).is_absolute() or not Path(data['batch_output_root']).is_absolute():
        raise ValueError('Explicit absolute repository and output roots required')
    data['repo_root'] = str(root)
    data['manifest_path'], data['manifest_sha256'] = str(path), sha256_file(path)
    release = data['release']
    if not isinstance(release.get('release_id'), str) or not release['release_id']:
        raise ValueError('Explicit release_id required')
    for key in ('source_manifest_sha256', 'source_set_fingerprint'):
        if not re.fullmatch('[0-9a-f]{64}', release[key]):
            raise ValueError('Invalid release digest')
    jobs = data['jobs']
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('Explicit nonempty job list required')
    names, attempts, receipts = set(), set(), set()
    for job in jobs:
        label(job['job_id'])
        for key in ('circuit_type', 'circuit_id', 'config_path', 'preflight_receipt_path', 'output_root'):
            if not isinstance(job.get(key), str) or not job[key]:
                raise ValueError('Missing job field: '+key)
        if not Path(job['output_root']).is_absolute():
            raise ValueError('Explicit absolute per-job output_root required')
        timeout = job['timeout_seconds']
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Finite positive timeout_seconds required')
        attempt = attempt_directory(data, job)
        receipt = resolved(job['preflight_receipt_path'], root)
        batch_directory = resolved(data['batch_output_root'],root)/data['batch_id']
        if receipt in receipts or receipt.is_relative_to(attempt) or receipt.is_relative_to(batch_directory):
            raise ValueError('Receipt path is duplicated or overlaps claimed experiment state')
        if job['job_id'] in names or attempt in attempts:
            raise ValueError('Duplicate job/attempt identity')
        names.add(job['job_id']); attempts.add(attempt); receipts.add(receipt)
        if require_receipts and not re.fullmatch('[0-9a-f]{64}', job.get('preflight_receipt_sha256', '')):
            raise ValueError('Freeze successful preflight_receipt_sha256 before launch')
    return data


def saved_receipt(manifest, job):
    path = resolved(job['preflight_receipt_path'], manifest['repo_root'])
    if sha256_file(path) != job['preflight_receipt_sha256']:
        raise ValueError('Frozen preflight receipt checksum mismatch')
    receipt = read_json(path)
    if receipt.get('status') != 'SIMPLIFIED_PREFLIGHT_PASS':
        raise ValueError('Successful preflight receipt required')
    return receipt


def extract_algorithm_result(algorithm, payload):
    """Explicit schemas: native Simplified; legacy branch stays legacy-shaped."""
    if algorithm in ('legacy', 'legacy_v1'):
        record = payload.get('best_or_final_record') or {}
        return {'meets_spec': (record.get('status') or {}).get('meets_spec'),
                'metrics': record.get('metrics'), 'iterations_completed': payload.get('iterations_completed'),
                'stop_reason': payload.get('stop_reason')}
    if algorithm != 'simplified_v1' or payload.get('algorithm') != algorithm:
        raise ValueError('Algorithm/summary schema mismatch')
    if type(payload.get('meets_spec')) is not bool or not payload.get('run_id'):
        raise ValueError('Incomplete native summary')
    for key in ('iterations_completed', 'total_new_samples', 'candidate_evaluations',
                'candidate_evaluation_successes', 'candidate_evaluation_failures'):
        if type(payload.get(key)) is not int or payload[key] < 0:
            raise ValueError('Invalid native counter: '+key)
    if payload['candidate_evaluation_successes']+payload['candidate_evaluation_failures'] != payload['candidate_evaluations']:
        raise ValueError('Native candidate accounting mismatch')
    if payload['total_new_samples'] > payload['candidate_evaluations']:
        raise ValueError('Native persisted/evaluation accounting mismatch')
    maximum, q = payload.get('max_iterations'), payload.get('spice_batch_size')
    if (type(maximum) is not int or type(q) is not int or maximum <= 0 or q <= 0
            or payload['iterations_completed'] > maximum or payload['candidate_evaluations'] > maximum*q):
        raise ValueError('Native physical budget exceeded or undefined')
    for key in COST_FIELDS:
        value = payload.get(key)
        if key == 'llm_token_usage_complete':
            if value is not None and type(value) is not bool:
                raise ValueError('Invalid usage-completeness flag')
        elif value is not None and (isinstance(value,bool) or not isinstance(value,(int,float))
                                     or not math.isfinite(value) or value < 0):
            raise ValueError('Invalid native cost: '+key)
    reason = payload.get('stop_reason')
    if reason in ('max_iterations', 'meets_spec', 'initial_d0_meets_spec'):
        count = payload['iterations_completed'] * payload['spice_batch_size']
        if payload['candidate_evaluations'] != count or payload['total_new_samples'] != count:
            raise ValueError('Completed native round accounting mismatch')
        if payload['meets_spec'] != (reason != 'max_iterations'):
            raise ValueError('Native stopping/success mismatch')
        if reason == 'max_iterations' and payload['iterations_completed'] != payload['max_iterations']:
            raise ValueError('Incomplete max_iterations result')
        if reason == 'initial_d0_meets_spec' and count:
            raise ValueError('Initial D0 success contains new evaluations')
        if reason == 'meets_spec' and not count:
            raise ValueError('AL-added success has no completed AL round')
    result = {key: payload.get(key) for key in RESULT_FIELDS}
    result['initial_d0_success'] = reason == 'initial_d0_meets_spec' and payload['meets_spec']
    result['al_added_success'] = reason == 'meets_spec' and payload['meets_spec']
    return result


def _posix_supervision_available():
    return os.name == 'posix'


def supervise(manifest, job, attempt, launch_sha256):
    """Fixed production child, bounded wait, verified whole-session cleanup."""
    if not _posix_supervision_available():
        raise RuntimeError('Production supervision requires POSIX; Windows supports offline checks only')
    from .al_process import _stop_child, _group_alive
    command = [sys.executable, '-B', '-m', 'ActiveLearning.batch_runner_v2.simplified_child',
               '--manifest', manifest['manifest_path'], '--job-id', job['job_id'],
               '--launch-sha256', launch_sha256]
    started = time.perf_counter()
    atomic_json(attempt/'child_spawn_intent.json', {'command':command, 'timeout_seconds':job['timeout_seconds']})
    with (attempt/'stdout.log').open('wb') as stdout, (attempt/'stderr.log').open('wb') as stderr:
        try:
            process = subprocess.Popen(command, cwd=manifest['repo_root'], stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as error:
            return {'status':'INTERRUPTED_UNCERTAIN', 'exit_code':None,
                    'error_type':type(error).__name__, 'error':str(error),
                    'process_wall_seconds':time.perf_counter()-started}
        status, error_type = 'PROCESS_EXIT_0', None
        try:
            code = process.wait(timeout=job['timeout_seconds'])
            if code != 0:
                status, error_type = 'FAILED', 'ChildExitError'
            if _group_alive(process.pid):
                status = 'FAILED' if _stop_child(process) else 'INTERRUPTED_UNCERTAIN'
                error_type = 'UnexpectedDescendants'
        except subprocess.TimeoutExpired:
            status = 'TIMEOUT' if _stop_child(process) else 'INTERRUPTED_UNCERTAIN'
            code, error_type = process.poll(), 'TimeoutExpired'
        except BaseException:
            cleaned = _stop_child(process)
            atomic_json(attempt/'child_cleanup.json', {'exit_confirmed':cleaned, 'exit_code':process.poll()})
            raise
        atomic_json(attempt/'child_cleanup.json', {'exit_confirmed':status != 'INTERRUPTED_UNCERTAIN',
                                                  'exit_code':code})
    return {'status':status, 'exit_code':code, 'error_type':error_type,
            'process_wall_seconds':time.perf_counter()-started}


def claim_attempt(manifest, job, receipt):
    attempt = attempt_directory(manifest, job)
    attempt.mkdir(parents=True, exist_ok=False)
    identity = {key:receipt[key] for key in IDENTITY_FIELDS}
    identity.update(batch_id=manifest['batch_id'], attempt_id='attempt_001',
                    manifest_sha256=manifest['manifest_sha256'],
                    preflight_receipt_sha256=job['preflight_receipt_sha256'])
    exclusive_json(attempt/'launch_identity.json', identity)
    return attempt, sha256_file(attempt/'launch_identity.json')


def collect_summary(attempt, receipt, *, completed):
    context = read_json(attempt/'run_context.json')
    directory = Path(context['run_directory']).resolve(strict=True)
    if not directory.is_relative_to(attempt.resolve()/'al_runs'):
        raise ValueError('Run directory escaped claimed attempt')
    path = directory/'summary.json'
    payload = read_json(path)
    for key in ('circuit_type','circuit_id','run_id'):
        expected = context['run_id'] if key == 'run_id' else receipt[key]
        if payload.get(key) != expected:
            raise ValueError('Native summary identity mismatch: '+key)
    for short, key in [('N','candidate_bank_size'),('M','retrieval_shortlist_size'),('q','spice_batch_size'),
                       ('mmr_lambda','mmr_lambda'),('candidate_bank_seed','candidate_bank_seed'),
                       ('max_iterations','max_iterations'),('stop_on_meets_spec','stop_on_meets_spec')]:
        if payload.get(key) != receipt[short]:
            raise ValueError('Native summary frozen setting mismatch: '+key)
    initial = payload.get('stop_reason') == 'initial_d0_meets_spec'
    if payload.get('candidate_bank_identity') != (None if initial else receipt['candidate_bank_identity']):
        # An error before loading the bank may legitimately have no identity.
        if completed or payload.get('candidate_bank_identity') is not None:
            raise ValueError('Native summary bank identity mismatch')
    result = extract_algorithm_result('simplified_v1', payload)
    result['native_candidate_bank_identity'] = result.pop('candidate_bank_identity')
    if completed and payload.get('stop_reason') not in ('max_iterations','meets_spec','initial_d0_meets_spec'):
        raise ValueError('Exit zero with non-completed algorithm outcome')
    if completed:
        done = read_json(attempt/'child_completion.json')
        if done.get('summary_sha256') != sha256_file(path) or done.get('run_id') != context['run_id']:
            raise ValueError('Missing/mismatched child completion evidence')
    result.update(summary_path=str(path), summary_sha256=sha256_file(path))
    return result


def aggregate(manifest, rows):
    completed = [r for r in rows if r['status'] == 'PROCESS_EXIT_0']
    costs = {}
    for key in (*COST_FIELDS, 'preflight_seconds', 'process_wall_seconds'):
        if key == 'llm_token_usage_complete':
            continue
        known = [r[key] for r in rows if isinstance(r.get(key), (float,int)) and not isinstance(r[key],bool)]
        costs[key] = {'reported_sum':sum(known) if known else None,
                      'known_jobs':len(known), 'unknown_jobs':len(rows)-len(known)}
    return {'schema_version':'simplified_batch_results_v1', 'batch_id':manifest['batch_id'],
            'algorithm':'simplified_v1', 'manifest_sha256':manifest['manifest_sha256'],
            'jobs_requested':len(manifest['jobs']), 'jobs_recorded':len(rows),
            'status_counts':{s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},
            'initial_d0_success':sum(r.get('initial_d0_success') is True for r in completed),
            'al_added_success':sum(r.get('al_added_success') is True for r in completed),
            'completed_without_success':sum(r.get('meets_spec') is False for r in completed),
            'costs':costs, 'rows':rows}


def run_batch(path, *, _executor=None):
    manifest = load_manifest(path, require_receipts=True)
    batch = resolved(manifest['batch_output_root'], manifest['repo_root'])/manifest['batch_id']
    batch.mkdir(parents=True, exist_ok=False)  # Atomic claim; no retry or resume.
    exclusive_json(batch/'batch_identity.json', {'manifest_sha256':manifest['manifest_sha256'],
                                               'manifest_path':manifest['manifest_path']})
    rows = []
    for job in manifest['jobs']:
        row = dict.fromkeys((*IDENTITY_FIELDS, *RESULT_FIELDS, 'summary_path','summary_sha256',
                             'process_wall_seconds','preflight_seconds','d0_sample_count'))
        row.update(batch_id=manifest['batch_id'], job_id=job['job_id'], attempt_id='attempt_001',
                   algorithm='simplified_v1', circuit_type=job['circuit_type'], circuit_id=job['circuit_id'],
                   status='PREFLIGHT_BLOCKED', exit_code=None, error_type=None)
        row.update({key:manifest['release'][key] for key in ('release_id','source_manifest_sha256','source_set_fingerprint')})
        attempt = None
        try:
            saved = saved_receipt(manifest, job)
            row.update({key:saved.get(key) for key in IDENTITY_FIELDS})
            fresh = preflight_job(manifest, job)
            row['preflight_seconds'] = fresh['preflight_seconds']
            compare_receipts(saved, fresh)
            row.update({key:fresh[key] for key in IDENTITY_FIELDS})
            row['d0_sample_count'] = fresh['d0_record_count']
            row.update(candidate_bank_size=fresh['N'], retrieval_shortlist_size=fresh['M'],
                       spice_batch_size=fresh['q'])
            attempt, launch_hash = claim_attempt(manifest, job, fresh)
            row['status'] = 'FAILED'
            append_jsonl(batch/'events.jsonl', {'job_id':job['job_id'], 'event':'launch_claimed',
                                               'attempt_directory':str(attempt), 'launch_sha256':launch_hash})
            process = (_executor or supervise)(manifest, job, attempt, launch_hash)
            if process.get('status') not in ('PROCESS_EXIT_0','FAILED','TIMEOUT','INTERRUPTED_UNCERTAIN'):
                raise ValueError('Unknown supervised process status')
            row.update(process)
            if row['status']=='PROCESS_EXIT_0' and row.get('exit_code') != 0:
                raise ValueError('Process status/exit mismatch')
            try:
                row.update(collect_summary(attempt, fresh, completed=row['status']=='PROCESS_EXIT_0'))
            except Exception as error:
                row['summary_error'] = str(error)
                if row['status']=='PROCESS_EXIT_0':
                    row.update(status='FAILED', error_type=type(error).__name__)
        except Exception as error:
            row.update(error_type=type(error).__name__, error=str(error))
        except BaseException as error:
            row.update(status='INTERRUPTED_UNCERTAIN', error_type=type(error).__name__)
            rows.append(row)
            atomic_json(batch/'batch_results.json', aggregate(manifest, rows))
            raise
        rows.append(row)
        append_jsonl(batch/'events.jsonl', {'job_id':job['job_id'], 'event':'attempt_finished', 'status':row['status']})
        atomic_json(batch/'batch_results.json', aggregate(manifest, rows))
        if row['status']=='INTERRUPTED_UNCERTAIN':
            # Unknown surviving physical process is not safe for the next job.
            break
    return aggregate(manifest, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight','run'))
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args(argv)
    if args.action == 'run':
        result = run_batch(args.manifest)
        print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
        return 0 if result['status_counts']=={'PROCESS_EXIT_0':result['jobs_requested']} else 1
    try:
        manifest = load_manifest(args.manifest)
    except Exception as error:
        print(json.dumps({'status':'SIMPLIFIED_PREFLIGHT_BLOCKED','blocking_reasons':[
            {'stage':'manifest','error_type':type(error).__name__,'message':str(error)}]}))
        print('SIMPLIFIED_PREFLIGHT_BLOCKED')
        return 2
    passed = True
    for job in manifest['jobs']:
        receipt = preflight_job(manifest, job)
        destination = resolved(job['preflight_receipt_path'], manifest['repo_root'])
        # Writing this requested receipt is the only preflight output; no run state.
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            exclusive_json(destination, receipt)
        except Exception as error:
            receipt['status']='SIMPLIFIED_PREFLIGHT_BLOCKED'
            receipt['blocking_reasons'].append({'stage':'receipt_output','error_type':type(error).__name__,
                                                'message':str(error)})
        print(json.dumps(receipt, ensure_ascii=False))
        print(receipt['status'])
        passed &= receipt['status']=='SIMPLIFIED_PREFLIGHT_PASS'
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())

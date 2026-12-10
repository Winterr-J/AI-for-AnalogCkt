"""Fixed supervised wrapper around the public configured production entry."""
from __future__ import annotations

import argparse
from pathlib import Path

from .storage import atomic_json, read_json, sha256_file
from .simplified import load_manifest, saved_receipt, exclusive_json
from ActiveLearning.simplified.preflight import (
    IDENTITY_FIELDS, attempt_directory, compare_receipts, preflight_job,
)


def run_child(manifest_path, job_id, launch_sha256):
    manifest = load_manifest(manifest_path, require_receipts=True)
    job = next(j for j in manifest['jobs'] if j['job_id']==job_id)
    attempt = attempt_directory(manifest, job)
    launch_path = attempt/'launch_identity.json'
    if sha256_file(launch_path) != launch_sha256:
        raise ValueError('Launch identity checksum mismatch')
    launch = read_json(launch_path)
    saved = saved_receipt(manifest, job)
    fresh = preflight_job(manifest, job, claimed_launch_sha256=launch_sha256)
    compare_receipts(saved, fresh)
    for key in IDENTITY_FIELDS:
        if launch.get(key) != fresh[key]:
            raise ValueError('Launch/preflight mismatch: '+key)
    if launch.get('preflight_receipt_sha256') != job['preflight_receipt_sha256']:
        raise ValueError('Launch receipt mismatch')
    # A directly repeated child command cannot re-enter the paid production API.
    exclusive_json(attempt/'child_execution_claim.json', {'launch_sha256':launch_sha256})
    from ActiveLearning.main import run_configured_active_learning
    def capture(context):
        directory = Path(context['run_directory']).resolve()
        if not directory.is_relative_to(attempt/'al_runs'):
            raise ValueError('Production run escaped claimed output root')
        exclusive_json(attempt/'run_context.json', {'run_id':context['run_id'], 'run_directory':str(directory)})
    try:
        run_configured_active_learning(
            job['circuit_type'], job['circuit_id'], config_path=fresh['config_path'],
            runs_root=attempt/'al_runs', require_existing_d0=True,
            expected_config_sha256=fresh['config_sha256'], expected_d0_sha256=fresh['d0_sha256'],
            run_context_callback=capture)
        # Bind a completed result to the same inputs/source as admission.
        compare_receipts(saved, preflight_job(manifest, job, claimed_launch_sha256=launch_sha256))
        context = read_json(attempt/'run_context.json')
        summary = Path(context['run_directory'])/'summary.json'
        atomic_json(attempt/'child_completion.json', {'run_id':context['run_id'],
                                                     'summary_sha256':sha256_file(summary)})
    except BaseException as error:
        atomic_json(attempt/'child_failure.json', {'error_type':type(error).__name__, 'message':str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--launch-sha256', required=True)
    args = parser.parse_args(argv)
    run_child(args.manifest, args.job_id, args.launch_sha256)


if __name__ == '__main__':
    main()

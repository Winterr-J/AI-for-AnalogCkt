"""Synthetic production wiring only: never launch AL/SPICE/provider children."""
from contextlib import ExitStack
from contextlib import redirect_stdout
import hashlib
import json
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from ActiveLearning.simplified import preflight as pf
from ActiveLearning.simplified.orchestrator import DEFAULTS
from ActiveLearning.batch_runner_v2 import simplified as batch
from ActiveLearning.batch_runner_v2.simplified_child import run_child
from ActiveLearning.batch_runner_v2.storage import atomic_json, read_json, sha256_file

ORIGINAL_IMPORT_ROOT = pf.verify_import_root


class ProductionWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd(), prefix='_m45_test_')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.repo = self.base/'repo'
        self.repo.mkdir()
        mapping = {}
        for name in sorted(pf.REQUIRED_SOURCE):
            path = self.repo/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# synthetic source\n', encoding='utf-8')
            mapping[name] = sha256_file(path)
        self.source = self.base/'source.json'
        fingerprint = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',',':')).encode()).hexdigest()
        atomic_json(self.source, {'files':[{'path':n,'sha256':h} for n,h in mapping.items()],
                                  'source_set_sha256':fingerprint})
        self.template = {'optimization_space':{'variables':['X']}, 'parameters':[
            {'name':'X','variable_type':'continuous','nominal_value':1.,
             'admissible_range':{'lower':.1,'upper':3.,'scale':'linear'}}]}
        self.targets = {'metric':{'operator':'>=','value':1.}}
        self.performance = self.repo/'performance.yaml'
        self.performance.write_text(yaml.safe_dump({'performance_template':{
            'active_metrics':['metric'], 'metrics':{'metric':{'direction':'maximize'}}}}), encoding='utf-8')
        self.topology, self.parameters = self.repo/'topology.py', self.repo/'params.json'
        self.topology.write_text('# synthetic topology', encoding='utf-8')
        self.parameters.write_text('{}', encoding='utf-8')
        self.array, self.metadata = self.repo/'bank.npy', self.repo/'bank.json'
        self.array.write_bytes(b'synthetic array placeholder; loader is mocked')
        self.bank_meta = {'bank_size':1_000_000,'random_seed':42,'synthetic':True}
        atomic_json(self.metadata, self.bank_meta)
        self.payload = {'schema_version':'simplified_batch_v1','batch_id':'synthetic_B1',
            'repo_root':str(self.repo),'batch_output_root':str(self.base/'batches'),
            'release':{'release_id':'synthetic_release','source_manifest_path':str(self.source),
                       'source_manifest_sha256':sha256_file(self.source),'source_set_fingerprint':fingerprint}, 'jobs':[]}
        for index in range(2):
            config = {'circuit_type':'OpAmp','circuit_id':f'synthetic_{index}',
                      'active_learning':{'algorithm':'simplified_v1','max_iterations':5,'stop_on_meets_spec':True},
                      'simplified':dict(DEFAULTS),'data':{'initialize_if_missing':False},
                      'target_specs':self.targets,
                      'candidate_bank':{'array_path':str(self.array),'metadata_path':str(self.metadata)}}
            path = self.repo/f'config_{index}.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            d0 = self.repo/f'd0_{index}.jsonl'
            d0.write_text(json.dumps({'sample_id':'d0_000','source':'initial_d0',
                                     'params':{'X':1.},'metrics':{'metric':.5},
                                     'status':{'parameter_valid':True,'simulation_valid':True,'functional_valid':True}})+'\n')
            self.payload['jobs'].append({'job_id':f'job_{index}','circuit_type':'OpAmp','circuit_id':f'synthetic_{index}',
                'config_path':str(path),'preflight_receipt_path':str(self.base/f'receipt_{index}.json'),
                'output_root':str(self.base/'outputs'),'timeout_seconds':30})
        self.path = self.base/'batch.json'
        self.save_manifest()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(pf,'verify_import_root'))  # fake checkout, not a release claim
        stack.enter_context(patch.object(pf,'dependency_visibility', return_value={'synthetic':True}))
        stack.enter_context(patch('ActiveLearning.main._runtime_for_config', side_effect=self.runtime))
        stack.enter_context(patch('ActiveLearning.main._resolve_experiment', side_effect=self.resolve))
        stack.enter_context(patch('ActiveLearning.main._check_independent_d0'))
        self.loader = stack.enter_context(patch('ActiveLearning.simplified.candidate_bank.load_candidate_bank'))
        self.loader.return_value.__enter__.return_value = SimpleNamespace(metadata=self.bank_meta)
        # Any accidental physical/LLM/generation call fails the test.
        for name in ('evaluate_selected_candidate','propose_inverse_design_seed','generate_candidate_bank'):
            stack.enter_context(patch('ActiveLearning.simplified.orchestrator.'+name,
                                     side_effect=AssertionError('forbidden '+name)))
        stack.enter_context(patch('ActiveLearning.main.initialize_configured_d0', side_effect=AssertionError('forbidden D0')))

    def runtime(self, circuit_type, circuit_id, path):
        return SimpleNamespace(configuration_id=None,circuit_type=circuit_type,circuit_id=circuit_id,
                               param_template=self.template,topology_path=self.topology,
                               ideal_parameter_path=self.parameters)

    def resolve(self, circuit_type, circuit_id, path, runtime):
        config = yaml.safe_load(Path(path).read_text())
        number = self.payload['jobs'].index(next(j for j in self.payload['jobs'] if j['circuit_id']==circuit_id))
        return {'config':Path(path),'performance_template':self.performance}, config, config['target_specs'], self.repo/f'd0_{number}.jsonl'

    def save_manifest(self):
        atomic_json(self.path,self.payload)
        self.manifest = batch.load_manifest(self.path)

    def receipt(self, number=0):
        return pf.preflight_job(self.manifest,self.manifest['jobs'][number])

    def freeze(self):
        for number, job in enumerate(self.payload['jobs']):
            receipt = self.receipt(number)
            self.assertEqual(receipt['status'],'SIMPLIFIED_PREFLIGHT_PASS',receipt)
            path = Path(job['preflight_receipt_path'])
            atomic_json(path,receipt)
            job['preflight_receipt_sha256'] = sha256_file(path)
        self.save_manifest()

    def config_change(self, mutator):
        path = Path(self.payload['jobs'][0]['config_path'])
        config = yaml.safe_load(path.read_text())
        mutator(config)
        path.write_text(yaml.safe_dump(config), encoding='utf-8')

    def fake_child(self, manifest, job, attempt, launch_hash, *, reason='max_iterations', missing_usage=False):
        launch = read_json(attempt/'launch_identity.json')
        self.assertEqual(sha256_file(attempt/'launch_identity.json'),launch_hash)
        self.assertEqual(launch['manifest_sha256'],manifest['manifest_sha256'])
        directory = attempt/'al_runs'/'synthetic_run'
        directory.mkdir(parents=True)
        initial = reason=='initial_d0_meets_spec'
        iterations = 0 if initial else (1 if reason=='meets_spec' else 5)
        count = iterations*5
        summary = {**DEFAULTS,'algorithm':'simplified_v1','circuit_type':job['circuit_type'],
                   'circuit_id':job['circuit_id'],'run_id':'synthetic_run',
                   'iterations_completed':iterations,'stop_reason':reason,'meets_spec':reason!='max_iterations',
                   'total_new_samples':count,'candidate_evaluations':count,
                   'candidate_evaluation_successes':count,'candidate_evaluation_failures':0,
                   'candidate_bank_identity':None if initial else launch['candidate_bank_identity'],
                   **{key:1. for key in batch.COST_FIELDS if key.endswith('_seconds')},
                   'input_tokens':None if missing_usage else 10,'output_tokens':None if missing_usage else 5,
                   'total_tokens':None if missing_usage else 15,'llm_calls':iterations,
                   'llm_token_usage_complete':not missing_usage}
        atomic_json(directory/'summary.json',summary)
        atomic_json(attempt/'run_context.json',{'run_id':'synthetic_run','run_directory':str(directory)})
        atomic_json(attempt/'child_completion.json',{'run_id':'synthetic_run','summary_sha256':sha256_file(directory/'summary.json')})
        return {'status':'PROCESS_EXIT_0','exit_code':0,'error_type':None,'process_wall_seconds':2.}

    def test_valid_preflight_is_read_only_and_complete(self):
        before = {str(p):sha256_file(p) for p in self.base.rglob('*') if p.is_file()}
        receipt = self.receipt()
        self.assertEqual(receipt['status'],'SIMPLIFIED_PREFLIGHT_PASS',receipt)
        self.assertTrue(set(pf.IDENTITY_FIELDS).issubset(receipt))
        self.assertEqual(receipt['N'],1_000_000)
        self.assertEqual(before,{str(p):sha256_file(p) for p in self.base.rglob('*') if p.is_file()})

    def test_wrong_algorithm_blocked(self):
        self.config_change(lambda c:c['active_learning'].update(algorithm='legacy_v1'))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_unsupported_type_blocked_before_runtime(self):
        self.manifest['jobs'][0]['circuit_type']='SampleHold'
        with patch('ActiveLearning.main._runtime_for_config',side_effect=AssertionError('must not construct')):
            self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_special_configuration_guard_blocked(self):
        runtime = self.runtime('OpAmp','synthetic_0',None)
        runtime.configuration_id='frozen_guard'
        with patch('ActiveLearning.main._runtime_for_config',return_value=runtime):
            self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'config')

    def test_missing_d0_blocked(self):
        (self.repo/'d0_0.jsonl').unlink()
        self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'d0')

    def test_truncated_d0_blocked(self):
        (self.repo/'d0_0.jsonl').write_text('{')
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_d0_circuit_conflict_blocked(self):
        path = self.repo/'d0_0.jsonl'
        row = json.loads(path.read_text()); row['circuit_id']='other'
        path.write_text(json.dumps(row))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_incompatible_bank_blocked(self):
        self.loader.side_effect=ValueError('geometry mismatch')
        self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'candidate_bank')

    def test_wrong_bank_size_and_seed_blocked(self):
        for key,value in [('bank_size',100),('random_seed',43)]:
            previous=self.bank_meta[key]
            self.bank_meta[key]=value
            self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')
            self.bank_meta[key]=previous

    def test_missing_bank_blocked(self):
        self.array.unlink()
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_frozen_settings_all_enforced(self):
        for key,value in [('candidate_bank_size',999_999),('retrieval_shortlist_size',4999),
                          ('spice_batch_size',4),('mmr_lambda',.6),('candidate_bank_seed',43)]:
            with self.subTest(key=key):
                self.config_change(lambda c:c['simplified'].update({key:value}))
                self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')
                self.config_change(lambda c:c['simplified'].update(DEFAULTS))

    def test_frozen_stopping_enforced(self):
        self.config_change(lambda c:c['active_learning'].update(stop_on_meets_spec=False))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_noncontinuous_template_blocked(self):
        self.template['parameters'][0]['variable_type']='discrete'
        self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'parameter_geometry')

    def test_occupied_attempt_blocked(self):
        pf.attempt_directory(self.manifest,self.manifest['jobs'][0]).mkdir(parents=True)
        self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'output_identity')

    def test_missing_targets_blocked(self):
        self.config_change(lambda c:c.update(target_specs={}))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_invalid_target_blocked(self):
        self.config_change(lambda c:c.update(target_specs={'unknown':{'operator':'>=','value':1}}))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_initialize_if_missing_blocked(self):
        self.config_change(lambda c:c['data'].update(initialize_if_missing=True))
        self.assertEqual(self.receipt()['status'],'SIMPLIFIED_PREFLIGHT_BLOCKED')

    def test_two_successful_jobs_and_all_cost_fields(self):
        self.freeze()
        result=batch.run_batch(self.path,_executor=self.fake_child)
        self.assertEqual(result['status_counts'],{'PROCESS_EXIT_0':2})
        self.assertEqual(result['completed_without_success'],2)
        for row in result['rows']:
            self.assertTrue(set(batch.COST_FIELDS).issubset(row))
            self.assertIs(row['meets_spec'],False)
            self.assertEqual(row['candidate_evaluations'],25)
            self.assertIsNotNone(row['candidate_bank_identity'])
        stored=read_json(self.base/'batches'/'synthetic_B1'/'batch_results.json')
        self.assertEqual(stored,result)

    def test_failure_does_not_block_second_job(self):
        self.freeze()
        def execute(manifest,job,attempt,digest):
            if job['job_id']=='job_0':
                return {'status':'FAILED','exit_code':3,'error_type':'ChildExitError','process_wall_seconds':1.}
            return self.fake_child(manifest,job,attempt,digest)
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual([r['status'] for r in result['rows']],['FAILED','PROCESS_EXIT_0'])
        self.assertIsNone(result['rows'][0]['total_tokens'])

    def test_initial_d0_success_separate_from_al_added(self):
        self.freeze()
        def execute(m,j,a,h):
            return self.fake_child(m,j,a,h,reason='initial_d0_meets_spec' if j['job_id']=='job_0' else 'meets_spec')
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual((result['initial_d0_success'],result['al_added_success']),(1,1))
        self.assertEqual(result['rows'][0]['total_new_samples'],0)
        self.assertIsNotNone(result['rows'][0]['candidate_bank_identity'])
        self.assertIsNone(result['rows'][0]['native_candidate_bank_identity'])

    def test_missing_tokens_stay_unknown_in_row_and_aggregation(self):
        self.freeze()
        result=batch.run_batch(self.path,_executor=lambda m,j,a,h:self.fake_child(m,j,a,h,missing_usage=True))
        self.assertIsNone(result['rows'][0]['total_tokens'])
        self.assertEqual(result['costs']['total_tokens'],{'reported_sum':None,'known_jobs':0,'unknown_jobs':2})

    def test_timeout_is_not_retried_and_second_job_runs(self):
        self.freeze()
        calls=[]
        def execute(m,j,a,h):
            calls.append(j['job_id'])
            if len(calls)==1:
                return {'status':'TIMEOUT','exit_code':-9,'error_type':'TimeoutExpired','process_wall_seconds':30.}
            return self.fake_child(m,j,a,h)
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual(calls,['job_0','job_1'])
        self.assertEqual(result['rows'][0]['status'],'TIMEOUT')

    def test_uncertain_cleanup_stops_new_launches(self):
        self.freeze()
        execute=Mock(return_value={'status':'INTERRUPTED_UNCERTAIN','exit_code':None,'error_type':'UnverifiedOrphan'})
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual(execute.call_count,1)
        self.assertEqual(result['jobs_recorded'],1)

    def test_duplicate_batch_refuses_before_second_execution(self):
        self.freeze()
        batch.run_batch(self.path,_executor=self.fake_child)
        execute=Mock(side_effect=AssertionError('no repeat'))
        with self.assertRaises(FileExistsError):
            batch.run_batch(self.path,_executor=execute)
        execute.assert_not_called()

    def test_launch_identity_never_overwritten(self):
        self.freeze()
        job=self.manifest['jobs'][0]
        receipt=batch.saved_receipt(self.manifest,job)
        attempt,_=batch.claim_attempt(self.manifest,job,receipt)
        before=sha256_file(attempt/'launch_identity.json')
        with self.assertRaises(FileExistsError):
            batch.claim_attempt(self.manifest,job,receipt)
        self.assertEqual(sha256_file(attempt/'launch_identity.json'),before)

    def test_source_file_change_blocks_all_launches(self):
        self.freeze()
        (self.repo/'ActiveLearning/main.py').write_text('# drift')
        execute=Mock(side_effect=AssertionError('no launch'))
        result=batch.run_batch(self.path,_executor=execute)
        execute.assert_not_called()
        self.assertEqual(result['status_counts'],{'PREFLIGHT_BLOCKED':2})

    def test_manifest_file_checksum_change_blocks(self):
        self.source.write_text('{}')
        self.assertEqual(self.receipt()['blocking_reasons'][0]['stage'],'source_release')

    def test_config_changed_since_receipt_blocks(self):
        self.freeze()
        self.config_change(lambda c:c.update(note='drift'))
        execute=Mock(side_effect=self.fake_child)
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual(result['rows'][0]['status'],'PREFLIGHT_BLOCKED')
        self.assertEqual(execute.call_count,1)

    def test_bank_bytes_changed_since_receipt_blocks_all_launches(self):
        self.freeze()
        self.array.write_bytes(b'changed array')
        execute=Mock(side_effect=AssertionError('no launch'))
        result=batch.run_batch(self.path,_executor=execute)
        execute.assert_not_called()
        self.assertEqual(result['status_counts'],{'PREFLIGHT_BLOCKED':2})

    def test_preflight_cli_writes_only_requested_receipts_and_refuses_overwrite(self):
        stream=StringIO()
        with redirect_stdout(stream):
            self.assertEqual(batch.main(['preflight','--manifest',str(self.path)]),0)
        self.assertIn('SIMPLIFIED_PREFLIGHT_PASS',stream.getvalue())
        before=sha256_file(Path(self.payload['jobs'][0]['preflight_receipt_path']))
        with redirect_stdout(StringIO()) as blocked:
            self.assertEqual(batch.main(['preflight','--manifest',str(self.path)]),1)
        self.assertIn('SIMPLIFIED_PREFLIGHT_BLOCKED',blocked.getvalue())
        self.assertEqual(before,sha256_file(Path(self.payload['jobs'][0]['preflight_receipt_path'])))
        self.assertFalse((self.base/'batches').exists())
        self.assertFalse((self.base/'outputs').exists())

    def test_invalid_manifest_cli_emits_structured_block(self):
        self.payload['schema_version']='wrong'
        atomic_json(self.path,self.payload)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(batch.main(['preflight','--manifest',str(self.path)]),2)
        self.assertIn('SIMPLIFIED_PREFLIGHT_BLOCKED',output.getvalue())
        self.assertIn('manifest',output.getvalue())

    def test_receipt_must_not_occupy_attempt_state(self):
        self.payload['jobs'][0]['preflight_receipt_path']=str(
            pf.attempt_directory(self.manifest,self.manifest['jobs'][0])/'preflight.json')
        atomic_json(self.path,self.payload)
        with self.assertRaises(ValueError):
            batch.load_manifest(self.path)

    def test_import_root_check_rejects_another_checkout(self):
        # Directly exercise the actual guard despite this fixture's outer patch.
        with self.assertRaises(ValueError):
            ORIGINAL_IMPORT_ROOT(self.repo)

    def test_zero_exit_with_missing_native_summary_is_failed(self):
        self.freeze()
        result=batch.run_batch(self.path,_executor=lambda *a:{'status':'PROCESS_EXIT_0','exit_code':0})
        self.assertEqual(result['status_counts'],{'FAILED':2})

    def test_partial_round_failure_retains_counts_and_costs_without_completion(self):
        self.freeze()
        def execute(m,j,a,h):
            self.fake_child(m,j,a,h)
            path=a/'al_runs'/'synthetic_run'/'summary.json'
            payload=read_json(path)
            payload.update(stop_reason='error',meets_spec=False,iterations_completed=0,
                           total_new_samples=2,candidate_evaluations=3,
                           candidate_evaluation_successes=2,candidate_evaluation_failures=1)
            atomic_json(path,payload)
            return {'status':'FAILED','exit_code':1,'error_type':'EvaluatorException'}
        result=batch.run_batch(self.path,_executor=execute)
        row=result['rows'][0]
        self.assertEqual((row['iterations_completed'],row['total_new_samples'],row['candidate_evaluations']),(0,2,3))
        self.assertEqual(row['total_tokens'],15)
        self.assertEqual(result['al_added_success'],0)
        self.assertEqual(result['status_counts'],{'FAILED':2})

    def test_invalid_native_counters_or_nonfinite_cost_fail_closed(self):
        self.freeze()
        def execute(m,j,a,h):
            outcome=self.fake_child(m,j,a,h)
            path=a/'al_runs'/'synthetic_run'/'summary.json'
            payload=read_json(path)
            if j['job_id']=='job_0':
                payload['candidate_evaluation_successes']=999
            else:
                payload['total_seconds']=float('nan')
            path.write_text(json.dumps(payload))
            return outcome
        result=batch.run_batch(self.path,_executor=execute)
        self.assertEqual(result['status_counts'],{'FAILED':2})

    def test_unverified_timeout_cleanup_is_uncertain(self):
        attempt=self.base/'supervisor'; attempt.mkdir()
        process=Mock(pid=321)
        process.wait.side_effect=subprocess.TimeoutExpired('fake',1)
        process.poll.return_value=None
        with patch.object(batch,'_posix_supervision_available',return_value=True), \
             patch.object(batch.subprocess,'Popen',return_value=process), \
             patch('ActiveLearning.batch_runner_v2.al_process._stop_child',return_value=False):
            result=batch.supervise(self.manifest,self.manifest['jobs'][0],attempt,'synthetic')
        self.assertEqual(result['status'],'INTERRUPTED_UNCERTAIN')

    def test_dependency_changes_since_admission_block_launch(self):
        self.freeze()
        with patch.object(pf,'dependency_visibility',return_value={'different_environment':True}):
            execute=Mock(side_effect=AssertionError('no launch'))
            result=batch.run_batch(self.path,_executor=execute)
        execute.assert_not_called()
        self.assertEqual(result['status_counts'],{'PREFLIGHT_BLOCKED':2})

    def test_legacy_parser_is_separate_and_native_does_not_fabricate_record(self):
        legacy={'iterations_completed':2,'stop_reason':'max_iterations',
                'best_or_final_record':{'status':{'meets_spec':False},'metrics':{'gain':2}}}
        self.assertEqual(batch.extract_algorithm_result('legacy_v1',legacy),
                         {'meets_spec':False,'metrics':{'gain':2},'iterations_completed':2,'stop_reason':'max_iterations'})
        with self.assertRaises(ValueError):
            batch.extract_algorithm_result('simplified_v1',legacy)

    def test_child_calls_public_production_entry_and_refuses_reentry(self):
        self.freeze()
        job=self.manifest['jobs'][0]
        saved=batch.saved_receipt(self.manifest,job)
        attempt,digest=batch.claim_attempt(self.manifest,job,saved)
        def production(circuit_type,circuit_id,**kwargs):
            self.assertEqual((circuit_type,circuit_id),('OpAmp','synthetic_0'))
            self.assertIs(kwargs['require_existing_d0'],True)
            self.assertEqual(kwargs['expected_d0_sha256'],saved['d0_sha256'])
            self.assertEqual(kwargs['expected_config_sha256'],saved['config_sha256'])
            directory=kwargs['runs_root']/'public_run'
            directory.mkdir(parents=True)
            kwargs['run_context_callback']({'run_id':'public_run','run_directory':directory})
            atomic_json(directory/'summary.json',{'synthetic':True})
        with patch('ActiveLearning.main.run_configured_active_learning',side_effect=production) as entry:
            run_child(self.path,job['job_id'],digest)
            self.assertEqual(entry.call_count,1)
            with self.assertRaises(FileExistsError):
                run_child(self.path,job['job_id'],digest)
            self.assertEqual(entry.call_count,1)
        self.assertTrue((attempt/'child_completion.json').is_file())

    def test_child_rechecks_source_before_public_entry(self):
        self.freeze()
        job=self.manifest['jobs'][0]
        _,digest=batch.claim_attempt(self.manifest,job,batch.saved_receipt(self.manifest,job))
        (self.repo/'ActiveLearning/main.py').write_text('# drift')
        with patch('ActiveLearning.main.run_configured_active_learning') as entry:
            with self.assertRaises(ValueError):
                run_child(self.path,job['job_id'],digest)
            entry.assert_not_called()

    def test_fake_process_supervisor_timeout_cleans_group(self):
        attempt=self.base/'supervisor'; attempt.mkdir()
        process=Mock(pid=321)
        process.wait.side_effect=subprocess.TimeoutExpired('fake',1)
        process.poll.return_value=-9
        with patch.object(batch,'_posix_supervision_available',return_value=True), patch.object(batch.subprocess,'Popen',return_value=process), \
             patch('ActiveLearning.batch_runner_v2.al_process._stop_child',return_value=True) as cleanup:
            result=batch.supervise(self.manifest,self.manifest['jobs'][0],attempt,'synthetic')
        self.assertEqual(result['status'],'TIMEOUT')
        cleanup.assert_called_once_with(process)


if __name__=='__main__':
    unittest.main()

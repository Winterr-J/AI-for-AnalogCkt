"""Synthetic V1.1 negative-context tests; frozen V1 is the prompt oracle."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from ActiveLearning.inverse_design.context_selector import (
    select_recent_simulation_failures, select_inverse_design_context, select_best_known_anchor)
from ActiveLearning.inverse_design.input_builder import build_inverse_design_input
from ActiveLearning.inverse_design.prompt_builder import build_inverse_design_prompt
from ActiveLearning.inverse_design.inverse_designer import propose_inverse_design_seed

ROOT=Path(__file__).resolve().parents[2]
TEMPLATE={'optimization_space':{'variables':['BIAS']},'parameters':[
    {'name':'BIAS','variable_type':'continuous','nominal_value':1.,
     'admissible_range':{'lower':.1,'upper':3.}}]}
TARGETS={'current_error':{'operator':'<=','value':.1}}


def valid():
    return {'sample_id':'d0_0','source':'initial_d0','params':{'BIAS':1.},
            'metrics':{'current_error':.2},'status':{
                'parameter_valid':True,'simulation_valid':True,'functional_feasible':True}}


def failure(index):
    return {'sample_id':f'al_{index}','source':'active_learning_query',
            'params':{'BIAS':index/10},'metrics':{'current_error':None},
            'diagnostics':{'verbose':'must not appear'},'functional_checks':{'x':False},
            'status':{'parameter_valid':True,'simulation_valid':False,'functional_valid':False}}


def payload(records, circuit_type='CurrentMirror'):
    result = build_inverse_design_input(
        select_inverse_design_context(records,TARGETS,k=5,parameter_template=TEMPLATE),
        {'circuit_type':circuit_type,'circuit_id':'synthetic'},TEMPLATE,TARGETS,
        select_best_known_anchor(records,TARGETS))
    failures=select_recent_simulation_failures(records)
    if circuit_type=='CurrentMirror' and failures:
        result['failure_context']=failures
    return result


def frozen_module(name):
    raw=subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}',
        'show',f'simplified-ideal-al-v1:ActiveLearning/inverse_design/{name}.py'],cwd=ROOT,
        env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')})
    namespace={'__file__':str(ROOT/f'ActiveLearning/inverse_design/{name}.py'),
               '__name__':'frozen_v1_oracle'}
    exec(compile(raw,namespace['__file__'],'exec'),namespace)
    return namespace


class CurrentMirrorFailureContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_input=staticmethod(frozen_module('input_builder')['build_inverse_design_input'])
        cls.old_prompt=staticmethod(frozen_module('prompt_builder')['build_inverse_design_prompt'])

    def old_payload(self, records, circuit_type):
        return self.old_input(
            select_inverse_design_context(records,TARGETS,k=5,parameter_template=TEMPLATE),
            {'circuit_type':circuit_type,'circuit_id':'synthetic'},TEMPLATE,TARGETS,
            select_best_known_anchor(records,TARGETS))

    def test_round_one_payload_and_prompt_equal_frozen_v1(self):
        before=self.old_payload([valid()],'CurrentMirror')
        after=payload([valid()])
        self.assertNotIn('failure_context',after)
        self.assertEqual(before,after)
        self.assertEqual(self.old_prompt(before),build_inverse_design_prompt(after))

    def test_previous_round_five_failures_are_compact_and_preserved(self):
        records=[valid()]+[failure(i) for i in range(1,6)]
        context=payload(records)['failure_context']
        self.assertEqual(context,[{'sample_id':f'al_{i}','params':{'BIAS':i/10},
                                   'simulation_valid':False} for i in range(1,6)])
        encoded=json.dumps(context)
        for absent in ('metrics','null','status','diagnostics','functional_checks','must not appear'):
            self.assertNotIn(absent,encoded)
        prompt=build_inverse_design_prompt(payload(records))
        self.assertIn('Recent simulation-invalid points are negative evidence.',prompt)
        self.assertIn('Do not interpret failed points as performance measurements.',prompt)
        self.assertEqual(json.loads(prompt.splitlines()[-1])['failure_context'],context)

    def test_only_latest_five_in_append_order(self):
        self.assertEqual([r['sample_id'] for r in select_recent_simulation_failures(
            [failure(i) for i in range(1,13)])],['al_8','al_9','al_10','al_11','al_12'])

    def test_exact_source_and_literal_boolean_eligibility(self):
        records=[]
        for key,value in [('source','initial_d0'),('parameter_valid',False),
                          ('parameter_valid',1),('simulation_valid',None),
                          ('simulation_valid',True),('simulation_valid',0)]:
            row=failure(1)
            if key=='source':row[key]=value
            else:row['status'][key]=value
            records.append(row)
        self.assertEqual(select_recent_simulation_failures(records),[])

    def test_failures_never_contaminate_positive_context_or_anchor(self):
        base=payload([valid()]); extended=payload([valid()]+[failure(i) for i in range(1,7)])
        for key in ('best_known_anchor','context_samples'):
            self.assertEqual(base[key],extended[key])
        self.assertEqual(extended['best_known_anchor']['sample_id'],'d0_0')
        self.assertEqual([s['sample_id'] for s in extended['context_samples']],['d0_0'])

    def test_generic_other_types_equal_frozen_v1_even_with_failures(self):
        records=[valid()]+[failure(i) for i in range(1,6)]
        for circuit_type in ('OpAmp','Comparator','Filter'):
            with self.subTest(circuit_type=circuit_type):
                before=self.old_payload(records,circuit_type)
                after=payload(records,circuit_type)
                self.assertEqual(before,after)
                self.assertNotIn('failure_context',after)
                self.assertEqual(self.old_prompt(before),build_inverse_design_prompt(after))

    def test_failure_copy_does_not_mutate_history(self):
        records=[failure(1)]; original=deepcopy(records)
        context=select_recent_simulation_failures(records)
        context[0]['params']['BIAS']=999
        self.assertEqual(records,original)

    def test_public_inverse_path_receives_negative_context_with_mock_client(self):
        records=[valid()]+[failure(i) for i in range(1,6)]
        prompts=[]
        def fake_client(prompt):
            prompts.append(prompt)
            return json.dumps({'x_seed':{'BIAS':1.1}})
        with patch('ActiveLearning.inverse_design.inverse_designer.call_inverse_design_llm',
                   side_effect=AssertionError('external call forbidden')):
            result=propose_inverse_design_seed(records,{'circuit_type':'CurrentMirror'},
                TEMPLATE,TARGETS,llm_client=fake_client)
        self.assertTrue(result['parameter_valid'])
        self.assertEqual(result['best_known_anchor']['sample_id'],'d0_0')
        self.assertEqual(len(json.loads(prompts[0].splitlines()[-1])['failure_context']),5)

    def test_prompt_ignores_negative_field_for_other_types(self):
        data=payload([valid()],'OpAmp')
        before=build_inverse_design_prompt(data)
        data['failure_context']=select_recent_simulation_failures([failure(1)])
        self.assertEqual(before,build_inverse_design_prompt(data))


if __name__=='__main__':
    unittest.main()

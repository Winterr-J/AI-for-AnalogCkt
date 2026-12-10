"""Reproducible, selected offline tests. All temporary files stay on this volume."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SUITES = [
    'ActiveLearning.tests.test_source_release',
    'ActiveLearning.tests.test_simplified_production',
    'ActiveLearning.tests.test_simplified_orchestrator',
    'ActiveLearning.tests.test_simplified_candidate_bank',
    'ActiveLearning.tests.test_simplified_candidate_selector',
    'tests.test_mmr', 'tests.test_mmr_incremental',
    'tests.test_batch_runner_v2',
    'tests.test_batch_runner_v2_b2a.B2AIntegrationTests.test_production_adapter_wires_frozen_inputs_and_dedicated_output',
    'tests.test_active_learning',
]


class EvidenceResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.evidence=[]

    def addSuccess(self,test):
        super().addSuccess(test)
        self.evidence.append({'node_id':test.id(),'status':'PASS'})

    def addFailure(self,test,error):
        super().addFailure(test,error)
        self.evidence.append({'node_id':test.id(),'status':'FAIL','detail':self._exc_info_to_string(error,test)})

    def addError(self,test,error):
        super().addError(test,error)
        self.evidence.append({'node_id':test.id(),'status':'ERROR','detail':self._exc_info_to_string(error,test)})

    def addSkip(self,test,reason):
        super().addSkip(test,reason)
        self.evidence.append({'node_id':test.id(),'status':'SKIP','reason':reason})


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    output=parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT))
    previous_temp = tempfile.tempdir
    previous_bytecode = os.environ.get('PYTHONDONTWRITEBYTECODE')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    started=time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='_m45_regression_') as directory:
            tempfile.tempdir=directory
            suite=unittest.TestLoader().loadTestsFromNames(SUITES)
            result=unittest.TextTestRunner(verbosity=2,resultclass=EvidenceResult).run(suite)
    finally:
        tempfile.tempdir=previous_temp
        if previous_bytecode is None:
            os.environ.pop('PYTHONDONTWRITEBYTECODE',None)
        else:
            os.environ['PYTHONDONTWRITEBYTECODE']=previous_bytecode
    evidence={'scope':'synthetic/mock only; no real AL/SPICE/LLM','python':sys.executable,
              'python_version':sys.version,'suites':SUITES,'tests_run':result.testsRun,
              'failures':len(result.failures),'errors':len(result.errors),'skips':len(result.skipped),
              'elapsed_seconds':time.perf_counter()-started,'per_test':result.evidence}
    (output/'offline_test_results.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    raise SystemExit(main())

"""Synthetic-only round-complete execution and routing regression tests."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from ActiveLearning import main
from ActiveLearning.simplified import orchestrator as module
from ActiveLearning.tests.test_simplified_candidate_bank import template

INFO = {"circuit_type": "OpAmp", "circuit_id": "synthetic_only"}
TARGETS = {"metric": {"operator": "<=", "value": 1.}}
PERFORMANCE = {"performance_template": {"active_metrics": ["metric"]}}
SETTINGS = {"candidate_bank_size": 80, "retrieval_shortlist_size": 15,
            "spice_batch_size": 5, "max_iterations": 2}
SEED = {"P": 10., "N": -10., "Z": 0.}


def initial():
    return [{"sample_id": "d0_000", "params": SEED, "metrics": {"metric": 2.},
             "status": {"parameter_valid": True, "simulation_valid": True,
                        "functional_valid": True, "meets_spec": False}}]


class OrchestratorTests(unittest.TestCase):
    def run_fake(self, directory, *, win_at=None, invalid_at=None, crash_at=None,
                 records=None, settings=None, no_usage=False, reject_function_at=None, **kwargs):
        seen_history, calls = [], []
        def fake_llm(prompt, *, usage_log, usage_context):
            if not no_usage:
                usage_log.append({**usage_context, "input_tokens": 11, "output_tokens": 3,
                                  "total_tokens": 14, "model": "synthetic_fake"})
            return "unused"
        def inverse(history, *_args, llm_client, **_kwargs):
            seen_history.append(deepcopy(history))
            llm_client("synthetic inverse only")
            return {"x_seed": SEED, "parameter_valid": True, "inverse_context": []}
        def evaluate(candidate, *_args, **_kwargs):
            calls.append(deepcopy(candidate))
            number = len(calls)
            if number == crash_at:
                raise RuntimeError("synthetic evaluation failure")
            valid = number != invalid_at
            win = number == win_at
            return {"sample_id": candidate["candidate_id"], "source": "active_learning_query",
                    "params": candidate["params"], "normalized_params": candidate["normalized_params"],
                    "metrics": {"metric": .5 if win else 2. if valid else None},
                    "status": {"parameter_valid": True, "simulation_valid": valid,
                               "functional_valid": valid and number != reject_function_at, "meets_spec": win},
                    "failure_reasons": [] if valid else ["synthetic_returned_invalid"]}
        with patch.object(module, "propose_inverse_design_seed", side_effect=inverse), \
             patch.object(module, "evaluate_selected_candidate", side_effect=evaluate), \
             patch("ActiveLearning.active_learning.predict_candidate_performance", side_effect=AssertionError("Prediction forbidden")), \
             patch("ActiveLearning.active_learning.select_next_candidate", side_effect=AssertionError("Acquisition forbidden")), \
             patch("ActiveLearning.active_learning.expand_candidates", side_effect=AssertionError("Expansion forbidden")):
            result = module.run_simplified_active_learning(
                initial() if records is None else records, INFO, template(), PERFORMANCE, TARGETS,
                None, output_dir=directory, settings={**SETTINGS, **(settings or {})},
                llm_client=fake_llm, run_id="synthetic", **kwargs)
        return result, calls, seen_history

    def test_two_rounds_history_exclusions_returned_invalid_and_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            result, calls, histories = self.run_fake(directory, invalid_at=1)
            self.assertEqual(len(histories), 2)
            self.assertEqual([len(h) for h in histories], [1,6])
            self.assertEqual(result["iterations_completed"], 2)
            self.assertEqual(result["candidate_evaluations"], 10)
            self.assertEqual(result["total_new_samples"], 10)
            self.assertEqual(result["candidate_evaluation_successes"], 9)
            self.assertEqual(result["candidate_evaluation_failures"], 1)
            self.assertEqual(len({c["bank_index"] for c in calls}), 10)
            self.assertEqual(result["stop_reason"], "max_iterations")
            self.assertEqual(result["llm_calls"], 2)
            self.assertEqual((result["input_tokens"], result["output_tokens"], result["total_tokens"]), (22,6,28))
            self.assertTrue(result["llm_token_usage_complete"])
            for key in module.TIMERS:
                self.assertGreaterEqual(result[key], 0.)
            self.assertEqual(result["candidate_bank_load_seconds"], 0.)
            self.assertGreater(result["candidate_bank_generation_seconds"], 0.)
            for key in module.TIMERS[2:]:
                self.assertEqual(result[key], sum(r["timing"][key] for r in result["round_log"]))
            self.assertNotIn("performance_prediction_seconds", result)
            self.assertNotIn("acquisition_seconds", result)
            self.assertEqual([c["evaluation_index"] for c in calls], list(range(1,11)))
            measured = result["records"][1:]
            self.assertEqual(len({r["sample_id"] for r in measured}), 10)
            self.assertEqual([r["candidate_position"] for r in measured], [1,2,3,4,5]*2)
            snapshot = json.loads((Path(directory)/"config_snapshot.json").read_text())
            self.assertEqual(snapshot["candidate_bank"]["identity"], result["candidate_bank_identity"])
            self.assertEqual(len((Path(directory)/"evaluations.jsonl").read_text().splitlines()),10)

    def test_candidate_two_success_finishes_all_five_then_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            result, calls, _ = self.run_fake(directory, win_at=2)
            self.assertEqual(len(calls), 5)
            self.assertEqual(result["iterations_completed"],1)
            self.assertEqual(result["stop_reason"],"meets_spec")
            self.assertTrue(result["meets_spec"])
            self.assertEqual(result["success_sample_id"], result["records"][2]["sample_id"])
            self.assertEqual(result["success_metrics"], {"metric":.5})
            self.assertEqual(result["round_log"][0]["round_success_sample_id"],result["success_sample_id"])

    def test_stop_disabled_keeps_success_and_runs_second_round(self):
        with tempfile.TemporaryDirectory() as directory:
            result, calls, _ = self.run_fake(directory, win_at=2, settings={"stop_on_meets_spec": False})
            self.assertEqual(len(calls),10)
            self.assertTrue(result["meets_spec"])
            self.assertEqual(result["stop_reason"],"max_iterations")

    def test_numeric_meets_cannot_bypass_functional_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            result,calls,_ = self.run_fake(directory,win_at=2,reject_function_at=2,settings={"max_iterations":1})
            self.assertEqual(len(calls),5)
            self.assertFalse(result["meets_spec"])
            self.assertEqual(result["stop_reason"],"max_iterations")

    def test_d0_success_skips_bank_inverse_selection_and_evaluation(self):
        history=initial(); history[0]["metrics"]["metric"] = .5
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(module,"generate_candidate_bank", side_effect=AssertionError("bank forbidden")), \
             patch.object(module,"select_candidates", side_effect=AssertionError("selection forbidden")):
            result,calls,seen=self.run_fake(directory,records=history)
            self.assertEqual((result["iterations_completed"],len(calls),len(seen)),(0,0,0))
            self.assertEqual(result["stop_reason"],"initial_d0_meets_spec")
            self.assertIsNone(result["candidate_bank_identity"])
            self.assertEqual(result["total_tokens"],0)
            self.assertFalse(history[0]["status"]["meets_spec"])

    def test_feasible_d0_with_stop_disabled_still_reports_global_success(self):
        history=initial();history[0]["metrics"]["metric"] = .5
        with tempfile.TemporaryDirectory() as directory:
            result,calls,_=self.run_fake(directory,records=history,settings={"stop_on_meets_spec":False,"max_iterations":1})
            self.assertEqual(len(calls),5)
            self.assertTrue(result["meets_spec"])
            self.assertEqual(result["success_sample_id"],"d0_000")

    def test_completed_records_survive_exception_and_error_is_reraised(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,"synthetic evaluation failure"):
                self.run_fake(directory, crash_at=3)
            root=Path(directory)
            self.assertEqual(len((root/"active_learning_records.jsonl").read_text().splitlines()),3)
            self.assertEqual(len((root/"evaluations.jsonl").read_text().splitlines()),2)
            summary=json.loads((root/"summary.json").read_text())
            self.assertEqual((summary["iterations_completed"],summary["candidate_evaluations"],
                              summary["candidate_evaluation_successes"],summary["candidate_evaluation_failures"]),(0,3,2,1))
            self.assertEqual(summary["stop_reason"],"error")
            partial=json.loads((root/"round_in_progress.json").read_text())
            self.assertEqual(len(partial["evaluated_records"]),2)

    def test_missing_usage_is_unknown_and_existing_run_cannot_reexecute(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _, _=self.run_fake(directory,no_usage=True,settings={"max_iterations":1})
            self.assertEqual(result["llm_calls"],1)
            self.assertIsNone(result["total_tokens"])
            self.assertFalse(result["llm_token_usage_complete"])
            with self.assertRaises(FileExistsError):
                self.run_fake(directory)

    def test_bank_reused_and_mismatched_bank_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); first=root/"first"; second=root/"second"; third=root/"third"
            result,_,_=self.run_fake(first,settings={"max_iterations":1})
            kwargs={"bank_path": first/"candidate_bank.npy", "bank_metadata_path":first/"candidate_bank.meta.json"}
            with patch.object(module,"generate_candidate_bank",side_effect=AssertionError("regeneration forbidden")):
                loaded,_,_=self.run_fake(second,settings={"max_iterations":1},**kwargs)
            self.assertEqual(result["candidate_bank_identity"],loaded["candidate_bank_identity"])
            self.assertEqual(loaded["candidate_bank_generation_seconds"],0.)
            self.assertGreater(loaded["candidate_bank_load_seconds"],0.)
            before=kwargs["bank_path"].read_bytes()
            with self.assertRaisesRegex(ValueError,"N/seed"):
                self.run_fake(third,settings={"candidate_bank_seed":43},**kwargs)
            self.assertEqual(kwargs["bank_path"].read_bytes(),before)

    def test_guard_settings_and_discrete_fail_closed(self):
        for settings in ({"candidate_bank_size":2},{"spice_batch_size":16},{"mmr_lambda":2},
                         {"max_iterations":0},{"stop_on_meets_spec":1},{"unknown":1}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                module.validate_settings({**SETTINGS,**settings})
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,"unsupported-guard"):
                module.run_simplified_active_learning(initial(),{**INFO,"circuit_type":"SCAmplifier"},
                    template(),PERFORMANCE,TARGETS,None,output_dir=directory)
            spec=template();spec["parameters"][0]["variable_type"]="discrete"
            with self.assertRaisesRegex(ValueError,"continuous"):
                module.run_simplified_active_learning(initial(),INFO,spec,PERFORMANCE,TARGETS,None,output_dir=directory)


class RoutingTests(unittest.TestCase):
    def test_configured_entry_runs_new_loop_with_frozen_d0_and_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            d0=root/"d0.jsonl"; d0.write_text(json.dumps(initial()[0])+"\n")
            original=d0.read_bytes()
            performance=root/"performance.yaml";performance.write_text(yaml.safe_dump(PERFORMANCE))
            config={"active_learning":{"algorithm":"simplified_v1","max_iterations":1},
                    "simplified":{k:v for k,v in SETTINGS.items() if k != "max_iterations"},
                    "data":{"d0_mode":"reuse","initialize_if_missing":False}}
            path=root/"config.yaml";path.write_text(yaml.safe_dump(config))
            runtime=SimpleNamespace(param_template=template(),configuration_id=None,
                                    circuit_type="OpAmp",circuit_id="synthetic_only")
            def inverse(records,*args,**kwargs):
                return {"x_seed":SEED,"parameter_valid":True}
            def evaluate(candidate,*args,**kwargs):
                return {"sample_id":candidate["candidate_id"],"source":"active_learning_query",
                        "params":candidate["params"],"metrics":{"metric":2.},
                        "status":{"parameter_valid":True,"simulation_valid":True,
                                  "functional_valid":True,"meets_spec":False}}
            with patch.object(main,"_resolve_experiment",return_value=(
                    {"config":path,"performance_template":performance},config,TARGETS,d0)), \
                 patch.object(main,"_configured_circuit_info",return_value=INFO), \
                 patch.object(main,"_load_adapter",return_value=None), \
                 patch.object(main,"_runtime_for_config",return_value=runtime), \
                 patch.object(main,"_print_autoconfig_summary"), \
                 patch.object(module,"propose_inverse_design_seed",side_effect=inverse), \
                 patch.object(module,"evaluate_selected_candidate",side_effect=evaluate), \
                 patch.object(main,"initialize_configured_d0",side_effect=AssertionError("D0 generation forbidden")), \
                 patch.object(main,"run_active_learning",side_effect=AssertionError("legacy loop forbidden")):
                result=main.run_configured_active_learning("OpAmp","synthetic_only",config_path=path,
                                                         runtime_config=runtime,runs_root=root/"runs")
                bare=main.run_configured_active_learning("OpAmp","synthetic_only",
                                                        runtime_config=runtime,runs_root=root/"bare_runs")
                terminal=StringIO()
                with redirect_stdout(terminal):
                    cli=main.main(['--circuit-type','OpAmp','--circuit-id','synthetic_only',
                                   '--config',str(path),'--runs-root',str(root/'cli_runs')])
            self.assertEqual(result["algorithm"],"simplified_v1")
            self.assertEqual(bare["algorithm"],"simplified_v1")
            self.assertEqual(cli["algorithm"],"simplified_v1")
            self.assertEqual(json.loads(terminal.getvalue())["candidate_evaluations"],5)
            self.assertEqual(result["candidate_evaluations"],5)
            self.assertEqual(d0.read_bytes(),original)
            snapshot=next((root/"runs").rglob("config_snapshot.json"))
            saved=json.loads(snapshot.read_text())
            self.assertEqual(saved["data"]["resolved_d0_path"],str(d0.resolve()))
            self.assertTrue(saved["candidate_bank"]["identity"])

    def test_explicit_and_unknown_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"config.yaml"
            path.write_text(yaml.safe_dump({"active_learning":{"algorithm":"simplified_v1"}}))
            with patch.object(module,"run_configured_simplified",return_value={"routed":True}) as route:
                self.assertEqual(main.run_configured_active_learning("OpAmp","synthetic",config_path=path),{"routed":True})
                route.assert_called_once()
            path.write_text(yaml.safe_dump({"active_learning":{"algorithm":"typo"}}))
            with self.assertRaisesRegex(ValueError,"Unsupported Active Learning algorithm"):
                main.run_configured_active_learning("OpAmp","synthetic",config_path=path)

    def test_legacy_defaults_and_explicit_value_keep_old_path(self):
        for active in ({}, {"algorithm":"legacy_v1"}, {"algorithm":"legacy"}):
            self.assertNotEqual(module.configured_algorithm({"active_learning":active}),"simplified_v1")
        # Stop just inside the original path before AutoConfig or physical work.
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"config.yaml";path.write_text("active_learning: {}\n")
            with patch.object(main,"_runtime_for_config",side_effect=RuntimeError("legacy path reached")), \
                 patch.object(module,"run_configured_simplified",side_effect=AssertionError("wrong route")):
                with self.assertRaisesRegex(RuntimeError,"legacy path reached"):
                    main.run_configured_active_learning("OpAmp","synthetic",config_path=path)

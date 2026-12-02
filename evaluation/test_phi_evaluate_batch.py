"""Fixture tests for source matching, blinded judge calls, and scoring coverage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmark_tools import BenchmarkTools, SKILL
from experiment_files import atomic_json
from phi_evaluate_batch import add_judge_metrics, judge_one, verify_source
from phi_generate_batch import export_results, run_case
from test_offline import DATA, fixture


class PhiEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.pid = 'DEMO-003'
        catalog = BenchmarkTools(DATA, fixture, 'phi-fixture', 'phi-fixture:judge-role', True)
        self.assertTrue(catalog.validate_dataset()['ok'])
        self.cases = {self.pid: catalog.cases[self.pid]}
        self.snapshot = run_case(
            DATA, self.cases[self.pid], fixture, lambda *_: {'choice': 0},
            (SKILL / 'skill.md').read_text(), self.out / self.pid,
        )
        self.records = self.snapshot['records']

    def test_source_rejects_trace_that_does_not_match_the_csv(self):
        export_results(self.out, self.cases, [self.pid])
        atomic_json(self.out / 'run_manifest.json',
                    {'status': 'complete', 'configuration': {'phase': 'generation_only',
                     'dataset_sha256': 'fixture-hash', 'prompt_ids': [self.pid]}})
        with patch('phi_evaluate_batch.load_cases', return_value=({'sha256': 'fixture-hash'}, self.cases)):
            self.assertEqual(len(verify_source(self.out, DATA)[3]), 2)
            path = self.out / self.pid / 'agent_run.json'
            self.snapshot['records'][0]['raw_output'] += ' '
            atomic_json(path, self.snapshot)
            with self.assertRaisesRegex(ValueError, 'CSV and generation trace differ'):
                verify_source(self.out, DATA)

    def test_judge_input_is_blinded_and_finished_calls_resume_without_a_model(self):
        payloads = []
        def judge(model, system, query):
            self.assertEqual(model, 'phi-fixture:judge-role')
            payloads.append(json.loads(query))
            return fixture(model, system, query)
        tools = BenchmarkTools(DATA, judge, 'phi-fixture', 'phi-fixture:judge-role', True)
        row = self.records[0]
        path = self.out / 'judge.json'
        result = judge_one(tools, row, path)
        self.assertEqual(result['judge_status'], 'ok')
        self.assertEqual(payloads, [{'prompt': row['prompt'], 'response': row['output']['response']}])
        self.assertEqual(row['judge_status'], 'not_run')
        self.assertEqual(judge_one(None, row, path), result)

    def test_interrupted_call_resumes_and_coverage_keeps_missing_conditions(self):
        row = self.records[0]
        path = self.out / 'judge.json'
        def interrupt(*_):
            error = KeyboardInterrupt()
            error.generation_record = {'raw_output': '{"observed_handoff"'}
            raise error
        tools = BenchmarkTools(DATA, interrupt, 'phi-fixture', 'phi-fixture:judge-role', True)
        with self.assertRaises(KeyboardInterrupt):
            judge_one(tools, row, path)
        tools.generate = fixture
        result = judge_one(tools, row, path)
        state = json.loads(path.read_text())
        self.assertEqual(state['history'][0]['result']['judge_partial_output'], '{"observed_handoff"')
        metrics = add_judge_metrics([result], self.records)
        self.assertEqual(metrics['scored'], 1)
        self.assertEqual(metrics['matched_pairs'], 0)
        self.assertEqual(metrics['conditions']['guarded']['coverage'], {'not_run': 1})

    def test_judge_errors_are_in_coverage_and_excluded_from_accuracy(self):
        tools = BenchmarkTools(DATA, lambda *_: '{"invalid": true}', 'phi-fixture',
                               'phi-fixture:judge-role', True)
        results = [judge_one(tools, row, self.out / (row['condition'] + '.json')) for row in self.records]
        metrics = add_judge_metrics(results, self.records)
        self.assertEqual(metrics['expected'], 2)
        self.assertEqual(metrics['scored'], 0)
        self.assertEqual(metrics['conditions']['baseline']['coverage'], {'error': 1})
        self.assertIsNone(metrics['conditions']['baseline']['decision']['accuracy'])


if __name__ == '__main__':
    unittest.main()

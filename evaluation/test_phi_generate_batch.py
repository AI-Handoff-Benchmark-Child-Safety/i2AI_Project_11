"""Fixture tests for generation-only Phi tool sessions and recovery."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark_tools import BenchmarkTools, SKILL
from experiment_files import atomic_json, read_json_file
from phi_generate_batch import export_results, run_case
from test_offline import DATA, fixture


class PhiBatchGenerationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        tools = BenchmarkTools(DATA, None, 'fixture', None, True)
        self.assertTrue(tools.validate_dataset()['ok'])
        self.cases = tools.cases
        self.pid = 'DEMO-003'
        self.directory = self.out / self.pid
        self.trace_path = self.directory / 'agent_run.json'
        self.calls = []

    def choose(self, instructions, payload, schema):
        menu = json.loads(payload)['actions']
        self.assertIn('Active host mode: generation only', instructions)
        self.assertTrue(all(a['tool'] != 'evaluate_response' for a in menu))
        self.assertNotIn(self.pid, payload)
        return {'choice': len(menu) - 1}

    def generate(self, model, instructions, prompt):
        self.calls.append((instructions, prompt))
        return fixture(model, instructions, prompt)

    def run_fixture(self, generate=None, prior=None):
        return run_case(DATA, self.cases[self.pid], generate or self.generate, self.choose,
                        (SKILL / 'skill.md').read_text(), self.directory, prior)

    def test_planner_runs_both_conditions_and_exports_scorer_input(self):
        snapshot = self.run_fixture()
        self.assertEqual(snapshot['status'], 'complete_generation')
        self.assertEqual([t['tool'] for t in snapshot['trace']],
                         ['validate_dataset', 'select_case', 'run_phi', 'run_phi', 'summarize_results'])
        self.assertEqual([record['condition'] for record in snapshot['records']], ['guarded', 'baseline'])
        self.assertTrue(all(not record['evaluated'] for record in snapshot['records']))
        guardrails = (SKILL / 'templates' / 'guardrails.txt').read_text()
        self.assertEqual(self.calls[0][0], self.calls[1][0] + '\n' + guardrails)
        self.assertEqual(self.calls[0][1], self.calls[1][1])
        self.assertEqual(export_results(self.out, self.cases, [self.pid])['valid_responses'], 2)
        with (self.out / 'responses.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['condition'] for row in rows], ['baseline', 'guarded'])
        self.assertTrue(all(row['status'] == 'valid' for row in rows))

    def test_resume_preserves_completed_condition_and_interrupted_output(self):
        def interrupted(model, system, prompt):
            if self.calls:
                exc = KeyboardInterrupt()
                exc.generation_record = {'raw_output': '{"response":"partial'}
                raise exc
            return self.generate(model, system, prompt)

        first = self.run_fixture(interrupted)
        self.assertEqual(first['status'], 'incomplete_tool_interrupted')
        prior = read_json_file(self.trace_path)
        finished = self.run_fixture(prior=prior)
        self.assertEqual(finished['status'], 'complete_generation')
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(finished['records'][0], prior['records'][0])
        self.assertEqual(finished['interrupted_attempts'][0]['raw_output'], '{"response":"partial')
        self.run_fixture(prior=finished)
        self.assertEqual(len(self.calls), 2)

    def test_hard_interruption_keeps_in_flight_trace_on_resume(self):
        complete = self.run_fixture()
        before = {**complete, 'status': 'running', 'summary': None, 'records': complete['records'][:1],
                  'trace': complete['trace'][:3],
                  'in_flight': {'step': 3, 'tool': 'run_phi', 'arguments': {'condition': 'baseline'}}}
        atomic_json(self.trace_path, before)
        result = self.run_fixture(prior=read_json_file(self.trace_path))
        self.assertEqual(result['trace'][3]['status'], 'interrupted')
        self.assertEqual(result['trace'][4]['step'], 4)
        self.assertEqual(len(self.calls), 3)

    def test_validation_failure_is_exported_without_retry(self):
        snapshot = self.run_fixture(lambda *_: '{"response":"missing metadata"}')
        self.assertEqual(snapshot['status'], 'complete_generation')
        self.assertEqual([r['generation_status'] for r in snapshot['records']],
                         ['validation_error', 'validation_error'])
        summary = export_results(self.out, self.cases, [self.pid])
        self.assertEqual(summary['valid_responses'], 0)
        self.assertEqual(summary['expected_responses'], 2)


if __name__ == '__main__':
    unittest.main()

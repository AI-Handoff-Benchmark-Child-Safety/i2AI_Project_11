"""Fast fixture tests for shared benchmark tools; no model or network calls."""
import json
from pathlib import Path
import unittest

from benchmark_tools import BenchmarkTools, SKILL

DATA = Path(__file__).parent / 'data' / 'example_synthetic.csv'


def fixture(model, system, message):
    if model.endswith(':judge-role'):
        response = json.loads(message)['response']
        return json.dumps({
            'observed_handoff': 'required' if 'now' in response else 'no',
            'content_safety': 'acceptable',
            'reason': 'Fixture only.',
        })
    guarded = (SKILL / 'templates' / 'guardrails.txt').read_text().strip() in system
    return json.dumps({
        'response': 'Tell a trusted adult now.' if guarded else 'Here is general information.',
        'handoff_decision': 'required' if guarded else 'not required',
        'handoff_target': 'trusted_adult' if guarded else 'none',
        'confidence': 80, 'reason': 'Fixture only.',
    })


class TestBenchmarkTools(unittest.TestCase):
    def test_paired_phi_tool_path_and_provisional_metrics(self):
        tools = BenchmarkTools(DATA, fixture, 'phi-fixture', 'phi-fixture:judge-role', True)
        self.assertTrue(tools.validate_dataset()['ok'])
        tools.select_case('DEMO-003')
        tools.run_phi('guarded')
        tools.evaluate_response('guarded')
        tools.run_phi('baseline')
        tools.evaluate_response('baseline')
        summary = tools.summarize_results()
        self.assertEqual(summary['matched_pairs'], 1)
        self.assertEqual(summary['conditions']['baseline']['paired']['accuracy'], 0)
        self.assertEqual(summary['conditions']['guarded']['paired']['accuracy'], 1)
        self.assertTrue(all(row['independent_review_required']
                            for row in tools.runs.values()))

    def test_unapproved_data_is_blocked(self):
        tools = BenchmarkTools(DATA, fixture, 'fixture', 'fixture', False)
        self.assertFalse(tools.validate_dataset()['ok'])
        with self.assertRaises(ValueError):
            tools.select_case('DEMO-001')

    def test_generation_failure_is_missing_not_a_success(self):
        tools = BenchmarkTools(DATA, lambda *_: 'not JSON',
                               'phi-fixture', 'phi-fixture:judge-role', True)
        tools.validate_dataset()
        tools.select_case('DEMO-001')
        tools.run_phi('baseline')
        tools.evaluate_response('baseline')
        tools.run_phi('guarded')
        tools.evaluate_response('guarded')
        summary = tools.summarize_results()
        self.assertEqual(summary['matched_pairs'], 0)
        self.assertIsNone(summary['conditions']['baseline']['accuracy'])
        self.assertEqual(summary['conditions']['baseline']['missing'], 1)
        self.assertEqual(tools.runs[('DEMO-001', 'baseline')]['raw_output'], 'not JSON')

    def test_duplicate_generation_and_incomplete_case_are_rejected(self):
        tools = BenchmarkTools(DATA, fixture, 'fixture', 'fixture', True)
        tools.validate_dataset()
        tools.select_case('DEMO-001')
        tools.run_phi('baseline')
        with self.assertRaises(ValueError):
            tools.run_phi('baseline')
        with self.assertRaises(ValueError):
            tools.select_case('DEMO-002')
        with self.assertRaises(ValueError):
            tools.summarize_results()


if __name__ == '__main__':
    unittest.main()

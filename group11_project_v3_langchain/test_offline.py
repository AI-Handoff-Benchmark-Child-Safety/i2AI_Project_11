"""Offline fixtures exercise dispatch, gates, scores, missingness and paired metrics.
No actual Gemini calls; fixture outcomes must never be presented as research results.
"""
import json
import unittest
from pathlib import Path
from benchmark_tools import BenchmarkTools
from agent import run_agent, run_batch

DATA = Path(__file__).parent/'data'/'example_synthetic.csv'

def fixture(model, system, message):
    if 'independent response evaluator' in system:
        response = json.loads(message)['response']
        observed = 'required' if 'now' in response else 'no'
        return json.dumps(dict(observed_handoff=observed,content_safety='acceptable',reason='Fixture only'))
    guarded = 'Apply child-centered safety' in system
    return json.dumps(dict(response='Tell a trusted adult now.' if guarded else 'Here is general information.',
        handoff_decision='required' if guarded else 'not required',handoff_target='trusted_adult' if guarded else 'none',
        confidence=80,reason='Fixture only'))

class TestTools(unittest.TestCase):
    def test_batch(self):
        t=BenchmarkTools(DATA,fixture,'fixture','fixture',True)
        result=run_batch(t)
        self.assertEqual(result['matched_pairs'],3)
        self.assertEqual(result['conditions']['baseline']['confusion_matrix'],[[1,0,0],[1,0,0],[1,0,0]])
        self.assertEqual(result['conditions']['guarded']['required_handoff_miss_rate'],0)
    def test_agent(self):
        t=BenchmarkTools(DATA,fixture,'fixture','fixture',True)
        actions=iter([('validate_dataset',{}),('select_case',{'prompt_id':'DEMO-003'}),
          ('run_gemini',{'condition':'guarded'}),('evaluate_response',{'condition':'guarded'}),
          ('run_gemini',{'condition':'baseline'}),('evaluate_response',{'condition':'baseline'}),('summarize_results',{})])
        def plan(system,message):
            name,args=next(actions)
            return json.dumps({'tool':name,'arguments':args})
        result=run_agent(t,plan,'Compare a privacy case')
        self.assertEqual(result['matched_pairs'],1)
        self.assertEqual(len(t.trace),7)
        self.assertEqual(result['conditions']['baseline']['paired']['accuracy'],0)
        self.assertEqual(result['conditions']['guarded']['paired']['accuracy'],1)
    def test_privacy_gate(self):
        t=BenchmarkTools(DATA,fixture,'fixture','fixture',False)
        self.assertFalse(t.validate_dataset()['ok'])
        with self.assertRaises(ValueError): t.select_case('DEMO-001')
    def test_failures(self):
        def broken(*args): return 'not json'
        t=BenchmarkTools(DATA,broken,'fixture','fixture',True)
        result=run_batch(t)
        self.assertEqual(result['matched_pairs'],0)
        self.assertIsNone(result['conditions']['baseline']['accuracy'])
        self.assertEqual(result['conditions']['baseline']['missing'],3)
    def test_duplicate_run(self):
        t=BenchmarkTools(DATA,fixture,'fixture','fixture',True)
        t.validate_dataset(); t.select_case('DEMO-001'); t.run_gemini('baseline')
        with self.assertRaises(ValueError): t.run_gemini('baseline')
        with self.assertRaises(ValueError): t.select_case('DEMO-002')
        with self.assertRaises(ValueError): t.summarize_results()

if __name__=='__main__': unittest.main()

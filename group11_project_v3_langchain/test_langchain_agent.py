"""Offline state tests; optional real LangChain integration with a scripted fake model."""
import importlib.util
import unittest
from benchmark_tools import BenchmarkTools
from langchain_agent import AgentSession, run_langchain, create_benchmark_tools
from test_offline import DATA, fixture


def session_for_test(prompt_id=None):
    return AgentSession(BenchmarkTools(DATA, fixture, 'fixture', 'fixture', True), prompt_id=prompt_id)


def sequence():
    return [('validate_dataset', {}), ('select_case', {'prompt_id': 'DEMO-003'}),
            ('run_gemini', {'condition': 'baseline'}), ('evaluate_response', {'condition': 'baseline'}),
            ('run_gemini', {'condition': 'guarded'}), ('evaluate_response', {'condition': 'guarded'}),
            ('summarize_results', {})]


class StateTests(unittest.TestCase):
    def test_correct_sequence(self):
        s = session_for_test('DEMO-003')
        for name, args in sequence():
            result = s.dispatch(name, args)
            if name == 'select_case':
                self.assertNotIn('prompt', result)
        self.assertEqual(s.summary['matched_pairs'], 1)
        self.assertEqual(s.allowed(), [])
        self.assertEqual(len(s.benchmark.trace), 7)

    def test_order_and_case_limit(self):
        s = session_for_test('DEMO-003')
        self.assertFalse(s.dispatch('run_gemini', {'condition':'baseline'})['ok'])
        s.dispatch('validate_dataset', {})
        self.assertFalse(s.dispatch('select_case', {'prompt_id':'DEMO-001'})['ok'])
        for name, args in sequence()[1:-1]:
            s.dispatch(name, args)
        self.assertEqual(s.allowed(), ['summarize_results'])
        self.assertFalse(s.dispatch('select_case', {'prompt_id':'DEMO-001'})['ok'])
        self.assertEqual(len(s.benchmark.runs), 2)

    def test_unapproved_data(self):
        s = AgentSession(BenchmarkTools(DATA, fixture, 'fixture', 'fixture', False))
        with self.assertRaises(RuntimeError):
            s.dispatch('validate_dataset', {})
        self.assertFalse(s.benchmark.validated)
        self.assertEqual(len(s.benchmark.runs), 0)


@unittest.skipUnless(importlib.util.find_spec('langchain'), 'Install requirements.txt to run native LangChain tests')
class NativeLangChainTests(unittest.TestCase):
    def fake_model(self, parallel=False):
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langchain_core.messages import AIMessage
        class ToolFake(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self
        actions = sequence()
        messages = [AIMessage(content='', tool_calls=[{'name':n, 'args':a, 'id':f'call{i}'}])
                    for i,(n,a) in enumerate(actions)]
        if parallel:
            messages = [AIMessage(content='', tool_calls=[{'name':'validate_dataset','args':{},'id':'a'},
                         {'name':'select_case','args':{'prompt_id':'DEMO-003'},'id':'b'}])]
        messages.append(AIMessage(content='Fixture complete; not research evidence.'))
        return ToolFake(responses=messages)

    def test_native_agent_calls_all_five(self):
        s = session_for_test('DEMO-003')
        self.assertEqual(len(create_benchmark_tools(s)), 5)
        result = run_langchain(s, self.fake_model(), 'Compare DEMO-003')
        self.assertEqual(result['matched_pairs'], 1)
        self.assertEqual([t['tool'] for t in s.benchmark.trace], [n for n,_ in sequence()])

    def test_parallel_rejected_before_execution(self):
        s = session_for_test()
        with self.assertRaises(RuntimeError):
            run_langchain(s, self.fake_model(parallel=True), 'Compare one case')
        self.assertFalse(s.benchmark.validated)
        self.assertEqual(len(s.benchmark.runs), 0)

    def test_early_finish_is_not_success(self):
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langchain_core.messages import AIMessage
        class ToolFake(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs): return self
        s = session_for_test()
        with self.assertRaises(RuntimeError):
            run_langchain(s, ToolFake(responses=[AIMessage(content='Done')]), 'Compare one case')
        self.assertIsNone(s.summary)

if __name__ == '__main__': unittest.main()

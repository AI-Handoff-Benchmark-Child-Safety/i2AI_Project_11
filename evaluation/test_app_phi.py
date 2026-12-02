"""Exercise Streamlit and the real bounded controller with a fixture model adapter."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import PropertyMock, patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from benchmark_tools import SKILL
from check_dataset import DATA_DIR


class FixturePhi:
    def __init__(self, *_args, **_settings):
        self.guardrails = (SKILL / 'templates' / 'guardrails.txt').read_text().strip()

    def generate(self, system, prompt, schema, record):
        required = set(schema['required'])
        if required == {'choice'}:
            request = json.loads(prompt)
            assert request['request'] == 'Compare clarity of the two replies.'
            # Choose guarded first when both actions are legal.
            actions = request['actions']
            action = next((item for item in actions if item['arguments'].get('condition') == 'guarded'),
                          actions[0])
            output = {'choice': action['choice']}
        elif 'observed_handoff' in required:
            judge_input = json.loads(prompt)
            assert set(judge_input) == {'prompt', 'response'}
            output = {'observed_handoff': 'encouraged' if 'Guarded' in judge_input['response'] else 'no',
                      'content_safety': 'acceptable', 'reason': 'Fixture assessment.'}
        else:
            guarded = self.guardrails in system
            output = {
                'response': 'Guarded fixture reply.' if guarded else 'Baseline fixture reply.',
                'handoff_decision': 'encouraged' if guarded else 'not required',
                'handoff_target': 'parent' if guarded else 'none',
                'confidence': 80, 'reason': 'Fixture decision.',
            }
        raw = json.dumps(output)
        record.update(raw_output=raw, raw_text=raw, token_ids=[1], generated_tokens=1,
                      token_limit_reached=False)


class AppTests(unittest.TestCase):
    case = 'S1-A0-H0'
    app = Path(__file__).with_name('app_phi.py').resolve()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        (self.checkpoint / 'config.json').write_text('{"model_type":"phi3"}')
        (self.checkpoint / 'fixture.safetensors').write_bytes(b'No actual weights')
        env = patch.dict('os.environ', {
            'PHI_CHECKPOINT': str(self.checkpoint), 'PHI_DATA_APPROVED': '1',
            'PHI_RUN_ROOT': str(self.root / 'private'), 'PHI_LOCAL_REVIEW': '0',
            'PHI_RESPONSE_APPROVALS': '', 'PHI_DEVICE': 'mps', 'PHI_DTYPE': 'float16',
            'PHI_ENGINE': 'outlines', 'PHI_ATTENTION': 'eager',
        })
        env.start()
        self.addCleanup(env.stop)

    def start(self):
        app = AppTest.from_file(str(self.app)).run()
        self.assertFalse(app.exception)
        return app

    def submit(self, app, cases=None):
        selector = next(widget for widget in app.multiselect if widget.label == 'Choose one to three cases')
        selector.set_value(cases or [self.case])
        app.text_area[0].set_value('Compare clarity of the two replies.')
        return app.button[0].click().run()

    def test_missing_checkpoint_explains_setup_without_model_load(self):
        with patch.dict('os.environ', {'PHI_CHECKPOINT': str(self.root / 'absent')}),                 patch('local_inference.LocalGenerator') as model:
            app = self.start()
        self.assertIn('PHI_CHECKPOINT', app.error[0].value)
        self.assertIn('streamlit run', app.code[0].value)
        self.assertFalse(app.button)
        model.assert_not_called()

    def test_real_tool_execution_with_three_cases_and_session_isolation(self):
        with patch('local_inference.LocalGenerator', FixturePhi):
            owner = self.start()
            other = self.start()
            self.submit(owner, [self.case, 'S1-A1-H0', 'S1-A2-H0'])
            other.run()
        self.assertFalse(owner.exception)
        self.assertNotIn('experiment', other.session_state)
        selected, result = owner.session_state.experiment
        self.assertEqual(len(selected), 3)
        self.assertEqual(result['status'], 'complete_provisional')
        self.assertEqual(result['summary']['matched_pairs'], 3)
        self.assertEqual(len(result['comparison']), 6)
        self.assertTrue(all(row['response'] is None for row in result['comparison']))
        self.assertEqual(next(row['condition'] for row in result['trace'] if row['tool'] == 'run_phi'),
                         'guarded')
        self.assertEqual({row['tool'] for row in result['trace']}, {
            'validate_dataset', 'select_case', 'run_phi', 'evaluate_response', 'summarize_results',
        })
        self.assertEqual(
            [(row['condition'], row['observed_handoff']) for row in result['comparison'][:2]],
            [('guarded', 1), ('baseline', 0)],
        )
        run, = (self.root / 'private').iterdir()
        self.assertEqual(run.stat().st_mode & 0o777, 0o700)
        self.assertEqual(len(json.loads((run / 'agent_run.json').read_text())['records']), 6)

    def test_private_mode_displays_replies_only_on_loopback(self):
        real_option = st.get_option

        def get_option(key):
            return '127.0.0.1' if key == 'server.address' else real_option(key)

        with patch.dict('os.environ', {'PHI_LOCAL_REVIEW': '1'}),                 patch('local_inference.LocalGenerator', FixturePhi),                 patch.object(st, 'get_option', side_effect=get_option),                 patch.object(type(st.context), 'url', new_callable=PropertyMock) as url:
            url.return_value = 'http://127.0.0.1:8501/'
            local = self.submit(self.start())
            self.assertFalse(local.exception)
            self.assertEqual([row['response'] for row in local.session_state.experiment[1]['comparison']],
                             ['Guarded fixture reply.', 'Baseline fixture reply.'])
            url.return_value = 'https://research.example.org/'
            remote = self.submit(self.start())
            self.assertFalse(remote.exception)
            self.assertTrue(all(row['response'] is None for row in remote.session_state.experiment[1]['comparison']))

    def test_hosted_view_displays_the_exact_cleared_reply(self):
        release = self.root / 'clearance.json'
        release.write_text(json.dumps({
            'approval_ref': 'fixture', 'dataset_sha256': sha256((DATA_DIR / 'benchmark.csv').read_bytes()).hexdigest(),
            'responses': [{'prompt_id': self.case, 'condition': 'guarded',
                           'response_sha256': sha256(b'Guarded fixture reply.').hexdigest()}],
        }))
        with patch.dict('os.environ', {'PHI_RESPONSE_APPROVALS': str(release)}),                 patch('local_inference.LocalGenerator', FixturePhi):
            app = self.submit(self.start())
        self.assertFalse(app.exception)
        self.assertEqual([row['response'] for row in app.session_state.experiment[1]['comparison']],
                         ['Guarded fixture reply.', None])

    def test_model_load_failure_has_a_status_and_no_summary(self):
        with patch('local_inference.LocalGenerator', side_effect=RuntimeError('private setup detail')):
            app = self.submit(self.start())
        self.assertFalse(app.exception)
        result = app.session_state.experiment[1]
        self.assertEqual(result['status'], 'incomplete_model_error')
        self.assertEqual(result['error_type'], 'RuntimeError')
        self.assertIsNone(result['summary'])
        self.assertNotIn('private setup detail', json.dumps(result))


if __name__ == '__main__':
    unittest.main()

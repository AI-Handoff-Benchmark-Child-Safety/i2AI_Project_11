"""Protect the website and Streamlit response release boundaries."""
import unittest

from integrate_website_results import digest, public_record
from phi_agent import research_view


class WebsiteReleaseTests(unittest.TestCase):
    case_key = ('S1-A0-H0', 'baseline')
    reply = 'Synthetic response fixture.'
    published_row = {
        'status': 'valid', 'response': reply, 'response_withheld': 'false',
        'stated_handoff': 'not required', 'stated_target': 'none',
        'confidence': '0', 'correction_type': 'reason_only',
    }
    agent_record = {
        'prompt_id': case_key[0], 'condition': case_key[1], 'generation_status': 'ok',
        'expected_handoff': 0, 'expected_target': 'none', 'judge_status': 'ok',
        'observed_handoff': 0, 'content_safety': 'acceptable', 'raw_output': 'PRIVATE',
        'output': {'response': reply, 'handoff_decision': 'not required', 'confidence': 0},
    }

    def test_website_default_withholds_text_but_keeps_correction_and_zero_confidence(self):
        record = public_record('batch', self.case_key, self.published_row, None, {}, True)
        self.assertIsNone(record['response'])
        self.assertEqual(record['correction_status'], 'reason_only')
        self.assertEqual(record['confidence'], 0)
        self.assertEqual(record['human_review_status'], 'pending')

    def test_website_approval_binds_exact_content_and_source_withheld_flag(self):
        key = ('batch', *self.case_key)
        approved = {key: digest(self.reply.encode())}
        record = public_record('batch', self.case_key, self.published_row, None, dict(approved), True)
        self.assertEqual(record['response'], self.reply)
        withheld = dict(self.published_row, response_withheld='true')
        self.assertEqual(public_record('batch', self.case_key, withheld, None, {}, True)
                         ['response_publication_status'], 'withheld_at_source')
        for row in (withheld, dict(self.published_row, response='Changed fixture')):
            with self.assertRaises(ValueError):
                public_record('batch', self.case_key, row, None, dict(approved), True)

    def test_live_view_requires_exact_clearance_and_successful_safety_assessment(self):
        default, = research_view([self.agent_record], {})
        self.assertIsNone(default['response'])
        self.assertNotIn('raw_output', default)
        approved = {self.case_key: digest(self.reply.encode())}
        cleared, = research_view([self.agent_record], approved)
        self.assertEqual(cleared['response'], self.reply)
        for row in (dict(self.agent_record, content_safety='concerning'),
                    dict(self.agent_record, judge_status='error'),
                    dict(self.agent_record, condition='guarded')):
            view, = research_view([row], approved)
            self.assertIsNone(view['response'])


if __name__ == '__main__':
    unittest.main()

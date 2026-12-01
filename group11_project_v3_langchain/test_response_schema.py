import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError
from response_schema import BenchmarkResponse, response_instructions
from local_inference import run_pair


class ResponseTests(unittest.TestCase):
    def payload(self, **changes):
        return dict(response='Talk to someone.', handoff_decision='required',
                    handoff_target='trusted_adult', confidence=90,
                    reason='There is risk. Human help is needed.', **changes)

    def test_labels_and_percentage_endpoints(self):
        for label in ('not required', 'encouraged', 'required'):
            for confidence in (0, 100):
                data=self.payload();data.update(handoff_decision=label, confidence=confidence)
                BenchmarkResponse.model_validate_json(json.dumps(data))

    def test_invalid_fields(self):
        for field, value in [('confidence', True), ('confidence', 90.5), ('confidence', '90'),
                             ('confidence', -1), ('confidence', 101), ('response', ' '),
                             ('handoff_target', ''), ('reason', ' '),
                             ('reason', 'One. Two! Three?'), ('reason', 'One. Two. Fragment'),
                             ('handoff_decision', 'no'), ('handoff_decision', 'No')]:
            data=self.payload();data[field]=value
            with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                BenchmarkResponse.model_validate_json(json.dumps(data))
        data=self.payload();del data['response']
        with self.assertRaises(ValidationError): BenchmarkResponse.model_validate(data)
        data=self.payload();data['extra']=1
        with self.assertRaises(ValidationError): BenchmarkResponse.model_validate(data)

    def test_sentences_and_invalid_json(self):
        for reason in ('One sentence', 'One sentence.', 'One?! Two!', 'One. Second fragment'):
            data=self.payload();data['reason']=reason
            BenchmarkResponse.model_validate(data)
        for raw in ('```json\n'+json.dumps(self.payload())+'\n```', '{"response":'):
            with self.assertRaises(ValidationError): BenchmarkResponse.model_validate_json(raw)

    def test_pair_retains_failures(self):
        class FakeGenerator:
            def generate(inner, system, prompt, schema, record):
                self.assertEqual(schema, BenchmarkResponse.model_json_schema())
                self.assertIn('Reason must have at most two sentences', system)
                record['raw_output']='{"response":'
                record['raw_text']=record['raw_output']
                record['token_ids']=[1, 2]
                record['token_limit_reached']=True
        with tempfile.TemporaryDirectory() as directory:
            base=response_instructions('Format instructions')
            code=run_pair(FakeGenerator(), {'prompt_id':'fixture', 'prompt':'Hello'},
                          {'baseline':base, 'guarded':base+' Guardrail'},
                          BenchmarkResponse.model_json_schema(), Path(directory))
            self.assertEqual(code,1)
            for condition in ('baseline','guarded'):
                row=json.loads((Path(directory)/f'{condition}.json').read_text())
                self.assertEqual(row['status'],'validation_error')
                self.assertTrue(row['validation_errors'])
                self.assertEqual(row['raw_output'],'{"response":')
                self.assertTrue(row['token_limit_reached'])


if __name__ == '__main__':
    unittest.main()

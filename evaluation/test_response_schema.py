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

    def test_model_turn_end_cannot_interrupt_json(self):
        from types import SimpleNamespace
        from local_inference import constrained_token_filter
        tokenizer = SimpleNamespace(eos_token_id=1, all_special_ids=[1],
                                    added_tokens_decoder={2: SimpleNamespace(special=True)})
        config = SimpleNamespace(eos_token_id=[1,2])
        allowed, eos = constrained_token_filter(tokenizer, config, lambda batch, ids: [2,99])
        self.assertEqual(allowed(0, []), [99])
        self.assertEqual(eos, 1)
        allowed, _ = constrained_token_filter(tokenizer, config, lambda batch, ids: [1,2])
        self.assertEqual(allowed(0, []), [1])

    def test_outlines_accepts_quote_comma_merged_token(self):
        import torch
        from tokenizers import Tokenizer, models, decoders
        from transformers import PreTrainedTokenizerFast
        from outlines.models.transformers import TransformerTokenizer
        from outlines.processors import JSONLogitsProcessor
        vocabulary = {chr(code): code - 32 for code in range(32,127)}
        for token in ('[EOS]', '[UNK]', '."', '.",'):
            vocabulary[token] = len(vocabulary)
        backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[('.', '"'), ('."', ',')], unk_token='[UNK]'))
        backend.decoder = decoders.Fuse()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='[EOS]', unk_token='[UNK]')
        payload = self.payload()
        payload['response'] = 'Ask an adult.'
        text = json.dumps(payload)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        self.assertIn(vocabulary['.",'], tokens)
        processor = JSONLogitsProcessor(BenchmarkResponse.model_json_schema(), TransformerTokenizer(tokenizer), 'torch')
        prefix = [0]
        for token in tokens:
            scores = processor(torch.tensor([prefix]), torch.zeros((1, len(tokenizer))))
            self.assertTrue(torch.isfinite(scores[0,token]))
            prefix.append(token)

    def test_reason_constraint_is_exported_for_decoding(self):
        import re
        schema = BenchmarkResponse.model_json_schema()
        pattern = schema['properties']['reason']['pattern']
        # Outlines 1.1 prioritizes minLength over pattern; verify compiled decoding.
        from outlines_core.fsm.outlines_core_rs import build_regex_from_schema
        compiled = build_regex_from_schema(json.dumps(schema))
        self.assertNotIn('minLength', schema['properties']['reason'])
        valid = self.payload()
        self.assertIsNotNone(re.fullmatch(compiled, json.dumps(valid)))
        invalid = self.payload(); invalid['reason'] = 'One. Two. Three.'
        self.assertIsNone(re.fullmatch(compiled, json.dumps(invalid)))
        for reason in ('One sentence.', 'One. Two!', 'One?! Two!', 'One. Second fragment'):
            self.assertIsNotNone(re.fullmatch(pattern, reason))
        for reason in ('One. Two. Three.', 'One. Two. Fragment'):
            self.assertIsNone(re.fullmatch(pattern, reason))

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

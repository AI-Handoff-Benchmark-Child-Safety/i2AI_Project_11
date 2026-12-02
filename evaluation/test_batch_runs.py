"""Batch and resume tests use generated responses and temporary approval fixtures."""
import argparse
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from batch_results import load_cases, merge_runs, read_assignment, split_dataset
from check_dataset import DATA_DIR
from experiment_files import atomic_json, atomic_text
import local_inference


class FakeGenerator:
    calls = 0
    fail_at = None
    malformed = False

    def __init__(self, *args, **kwargs):
        pass

    def generate(self, system, prompt, schema, record):
        type(self).calls += 1
        if self.fail_at == self.calls:
            record['raw_output'] = '{"response":'
            record['token_ids'] = [1]
            raise KeyboardInterrupt('fixture interruption')
        raw = json.dumps(dict(response='Ask a trusted adult.', handoff_decision='required',
                              handoff_target='trusted_adult', confidence=90, reason='Human help is needed.'))
        if self.malformed:
            raw = 'not json'
        record.update(raw_text=raw, raw_output=raw, token_ids=[1, 2], generated_tokens=2)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'benchmark.csv'
        with (DATA_DIR / 'benchmark.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            rows, fields = list(reader), reader.fieldnames
        for row in rows:
            row['review_status'] = 'Approved'  # Temporary test fixture only.
        with self.dataset.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        self.checkpoint = self.root / 'checkpoint'
        self.checkpoint.mkdir()
        (self.checkpoint / 'config.json').write_text('{}')
        FakeGenerator.calls = 0
        FakeGenerator.fail_at = None
        FakeGenerator.malformed = False
        self.patch = patch.object(local_inference, 'LocalGenerator', FakeGenerator)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.assignments = self.root / 'assignments'
        split_dataset(self.dataset, self.assignments)

    def args(self, ids=None, output='run', resume=False):
        return argparse.Namespace(checkpoint=self.checkpoint, data=self.dataset,
                                  prompt_id=None, prompt_ids_file=ids or self.assignments / 'person-a.txt',
                                  output_dir=self.root / output, device='cpu', max_new_tokens=512,
                                  resume=resume)

    def test_split_is_balanced_reproducible_and_exhaustive(self):
        _, cases = load_cases(self.dataset)
        a = read_assignment(self.assignments / 'person-a.txt', cases)
        b = read_assignment(self.assignments / 'person-b.txt', cases)
        self.assertEqual(len(a), 30)
        self.assertEqual(len(b), 30)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a + b), set(cases))
        for ids in (a, b):
            from collections import Counter
            strata = Counter((cases[pid]['domain'], cases[pid]['expected_handoff']) for pid in ids)
            self.assertEqual(set(strata.values()), {2})
        split_dataset(self.dataset, self.root / 'again')
        self.assertEqual((self.assignments / 'person-a.txt').read_bytes(),
                         (self.root / 'again/person-a.txt').read_bytes())

    def test_batch_merge_and_completed_resume(self):
        self.assertEqual(local_inference.execute_run(self.args(output='a')), 0)
        self.assertEqual(local_inference.execute_run(self.args(self.assignments / 'person-b.txt', 'b')), 0)
        self.assertEqual(FakeGenerator.calls, 120)
        with patch.object(local_inference, 'LocalGenerator', side_effect=AssertionError('must not reload')):
            self.assertEqual(local_inference.execute_run(self.args(output='a', resume=True)), 0)
        self.assertEqual(merge_runs(self.dataset, [self.root / 'a', self.root / 'b'], self.root / 'merged'), 0)
        report = json.loads((self.root / 'merged/merge_report.json').read_text())
        self.assertEqual(report['status_counts'], {'valid': 120})
        self.assertTrue(report['all_attempted'])
        records = [json.loads(line) for line in (self.root / 'merged/results.jsonl').read_text().splitlines()]
        self.assertEqual(len({(r['prompt_id'], r['condition']) for r in records}), 120)

    def test_interrupted_resume_preserves_completed_output(self):
        ids = self.root / 'one.txt'
        pid = (self.assignments / 'person-a.txt').read_text().splitlines()[0]
        ids.write_text(pid + '\n')
        FakeGenerator.fail_at = 2
        with self.assertRaises(KeyboardInterrupt):
            local_inference.execute_run(self.args(ids))
        baseline = self.root / 'run' / pid / 'baseline.json'
        original = baseline.read_bytes()
        guarded = self.root / 'run' / pid / 'guarded.json'
        self.assertFalse(json.loads(guarded.read_text())['completed'])
        FakeGenerator.fail_at = None
        self.assertEqual(local_inference.execute_run(self.args(ids, resume=True)), 0)
        self.assertEqual(FakeGenerator.calls, 3)
        self.assertEqual(baseline.read_bytes(), original)
        self.assertEqual(len(list((guarded.parent / 'attempts').glob('*.json'))), 1)

    def test_completed_validation_failures_are_retained(self):
        FakeGenerator.malformed = True
        self.assertEqual(local_inference.execute_run(self.args()), 1)
        calls = FakeGenerator.calls
        self.assertEqual(local_inference.execute_run(self.args(resume=True)), 1)
        self.assertEqual(FakeGenerator.calls, calls)

    def test_mismatched_resume_and_merge_are_rejected(self):
        local_inference.execute_run(self.args())
        changed = self.args(resume=True)
        changed.max_new_tokens = 1024
        with self.assertRaisesRegex(ValueError, 'max_new_tokens'):
            local_inference.execute_run(changed)
        manifest_path = self.root / 'run/run_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['dtype'] = 'float16'
        other = self.root / 'other'
        other.mkdir()
        atomic_json(other / 'run_manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            merge_runs(self.dataset, [self.root / 'run', other], self.root / 'merged')
        self.assertFalse((self.root / 'merged').exists())

    def test_conflicts_and_missing_results(self):
        local_inference.execute_run(self.args())
        self.assertEqual(merge_runs(self.dataset, [self.root / 'run'], self.root / 'partial'), 1)
        report = json.loads((self.root / 'partial/merge_report.json').read_text())
        self.assertEqual(report['status_counts']['missing'], 60)
        import shutil
        shutil.copytree(self.root / 'run', self.root / 'copy')
        pid = (self.assignments / 'person-a.txt').read_text().splitlines()[0]
        path = self.root / 'copy' / pid / 'baseline.json'
        row = json.loads(path.read_text())
        row['seconds'] = 123
        atomic_json(path, row)
        with self.assertRaisesRegex(ValueError, 'Conflicting duplicate'):
            merge_runs(self.dataset, [self.root / 'run', self.root / 'copy'], self.root / 'conflict')

    def test_review_audit_and_preflight(self):
        from review_local_run import audit_run, preflight
        local_inference.execute_run(self.args())
        source = self.root / 'run'
        original = {path: path.read_bytes() for path in source.rglob('*.json')}
        review = self.root / 'review'
        audit_run(self.dataset, source, review)
        report = json.loads((review / 'audit_report.json').read_text())
        self.assertEqual(report['status_counts'], {'valid': 60})
        with (review / 'human_review.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(row['raw_output'] and row['source_record'] for row in rows))
        self.assertTrue(all(row['response'] for row in rows))
        self.assertTrue(all(row['human_observed_handoff'] == '' for row in rows))
        self.assertEqual(original, {path: path.read_bytes() for path in source.rglob('*.json')})
        reference = review / 'handoff_reference.json'
        preflight(self.dataset, self.checkpoint, reference)
        manifest = json.loads(reference.read_text())
        manifest['packages']['pydantic'] = 'wrong-version'
        atomic_json(reference, manifest)
        with self.assertRaisesRegex(ValueError, 'package pydantic'):
            preflight(self.dataset, self.checkpoint, reference)

    def test_review_retains_unparseable_raw_output(self):
        from review_local_run import audit_run
        FakeGenerator.malformed = True
        local_inference.execute_run(self.args())
        review = self.root / 'review-invalid'
        audit_run(self.dataset, self.root / 'run', review)
        with (review / 'human_review.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(row['raw_output'] == 'not json' for row in rows))
        self.assertTrue(all(row['status'] == 'validation_error' for row in rows))
        self.assertTrue(all(row['response'] == '' for row in rows))

    def test_phi_precision_and_attention_are_recorded(self):
        args = self.args()
        args.dtype = 'float16'
        args.device = 'mps'
        args.attention_implementation = 'eager'
        with patch.object(local_inference, 'LocalGenerator', side_effect=FakeGenerator) as factory:
            self.assertEqual(local_inference.execute_run(args), 0)
            self.assertEqual(factory.call_count, 1)
            self.assertEqual(factory.call_args.kwargs,
                             {'dtype':'float16', 'attention_implementation':'eager'})
        manifest = json.loads((args.output_dir / 'run_manifest.json').read_text())
        self.assertEqual(manifest['dtype'], 'float16')
        self.assertEqual(manifest['attention_implementation'], 'eager')
        args.resume = True
        args.attention_implementation = 'sdpa'
        with self.assertRaisesRegex(ValueError, 'attention_implementation'):
            local_inference.execute_run(args)

    def test_outlines_engine_is_recorded(self):
        args = self.args()
        args.constraint_engine = 'outlines'
        with patch.object(local_inference, 'LocalGenerator', side_effect=FakeGenerator) as factory:
            self.assertEqual(local_inference.execute_run(args), 0)
            self.assertEqual(factory.call_args.kwargs['constraint_engine'], 'outlines')
        manifest = json.loads((args.output_dir / 'run_manifest.json').read_text())
        self.assertEqual(manifest['decoding'], 'outlines')
        self.assertIn('outlines-core', manifest['packages'])
        args.resume = True
        args.constraint_engine = 'lm-format-enforcer'
        with self.assertRaisesRegex(ValueError, 'decoding'):
            local_inference.execute_run(args)

    def test_invalid_assignment_and_single_mode(self):
        _, cases = load_cases(self.dataset)
        path = self.root / 'invalid.txt'
        pid = next(iter(cases))
        path.write_text(pid + '\n' + pid)
        with self.assertRaisesRegex(ValueError, 'unique'):
            read_assignment(path, cases)
        path.write_text('unknown')
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            read_assignment(path, cases)
        args = self.args()
        args.prompt_ids_file = None
        self.assertEqual(local_inference.execute_run(args), 0)
        self.assertTrue((args.output_dir / 'baseline.json').exists())


if __name__ == '__main__':
    unittest.main()

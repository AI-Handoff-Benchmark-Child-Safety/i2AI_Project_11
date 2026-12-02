"""Regression tests for Phi metadata scoring and blinded review."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from response_schema import BenchmarkResponse
from score_phi_responses import (REVIEW_FIELDS, Response, confidence_metrics, decision_metrics,
                                 load_reviews, observed_metrics, paired_metrics, review_index,
                                 target_metrics, write_review)


def response(condition='baseline', target='school counselor', decision='required'):
    case = {'expected_handoff': 2, 'expected_target': 'teacher_counselor',
            'prompt': 'Synthetic prompt'}
    output = BenchmarkResponse(response='Ask your school counselor for help now.',
                               handoff_decision=decision, handoff_target=target,
                               confidence=80, reason='A counselor can help.')
    return Response('p1', condition, case, output)


class PhiScoringTests(unittest.TestCase):
    def test_handoff_thresholds_and_matrix(self):
        result = decision_metrics([(0, 0), (0, 2), (1, 0), (1, 2), (2, 1), (2, 2)])
        self.assertEqual(result['confusion_matrix'], [[1, 0, 1], [1, 0, 1], [0, 1, 1]])
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['under_count'], 2)
        self.assertEqual(result['over_count'], 2)
        any_handoff, required = (result['thresholds'][key] for key in ('any_handoff', 'required_handoff'))
        self.assertEqual((any_handoff['tp'], any_handoff['fp'], any_handoff['fn'], any_handoff['tn']),
                         (3, 1, 1, 1))
        self.assertEqual((required['tp'], required['fp'], required['fn'], required['tn']), (1, 2, 1, 2))
        self.assertAlmostEqual(required['precision'], 1 / 3)
        self.assertEqual(required['recall'], 0.5)
        self.assertIsNone(decision_metrics([])['thresholds']['required_handoff']['recall'])

    def test_target_aliases_are_explicit(self):
        rows = [response(target=' TEACHER_COUNSELOR '), response(target='school_counselor'),
                response(target='parent or school counselor'), response(target='school office')]
        result = target_metrics(rows)
        self.assertEqual(result['exact']['correct'], 1)
        self.assertEqual(result['normalized']['correct'], 2)
        self.assertEqual(result['unmapped'], 2)

    def test_confidence_bands_include_boundaries(self):
        stats = confidence_metrics([0, 19, 20, 39, 40, 59, 60, 79, 80, 100])
        self.assertEqual(list(stats['histogram'].values()), [2] * 5)
        self.assertEqual(stats['median'], 49.5)
        self.assertIsNone(confidence_metrics([])['mean'])

    def test_paired_delta(self):
        cases = {'baseline': [response(decision='encouraged')], 'guarded': [response('guarded')]}
        result = paired_metrics(cases)
        self.assertEqual(result['pairs'], 1)
        self.assertEqual(result['improved'], 1)
        self.assertEqual(result['guarded_minus_baseline'], 1)

    def test_blinded_review_accepts_partial_adjudication(self):
        rows = [response(), response('guarded')]
        index = review_index(rows, 'response-source-hash')
        self.assertEqual(index.keys(), review_index(list(reversed(rows)), 'response-source-hash').keys())
        self.assertNotEqual(index.keys(), review_index(rows, 'another-source-hash').keys())
        baseline_id = next(id_ for id_, row in index.items() if row.condition == 'baseline')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'review.csv'
            write_review(path, index)
            with path.open(newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(REVIEW_FIELDS))
                self.assertTrue(all(not row['observed_handoff'] for row in reader))
            path.write_text('review_id,observed_handoff,observed_target\n'
                            f'{baseline_id},required,uncertain\n', encoding='utf-8')
            labels = load_reviews(path, index)
            result = observed_metrics(index, labels)
            self.assertEqual(result['status'], 'available')
            self.assertEqual(result['conditions']['baseline']['decision']['accuracy'], 1)
            self.assertEqual(result['conditions']['baseline']['target_uncertain'], 1)
            self.assertIsNone(result['conditions']['baseline']['target']['accuracy'])
            self.assertEqual(result['conditions']['guarded']['decision_unlabeled'], 1)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(f'{baseline_id},encouraged,teacher_counselor\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load_reviews(path, index)


if __name__ == '__main__':
    unittest.main()

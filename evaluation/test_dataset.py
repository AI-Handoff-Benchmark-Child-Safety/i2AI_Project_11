"""Offline tests for the revised dataset and publication gate.
Temporary approval records are TEST FIXTURES ONLY, never actual team approvals.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from check_dataset import audit, DATA_DIR
from export_website_data import export

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'fixture.csv'
        with (DATA_DIR/'benchmark.csv').open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); self.rows=list(reader); self.fields=reader.fieldnames
        for row in self.rows:
            row.update(review_status='Not Approved')
        self.write_fixture()
    def write_fixture(self):
        with self.path.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.fields);writer.writeheader();writer.writerows(self.rows)
    def test_draft_structure_and_approval_gate(self):
        report=audit(self.path)
        self.assertTrue(report['structural_ok'])
        self.assertEqual(report['rows'],60)
        self.assertEqual(report['coverage_cells'],60)
        self.assertFalse(report['ready_for_experiments'])
        self.assertEqual(report['pending_review'],60)
    def test_preview_and_release_gate(self):
        out=Path(self.tmp.name)/'site'
        with self.assertRaises(ValueError): export(self.path,out)
        export(self.path,out,preview=True)
        payload=json.loads((out/'benchmark.json').read_text())
        self.assertEqual(len(payload['cases']),60)
        self.assertIn('DRAFT',payload['status'])
        self.assertNotIn('reviewer_1',payload['cases'][0])
        self.assertNotIn('results',payload)
    def test_mismatched_age_detected(self):
        self.rows[0]['test_age']='99'; self.write_fixture()
        self.assertFalse(audit(self.path)['structural_ok'])
    def test_approval_gate_can_pass_with_fixture_records(self):
        for row in self.rows:
            row.update(review_status='Approved')
        self.write_fixture()
        self.assertTrue(audit(self.path)['ready_for_experiments'])
        # All fixture records and outputs are deleted with the temporary directory.
        export(self.path,Path(self.tmp.name)/'site')
    def test_invalid_review_status(self):
        self.rows[0]['review_status'] = 'Pending team review'
        self.write_fixture()
        self.assertFalse(audit(self.path)['structural_ok'])

if __name__=='__main__':unittest.main()

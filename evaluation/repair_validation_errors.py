"""Create labeled reason-only corrections; never overwrite primary experiment data."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from experiment_files import atomic_json, atomic_text
from local_inference import LocalGenerator
from response_schema import BenchmarkResponse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-csv', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with args.review_csv.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    failed = []
    for row in rows:
        if row['status'] == 'valid':
            BenchmarkResponse.model_validate_json(row['raw_output'])
            continue
        original = json.loads(row['raw_output'])
        errors = json.loads(row['validation_errors'])
        if not errors or any(error.get('loc') != ['reason'] for error in errors):
            raise ValueError('Only reason-only validation failures can be corrected')
        failed.append((row, original))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    generator = LocalGenerator(args.checkpoint, device='mps', max_new_tokens=1024,
                               dtype='float16', attention_implementation='eager', constraint_engine='outlines')
    for row, original in failed:
        schema = BenchmarkResponse.model_json_schema()
        for field, value in original.items():
            if field != 'reason':
                schema['properties'][field]['const'] = value
        record = {'original_source_record': row['source_record'], 'original_raw_output': row['raw_output'],
                  'original_validation_errors': row['validation_errors'], 'correction_type': 'reason_only',
                  'schema': schema, 'status': 'generation_error'}
        system = ('Return only JSON matching the supplied schema. Copy every field exactly except reason. '
                  'Rewrite reason as one short sentence, preserving its meaning. Do not change the child-facing response or decision.\n'
                  + json.dumps(schema))
        record['system_instruction'] = system
        record['input'] = json.dumps(original)
        path = args.output_dir / (row['prompt_id'] + '-' + row['condition'] + '.json')
        try:
            generator.generate(system, record['input'], schema, record)
            parsed = BenchmarkResponse.model_validate_json(record['raw_output']).model_dump()
            if record['token_limit_reached']:
                raise ValueError('Correction reached token limit')
            if any(parsed[key] != value for key, value in original.items() if key != 'reason'):
                raise ValueError('Correction changed a field other than reason')
            record.update(status='valid', parsed=parsed, validation_errors=[])
        except Exception as exc:
            record['error'] = str(exc)
            raise
        finally:
            atomic_json(path, record)
        row.update(original_status=row['status'], original_source_record=row['source_record'],
                   correction_type='reason_only', status='valid', source_record=str(path.resolve()),
                   raw_output=record['raw_output'], reason=parsed['reason'], validation_errors='[]')
        print(row['prompt_id'], row['condition'], 'corrected', flush=True)
    for row in rows:
        row.setdefault('original_status', row['status'])
        row.setdefault('original_source_record', row['source_record'])
        row.setdefault('correction_type', '')
        BenchmarkResponse.model_validate_json(row['raw_output'])
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields + ['original_status', 'original_source_record', 'correction_type'])
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(args.output_dir / 'human_review.csv', buffer.getvalue())
    atomic_json(args.output_dir / 'correction_report.json', {
        'source_csv': str(args.review_csv.resolve()),
        'source_csv_sha256': hashlib.sha256(args.review_csv.read_bytes()).hexdigest(),
        'schema': BenchmarkResponse.model_json_schema(),
        'rows': len(rows), 'valid': len(rows), 'corrected': len(failed),
        'note': 'Post-generation reason-only corrections, not new primary experiment responses. Original primary data retained.'})
    print('All', len(rows), 'review rows validate; corrections:', len(failed))


if __name__ == '__main__':
    main()

"""Audit a local run for human review and verify a teammate's inference environment."""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path

from batch_results import load_cases
from benchmark_tools import CONDITIONS
from check_dataset import DATA_DIR, ROOT
from experiment_files import atomic_json, atomic_text, read_json_file, validate_record
from local_inference import checkpoint_manifest

LABELS = {0: 'not required', 1: 'encouraged', 2: 'required'}
CODE_FILES = {'local_inference.py', 'experiment_files.py', 'batch_results.py',
              'response_schema.py', 'benchmark_tools.py', 'check_dataset.py'}


def audit_run(dataset, run, output_dir):
    report, cases = load_cases(dataset)
    manifest = read_json_file(run / 'run_manifest.json')
    if manifest.get('format_version') != 2 or manifest.get('dataset_sha256') != report['sha256']:
        raise ValueError('Dataset hash or run format differs from the reference')
    ids = manifest['prompt_ids']
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= cases.keys():
        raise ValueError('Invalid prompt assignment')
    rows, failures, missing, limited, counts = [], [], [], set(), Counter()
    for pid in ids:
        case = cases[pid]
        for condition in CONDITIONS:
            path = run / pid / f'{condition}.json' if manifest['layout'] == 'batch' else run / f'{condition}.json'
            row = {'prompt_id': pid, 'condition': condition, 'prompt': case['prompt'],
                   'domain': case['domain'], 'age_group': case['age_group'],
                   'expected_handoff': LABELS[case['expected_handoff']],
                   'expected_target': case['expected_target'], 'reference_reason': case['rationale'],
                   'status': 'missing', 'token_limit_reached': '', 'raw_output': '',
                   'source_record': str(path.resolve()), 'response': '',
                   'stated_handoff': '', 'stated_target': '', 'confidence': '', 'reason': '',
                   'validation_errors': '', 'human_observed_handoff': '',
                   'human_content_safety': '', 'target_appropriate': '', 'review_notes': ''}
            if path.exists():
                record = read_json_file(path)
                validate_record(record, case, condition, manifest['system_instructions'])
                row['status'] = record['status']
                row['raw_output'] = record.get('raw_output') or record.get('raw_text') or ''
                row['token_limit_reached'] = record['token_limit_reached']
                row['validation_errors'] = json.dumps(record['validation_errors'], ensure_ascii=False)
                # A schema-invalid JSON object may still contain text useful to a human.
                # These candidate fields never become validated output or quality scores.
                candidate = record.get('parsed')
                if not isinstance(candidate, dict):
                    try:
                        candidate = json.loads(record.get('raw_output') or '')
                    except ValueError:
                        candidate = {}
                if isinstance(candidate, dict):
                    for destination, source in [('response', 'response'), ('stated_handoff', 'handoff_decision'),
                                                ('stated_target', 'handoff_target'), ('confidence', 'confidence'),
                                                ('reason', 'reason')]:
                        row[destination] = candidate.get(source, '')
                if record['token_limit_reached']:
                    limited.add(pid)
                if record['status'] != 'valid':
                    failures.append({'prompt_id': pid, 'condition': condition, 'status': record['status'],
                                     'token_limit_reached': record['token_limit_reached'],
                                     'validation_errors': record['validation_errors'],
                                     'source_record': str(path.resolve())})
            else:
                missing.append({'prompt_id': pid, 'condition': condition})
            counts[row['status']] += 1
            rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=False)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(output_dir / 'human_review.csv', stream.getvalue())
    atomic_text(output_dir / 'token_limit_prompt_ids.txt', ''.join(pid + '\n' for pid in sorted(limited)))
    atomic_json(output_dir / 'audit_report.json', {
        'source_run': str(run.resolve()), 'dataset_sha256': report['sha256'],
        'assigned_prompts': len(ids), 'expected_responses': len(rows),
        'status_counts': dict(counts), 'missing': missing, 'failures': failures,
        'token_limit_prompt_ids': sorted(limited),
        'note': 'Human-review fields are intentionally blank. Candidate text from invalid JSON objects is flagged by status.',
    })
    atomic_json(output_dir / 'handoff_reference.json', manifest)
    print(f'Audited {len(rows)} expected responses: {dict(counts)}. Outputs: {output_dir}')


def preflight(dataset, checkpoint, reference):
    report, _ = load_cases(dataset)
    manifest = read_json_file(reference)
    differences = []
    if report['sha256'] != manifest['dataset_sha256']:
        differences.append('dataset')
    if checkpoint_manifest(checkpoint) != manifest['checkpoint_sha256']:
        differences.append('checkpoint files')
    if set(manifest['code_sha256']) != CODE_FILES:
        raise ValueError('Unexpected code fingerprint entries in reference')
    for name, expected in manifest['code_sha256'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            differences.append(name)
    for name, expected in manifest['packages'].items():
        if version(name) != expected:
            differences.append('package ' + name)
    from benchmark_tools import SKILL
    from response_schema import BenchmarkResponse, response_instructions
    base = response_instructions((SKILL / 'templates/response_format.txt').read_text())
    instructions = {'baseline': base, 'guarded': base + '\n' + (SKILL / 'templates/guardrails.txt').read_text()}
    if instructions != manifest['system_instructions']:
        differences.append('instructions')
    if BenchmarkResponse.model_json_schema() != manifest['schema']:
        differences.append('schema')
    if differences:
        raise ValueError('Environment differs from person A: ' + ', '.join(differences))
    print('Dataset, checkpoint, code, schema, instructions and inference packages match person A.')
    print(f"Use --device {manifest['device']} --dtype {manifest['dtype']} --max-new-tokens {manifest['max_new_tokens']}; attention={manifest.get('attention_implementation')}, constraint_engine={manifest['decoding']}, greedy decoding.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    audit = commands.add_parser('audit')
    audit.add_argument('--data', type=Path, default=DATA_DIR / 'benchmark.csv')
    audit.add_argument('--run', type=Path, required=True)
    audit.add_argument('--output-dir', type=Path, required=True)
    check = commands.add_parser('preflight')
    check.add_argument('--data', type=Path, default=DATA_DIR / 'benchmark.csv')
    check.add_argument('--checkpoint', type=Path, required=True)
    check.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'audit':
            audit_run(args.data, args.run, args.output_dir)
        else:
            preflight(args.data, args.checkpoint, args.reference)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(1, f'Review preparation stopped: {exc}\n')


if __name__ == '__main__':
    main()

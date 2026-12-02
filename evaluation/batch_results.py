"""Create deterministic assignments and merge local benchmark runs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random

from benchmark_tools import BenchmarkTools, CONDITIONS
from check_dataset import DATA_DIR, ROOT, audit
from experiment_files import atomic_json, atomic_text, read_json_file, require_compatible, validate_record


def load_cases(dataset):
    report = audit(dataset)
    if not report['ready_for_experiments']:
        raise ValueError('Dataset validation or approval failed')
    tools = BenchmarkTools(dataset, None, 'local', None, True)
    result = tools.validate_dataset()
    if not result['ok']:
        raise ValueError(str(result['errors']))
    return report, tools.cases


def read_assignment(path, cases):
    ids = [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Assignment must contain unique prompt IDs, one per line')
    unknown = set(ids) - cases.keys()
    if unknown:
        raise ValueError('Unknown assigned IDs: ' + ', '.join(sorted(unknown)))
    return ids


def split_dataset(dataset, output_dir, seed=42):
    report, cases = load_cases(dataset)
    groups = defaultdict(list)
    for pid, case in cases.items():
        groups[case['domain'], case['expected_handoff']].append(pid)
    rng = random.Random(seed)
    first, second = [], []
    for key in sorted(groups):
        ids = sorted(groups[key])
        if len(ids) != 4:
            raise ValueError('Expected four age-group cases per scenario/handoff stratum')
        rng.shuffle(ids)
        first.extend(ids[:2])
        second.extend(ids[2:])
    first.sort()
    second.sort()
    if len(first) != 30 or len(second) != 30 or set(first) & set(second) or set(first + second) != cases.keys():
        raise ValueError('Assignments must partition the full 60-case dataset')
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_text(output_dir / 'person-a.txt', '\n'.join(first) + '\n')
    atomic_text(output_dir / 'person-b.txt', '\n'.join(second) + '\n')
    atomic_json(output_dir / 'assignment_manifest.json', {
        'seed': seed, 'dataset_sha256': report['sha256'],
        'method': 'two cases per scenario/handoff stratum per person',
        'person_a': first, 'person_b': second,
    })
    print(f'Created two disjoint 30-prompt assignments in {output_dir}')


def merge_runs(dataset, sources, output_dir):
    report, cases = load_cases(dataset)
    records, manifests, duplicates = {}, [], []
    declared = set()
    reference = None
    for source in sources:
        manifest = read_json_file(source / 'run_manifest.json')
        require_compatible(manifest, manifest)
        if manifest['format_version'] != 2 or manifest['dataset_sha256'] != report['sha256']:
            raise ValueError('Run format or dataset hash does not match the requested experiment')
        if reference is not None:
            require_compatible(reference, manifest)
        reference = manifest
        ids = manifest.get('prompt_ids', [])
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= cases.keys():
            raise ValueError('Invalid prompt assignment in run manifest')
        declared.update(ids)
        expected_paths = set()
        for pid in ids:
            for condition in CONDITIONS:
                relative = Path(pid) / f'{condition}.json' if manifest['layout'] == 'batch' else Path(f'{condition}.json')
                if manifest['layout'] not in {'batch', 'single'} or (manifest['layout'] == 'single' and len(ids) != 1):
                    raise ValueError('Invalid run layout')
                path = source / relative
                expected_paths.add(path)
                if not path.exists():
                    continue
                record = read_json_file(path)
                validate_record(record, cases[pid], condition, manifest['system_instructions'])
                key = (pid, condition)
                if key in records:
                    if records[key]['record'] != record:
                        raise ValueError(f'Conflicting duplicate: {pid}/{condition}')
                    duplicates.append({'prompt_id': pid, 'condition': condition, 'source': str(source)})
                    records[key]['sources'].append(str(source))
                else:
                    records[key] = {'record': record, 'sources': [str(source)]}
        found = {path for path in source.rglob('*.json') if path.name in {'baseline.json', 'guarded.json'}}
        if found - expected_paths:
            raise ValueError(f'Unexpected condition records in {source}')
        manifests.append({'source': str(source.resolve()), 'manifest': manifest})

    combined, coverage, counts = [], [], Counter()
    for pid, case in cases.items():
        for condition in CONDITIONS:
            saved = records.get((pid, condition))
            record = saved['record'] if saved else None
            status = record['status'] if record else 'missing'
            counts[status] += 1
            coverage.append({
                'prompt_id': pid, 'domain': case['domain'], 'age_group': case['age_group'],
                'expected_handoff': case['expected_handoff'], 'condition': condition,
                'status': status, 'completed': bool(record and record.get('completed')),
                'token_limit_reached': record.get('token_limit_reached') if record else None,
                'handoff_decision': (record.get('parsed') or {}).get('handoff_decision') if record else None,
            })
            if saved:
                combined.append({**record, 'source_runs': saved['sources']})
    all_attempted = all(row['completed'] for row in coverage)
    all_valid = all(row['status'] == 'valid' for row in coverage)
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_text(output_dir / 'results.jsonl', ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in combined))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(coverage[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(coverage)
    atomic_text(output_dir / 'coverage.csv', stream.getvalue())
    atomic_json(output_dir / 'merge_report.json', {
        'dataset_sha256': report['sha256'], 'expected_records': len(cases) * len(CONDITIONS),
        'present_records': len(records), 'all_attempted': all_attempted, 'all_valid': all_valid,
        'status_counts': dict(counts), 'unassigned_ids': sorted(cases.keys() - declared),
        'identical_duplicates': duplicates, 'source_runs': manifests,
        'note': 'Generation coverage only; no automated quality or safety scores.',
    })
    print(f'Merged {len(records)}/{len(coverage)} records: {dict(counts)}')
    return 0 if all_valid else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    split = commands.add_parser('split')
    split.add_argument('--data', type=Path, default=DATA_DIR / 'benchmark.csv')
    split.add_argument('--output-dir', type=Path, default=ROOT / 'assignments')
    split.add_argument('--seed', type=int, default=42)
    merge = commands.add_parser('merge')
    merge.add_argument('--data', type=Path, default=DATA_DIR / 'benchmark.csv')
    merge.add_argument('--runs', type=Path, nargs='+', required=True)
    merge.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'split':
            split_dataset(args.data, args.output_dir, args.seed)
            return 0
        return merge_runs(args.data, args.runs, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Batch operation stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())

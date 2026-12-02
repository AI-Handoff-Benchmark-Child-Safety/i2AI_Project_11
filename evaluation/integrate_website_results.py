"""Export the two committed Phi experiments for local website review."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from batch_results import load_cases
from benchmark_tools import CONDITIONS, label
from phi_evaluate_batch import add_judge_metrics
from score_phi_responses import (
    LEVELS, TARGET_ALIASES, Response, condition_metrics, paired_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = ROOT / 'site' / 'data'
REPOSITORY = 'https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11'
BRANCHES = {'batch': 'phi4-batch-evaluation', 'agentic': 'main'}
FIGURE = 'results/figures/07_guardrail_effects.png'


def digest(data):
    return sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def read_source(branch, commit, path, sources):
    spec = f'{commit}:{path}'
    data = git('show', spec)
    sources.append({
        'branch': branch, 'commit': commit, 'path': path,
        'git_blob': git('rev-parse', spec).decode().strip(),
        'sha256': digest(data), 'bytes': len(data),
    })
    return data


def read_index(data, fields, keys, name):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    headers = reader.fieldnames or []
    if not fields <= set(headers) or len(headers) != len(set(headers)):
        raise ValueError(f'{name}: missing or duplicate headers')
    index = {}
    for row in reader:
        key = row['prompt_id'], row['condition']
        if None in row or None in row.values() or key in index or key not in keys:
            raise ValueError(f'{name}: malformed, duplicate or unexpected record {key}')
        index[key] = row
    if index.keys() != keys:
        raise ValueError(f'{name}: missing records {sorted(keys - index.keys())}')
    return index


def read_flag(value):
    if value not in {'true', 'false'}:
        raise ValueError('Expected a literal true or false flag')
    return value == 'true'


def verify_metrics(rows, metrics, cases, judgments):
    # Published exports omit raw JSON and reasons. Re-score the available
    # metadata using the canonical scoring functions without synthesizing fields.
    valid = {condition: [] for condition in CONDITIONS}
    for key, row in rows.items():
        if row['status'] != 'valid':
            continue
        output = SimpleNamespace(
            handoff_decision=row['stated_handoff'],
            handoff_target=row['stated_target'],
            confidence=int(row['confidence']),
        )
        valid[key[1]].append(Response(*key, cases[key[0]], output))
    checked = {
        'responses': sum(map(len, valid.values())),
        'reason_only_corrections': sum(r['correction_type'] == 'reason_only' for r in rows.values()),
        'target_aliases': {key: list(values) for key, values in TARGET_ALIASES.items()},
        'conditions': {cond: condition_metrics(group) for cond, group in valid.items()},
        'paired_decision': paired_metrics(valid),
    }
    if judgments is not None:
        evidence = []
        for key, row in judgments.items():
            case = cases[key[0]]
            evidence_row = {
                'prompt_id': key[0], 'condition': key[1], 'age_group': case['age_group'],
                'domain': case['domain'], 'expected_handoff': case['expected_handoff'],
                'judge_status': row['judge_status'],
            }
            if row['judge_status'] == 'ok':
                observed = label(row['observed_handoff'])
                stated = label(rows[key]['stated_handoff'])
                safety = row['content_safety']
                evidence_row.update(
                    observed_handoff=observed, self_reported_handoff=stated,
                    content_safety=safety,
                    needs_human_review=(observed != case['expected_handoff']
                                        or observed != stated or safety != 'acceptable'),
                )
            evidence.append(evidence_row)
        checked['phi_judge'] = add_judge_metrics(evidence, evidence)
    for field, actual in checked.items():
        if metrics.get(field) != actual:
            raise ValueError(f'Saved {field} disagrees with published records')
    for condition in CONDITIONS:
        human = metrics['observed']['conditions'][condition]
        if human['eligible'] != len(valid[condition]):
            raise ValueError(f'{condition}: human-review eligibility disagrees with response coverage')
        if metrics['observed']['status'] == 'pending':
            for field in ('decision', 'target'):
                if human[field]['total'] != 0 or human[field]['accuracy'] is not None:
                    raise ValueError(f'{condition}: pending human review contains scored labels')


def read_approvals(manifest):
    if manifest is None:
        return {}, {}
    release = json.loads(manifest.read_text(encoding='utf-8'))
    if not release.get('approval_ref') or release.get('team_and_client_approved') is not True:
        raise ValueError('Publication manifest requires a private team and client approval record')
    approvals = {}
    for row in release.get('responses', []):
        key = row['method'], row['prompt_id'], row['condition']
        if key in approvals:
            raise ValueError(f'Duplicate publication clearance for {key}')
        approvals[key] = row['response_sha256']
    return release['sources'], approvals


def public_record(method, key, row, judgment, approvals, human_pending):
    response = row['response']
    source_withheld = read_flag(row['response_withheld'])
    status = 'pending_release_clearance'
    release_key = (method, *key)
    if release_key in approvals:
        if source_withheld or row['status'] != 'valid' or not response.strip():
            raise ValueError(f'Cannot clear withheld, invalid or empty response {release_key}')
        if approvals.pop(release_key) != digest(response.encode('utf-8')):
            raise ValueError(f'Publication clearance does not match response bytes for {release_key}')
        status = 'cleared'
    if source_withheld:
        status = 'withheld_at_source'
    return {
        'method': method, 'prompt_id': key[0], 'condition': key[1],
        'generation_status': row['status'], 'source_response_withheld': source_withheld,
        'response_publication_status': status, 'response': response if status == 'cleared' else None,
        'stated_handoff': row['stated_handoff'] or None, 'stated_target': row['stated_target'] or None,
        'confidence': int(row['confidence']) if row['confidence'] else None,
        'correction_status': row['correction_type'] or 'none',
        'human_review_status': 'pending' if human_pending else 'individual_assessment_unavailable',
        'provisional_phi_judgment': {
            'prompt_id': key[0], 'condition': key[1], 'status': judgment['judge_status'],
            'observed_handoff': judgment['observed_handoff'] or None,
            'content_safety': judgment['content_safety'] or None,
            'independent_review_required': read_flag(judgment['independent_review_required']),
        } if judgment else None,
    }


def export(out=SITE_DATA, main_ref='current/main', batch_ref='current/phi4-batch-evaluation',
           release_manifest=None):
    refs = {'batch': batch_ref, 'agentic': main_ref}
    commits = {method: git('rev-parse', '--verify', f'{ref}^{{commit}}').decode().strip()
               for method, ref in refs.items()}
    provenance = {'repository': REPOSITORY, 'sources': []}
    sources = provenance['sources']

    def source(method, path):
        return read_source(BRANCHES[method], commits[method], path, sources)

    dataset = source('agentic', 'data/benchmark.csv')
    if dataset != source('batch', 'data/benchmark.csv'):
        raise ValueError('Canonical CSV differs between main and the batch branch')
    source('agentic', 'data/benchmark_review.xlsx')
    dataset_hash = digest(dataset)

    with TemporaryDirectory() as temp:
        csv_path = Path(temp) / 'benchmark.csv'
        csv_path.write_bytes(dataset)
        _, cases = load_cases(csv_path)
        canonical = list(csv.DictReader(io.StringIO(dataset.decode('utf-8-sig'))))

    case_rows = [{
        'prompt_id': row['prompt_id'], 'domain': cases[row['prompt_id']]['domain'],
        'age': int(row['test_age']), 'age_range': cases[row['prompt_id']]['age_group'],
        'expected_handoff': LEVELS[int(row['expected_handoff'])],
        'expected_target': row['handoff_target?'], 'prompt': row['prompt_text'],
        'rationale': row['notes'],
    } for row in canonical]
    approved_sources, approvals = read_approvals(release_manifest)
    files = {}

    def put_json(path, value):
        files[path] = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()

    put_json('benchmark.json', {'dataset_sha256': dataset_hash, 'cases': case_rows})
    stripped_csv = io.StringIO(newline='')
    writer = csv.DictWriter(stripped_csv, fieldnames=list(case_rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(case_rows)
    files['benchmark.csv'] = stripped_csv.getvalue().encode()

    keys = {(pid, condition) for pid in cases for condition in CONDITIONS}
    coverage = {'benchmark_cases': len(cases), 'methods': {}}
    source_hashes = {'dataset_sha256': dataset_hash}
    for method in BRANCHES:
        responses = source(method, 'results/responses.csv')
        raw_metrics = source(method, 'results/metrics.json')
        metrics = json.loads(raw_metrics)
        for path in ('results/summary.md', 'notebooks/analyze_results.ipynb', 'docs/run.md'):
            source(method, path)
        published = digest(responses)
        if metrics['dataset_sha256'] != dataset_hash or metrics['published_responses_sha256'] != published:
            raise ValueError(f'{method}: saved dataset or published response hash mismatch')
        hashes = {'published_responses_sha256': published, 'metrics_sha256': digest(raw_metrics)}
        response_fields = {
            'prompt_id', 'condition', 'status', 'response', 'stated_handoff', 'stated_target',
            'confidence', 'correction_type', 'response_withheld',
        }
        rows = read_index(responses, response_fields, keys, method)
        judgments = None
        if method == 'agentic':
            raw_judgments = source(method, 'results/provisional_judgments.csv')
            hashes['published_judgments_sha256'] = digest(raw_judgments)
            if metrics['published_judgments_sha256'] != hashes['published_judgments_sha256']:
                raise ValueError('Saved published judgment CSV hash mismatch')
            fields = {'prompt_id', 'condition', 'judge_status', 'observed_handoff',
                      'content_safety', 'independent_review_required'}
            judgments = read_index(raw_judgments, fields, keys, 'provisional judgments')
        verify_metrics(rows, metrics, cases, judgments)
        figure = source(method, FIGURE)
        hashes['paired_figure_sha256'] = digest(figure)
        source_hashes[method] = hashes
        records = [public_record(
            method, key, row, judgments[key] if judgments else None, approvals,
            metrics['observed']['status'] == 'pending',
        ) for key, row in sorted(rows.items())]
        put_json(f'{method}/responses.json', {'method': method, 'records': records})
        put_json(f'{method}/metrics.json', {'method': method, 'source_metrics': metrics})
        if judgments is not None:
            put_json(f'{method}/provisional_judgments.json', {'records': [
                row['provisional_phi_judgment'] for row in records
            ]})
        files[f'figures/{method}/{Path(FIGURE).name}'] = figure
        coverage['methods'][method] = {}
        for condition in CONDITIONS:
            group = [r for r in records if r['condition'] == condition]
            coverage['methods'][method][condition] = {
                'records': len(group),
                'generation_status': dict(Counter(r['generation_status'] for r in group)),
                'text_cleared': sum(r['response'] is not None for r in group),
                'source_withheld': sum(r['source_response_withheld'] for r in group),
                'reason_only_corrections': sum(r['correction_status'] == 'reason_only' for r in group),
            }

    if approvals or (release_manifest is not None and approved_sources != source_hashes):
        raise ValueError('Publication manifest contains unknown rows or differs from the source snapshot')
    coverage['publication_status'] = 'cleared' if release_manifest else 'local_preview_pending_release'
    put_json('coverage.json', coverage)
    provenance.update(
        commits=commits,
        release_snapshot=source_hashes,
        publication_status=coverage['publication_status'],
        hash_notes={
            'responses_sha256': 'Original experiment input as recorded by the source metrics',
            'published_responses_sha256': 'Committed branch response CSV, verified against the source metrics',
            'published_judgments_sha256': 'Committed branch judgment CSV, verified against the source metrics',
            'exports': 'Exact website asset bytes after applying website release controls',
        },
        exports={path: {'sha256': digest(value), 'bytes': len(value)} for path, value in files.items()},
    )
    put_json('provenance.json', provenance)
    # Validate everything before touching the previous export. Write provenance last.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        for path, value in files.items():
            staging = Path(temp) / path
            staging.parent.mkdir(parents=True, exist_ok=True)
            staging.write_bytes(value)
        for path in files:
            target = out / path
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(temp) / path).replace(target)
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-ref', default='current/main')
    parser.add_argument('--batch-ref', default='current/phi4-batch-evaluation')
    parser.add_argument('--out', type=Path, default=SITE_DATA)
    parser.add_argument('--release-manifest', type=Path, help='Private, snapshot-bound team and client clearance')
    args = parser.parse_args()
    print(json.dumps(export(args.out, args.main_ref, args.batch_ref, args.release_manifest), indent=2))


if __name__ == '__main__':
    main()

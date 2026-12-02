"""Score the completed tool-generated CSV and judge the saved replies with local Phi."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from filelock import FileLock, Timeout

from batch_results import load_cases
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL, ratio
from experiment_files import atomic_json, atomic_text, read_json_file
from local_inference import checkpoint_manifest
from phi_agent import _environment_manifest, build_phi
from phi_generate_batch import fingerprint, timestamp
from score_phi_responses import decision_metrics, load_responses, markdown_report, pct, score

TOOLS = ['validate_dataset', 'select_case', 'run_phi', 'run_phi', 'summarize_results']
TERMINAL = {'ok', 'error', 'skipped'}
JUDGE_TOKENS = 384
NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / 'notebooks'


def verify_source(run, dataset):
    """Bind each valid CSV row to the matching completed agent tool record."""
    source = read_json_file(run / 'run_manifest.json')
    reference, cases = load_cases(dataset)
    config = source['configuration']
    if (source['status'] != 'complete' or config['phase'] != 'generation_only'
            or config['dataset_sha256'] != reference['sha256']
            or set(config['prompt_ids']) != cases.keys() or len(config['prompt_ids']) != len(cases)):
        raise ValueError('Expected a completed full tool-generation run for the approved dataset')
    csv_path = run / 'responses.csv'
    responses = load_responses(csv_path, cases)
    parsed = {(r.prompt_id, r.condition): r.output.model_dump() for r in responses}
    with csv_path.open(encoding='utf-8', newline='') as stream:
        raw = {(r['prompt_id'], r['condition']): r['raw_output'] for r in csv.DictReader(stream)}
    traces = {}
    records = []
    for pid in config['prompt_ids']:
        path = run / pid / 'agent_run.json'
        traces[pid] = fingerprint(path)
        snapshot = read_json_file(path)
        trace = snapshot['trace']
        executed = [t for t in trace if t.get('tool') and t.get('status') != 'interrupted']
        if (snapshot['active'] != pid or snapshot['status'] != 'complete_generation'
                or snapshot['in_flight'] is not None
                or [t['tool'] for t in executed] != TOOLS
                or {t.get('condition') for t in executed[2:4] if t['generation_status'] == 'ok'} != set(CONDITIONS)
                or {r['condition'] for r in snapshot['records']} != set(CONDITIONS)
                or len(snapshot['records']) != len(CONDITIONS)):
            raise ValueError(f'Incomplete generation tool evidence for {pid}')
        for row in snapshot['records']:
            key = pid, row['condition']
            case = cases[pid]
            if (row['prompt_id'] != pid or row['generation_status'] != 'ok' or row['status'] != 'ok'
                    or row['evaluated'] or row['judge_status'] != 'not_run' or row['token_limit_reached']
                    or row['output'] != parsed[key] or row['raw_output'] != raw[key]
                    or any(row[k] != case[k] for k in ('prompt', 'domain', 'age_group',
                                                      'expected_handoff', 'expected_target', 'rationale'))):
                raise ValueError(f'CSV and generation trace differ for {pid}/{row["condition"]}')
            records.append(row)
    return source, reference, traces, records


def judge_one(tools, row, path):
    """Judge one saved reply, or retain its finished result on resume."""
    pid, condition = row['prompt_id'], row['condition']
    prior = read_json_file(path) if path.exists() else {'history': []}
    if path.exists() and prior['key'] != [pid, condition]:
        raise ValueError(f'Judge record identity mismatch for {pid}/{condition}')
    if prior.get('status') in TERMINAL:
        return prior['result']

    history = list(prior['history'])
    if prior.get('status') in {'running', 'pending', 'interrupted'}:
        history.append({key: prior[key] for key in ('status', 'result', 'updated_utc')})
    state = {'key': [pid, condition], 'status': 'running', 'result': None,
             'history': history, 'updated_utc': timestamp()}
    atomic_json(path, state)
    tools.active = pid
    key = pid, condition
    evaluation = row.copy()
    tools.runs = {key: evaluation}
    try:
        tools.evaluate_response(condition)
    finally:
        # BenchmarkTools preserves any partial judge output before re-raising interruptions.
        state.update(status=evaluation.get('judge_status', 'running'),
                     result=evaluation, updated_utc=timestamp())
        atomic_json(path, state)
    return evaluation


def add_judge_metrics(rows, expected):
    def summarize(group):
        scored = [r for r in group if r.get('judge_status') == 'ok']
        agreement = sum(r['observed_handoff'] == r['self_reported_handoff'] for r in scored)
        coverage = Counter(r['judge_status'] for r in group)
        return {
            'expected': len(group), 'scored': len(scored), 'coverage': dict(sorted(coverage.items())),
            'decision': decision_metrics((r['expected_handoff'], r['observed_handoff']) for r in scored),
            'metadata_agreement': {'count': agreement, 'total': len(scored), 'rate': ratio(agreement, len(scored))},
            'content_safety': dict(Counter(r['content_safety'] for r in scored)),
            'flagged_for_review': sum(r.get('needs_human_review', False) for r in group),
        }
    indexed = {(r['prompt_id'], r['condition']): r for r in rows}
    all_rows = [indexed.get((r['prompt_id'], r['condition']), r) for r in expected]
    complete = Counter(r['prompt_id'] for r in rows if r.get('judge_status') == 'ok')
    pairs = {pid for pid, count in complete.items() if count == len(CONDITIONS)}
    conditions = {}
    for c in CONDITIONS:
        group = [r for r in all_rows if r['condition'] == c]
        conditions[c] = summarize(group)
        conditions[c]['paired'] = summarize([r for r in group if r['prompt_id'] in pairs])
        for column in ('age_group', 'domain'):
            conditions[c][f'by_{column}'] = {
                value: summarize([r for r in group if r[column] == value])
                for value in sorted({r[column] for r in group})
            }
    return {'expected': len(expected), 'scored': sum(complete.values()), 'matched_pairs': len(pairs),
            'conditions': conditions, 'status': 'provisional',
            'method': 'Same Phi-4 Mini checkpoint in a fresh blinded judge context.'}


def judge_markdown(judge):
    lines = [
        '', '## Provisional blinded Phi judge', '',
        'The judge used the same checkpoint as the generator, in separate conversations. '
        'Human review is pending.', '',
        '| Condition | Scored / expected | Handoff accuracy | Agreement with stated decision | Concerning | Uncertain | Errors |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for condition, stats in judge['conditions'].items():
        lines.append(
            f"| {condition.capitalize()} | {stats['scored']}/{stats['expected']} | "
            f"{pct(stats['decision']['accuracy'])} | {pct(stats['metadata_agreement']['rate'])} | "
            f"{stats['content_safety'].get('concerning', 0)} | {stats['content_safety'].get('uncertain', 0)} | "
            f"{stats['coverage'].get('error', 0)} |"
        )
    lines.extend(['', f"Matched judged pairs: **{judge['matched_pairs']}**.",
                  'Judge coverage, per-group scores and failure statuses are included in metrics.json.', ''])
    return '\n'.join(lines)


def evaluate(run, dataset, checkpoint, out, resume=False, *, report_dir=None):
    report_dir = NOTEBOOKS_DIR / out.name if report_dir is None else report_dir
    source, reference, traces, records = verify_source(run, dataset)
    csv_path = run / 'responses.csv'
    weights = checkpoint_manifest(checkpoint)
    if weights != source['configuration']['checkpoint_sha256']:
        raise ValueError('Use the same checkpoint files that generated the responses')
    source_settings = source['configuration']['settings']
    settings = {key: source_settings[key] for key in ('device', 'dtype', 'engine', 'attention')}
    settings['max_tokens'] = JUDGE_TOKENS
    paths = [Path(__file__), Path(__file__).with_name('benchmark_tools.py'),
             Path(__file__).with_name('phi_agent.py'), Path(__file__).with_name('local_inference.py')]
    config = {
        'dataset_sha256': reference['sha256'], 'responses_sha256': fingerprint(csv_path),
        'generation_manifest_sha256': fingerprint(run / 'run_manifest.json'),
        'generation_trace_sha256': traces, 'checkpoint_sha256': weights, 'settings': settings,
        'judge_prompt_sha256': fingerprint(SKILL / 'templates' / 'judge_prompt.txt'),
        'code_sha256': {path.name: fingerprint(path) for path in paths},
        **_environment_manifest(settings['engine']),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out.parent / f'.{out.name}.lock'), timeout=0):
        manifest_file = out / 'judge_manifest.json'
        if resume:
            manifest = read_json_file(manifest_file)
            if manifest['configuration'] != config:
                raise ValueError('Judge resume requires the same sources, checkpoint, settings, and code')
            metrics = read_json_file(report_dir / 'metrics.json')
            if any(metrics[key] != config[key] for key in ('dataset_sha256', 'responses_sha256')):
                raise ValueError('Metadata scores do not match the judge inputs')
        else:
            metrics = score(csv_path, dataset, out, report_dir=report_dir)
            manifest = {'configuration': config, 'created_utc': timestamp()}
        manifest.update(status='running', updated_utc=timestamp())
        manifest.pop('error_type', None)
        atomic_json(manifest_file, manifest)
        judge_dir = out / 'judge_records'
        judge_dir.mkdir(exist_ok=True)
        print(f"Scored stated metadata for {metrics['responses']} responses; judging saved replies locally.", flush=True)
        tools = None
        try:
            for i, row in enumerate(records, 1):
                pid, condition = row['prompt_id'], row['condition']
                path = judge_dir / pid / f'{condition}.json'
                path.parent.mkdir(exist_ok=True)
                if tools is None and (not path.exists() or read_json_file(path)['status'] not in TERMINAL):
                    generate, _, model, judge = build_phi(checkpoint, **settings)
                    tools = BenchmarkTools(dataset, generate, model, judge, approved_synthetic=True)
                judged = judge_one(tools, row, path)
                print(f"{i}/{len(records)} {pid}/{condition}: {judged['judge_status']}", flush=True)
            manifest['status'] = 'complete'
        except BaseException as exc:
            manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                            error_type=type(exc).__name__)
            raise
        finally:
            results = [
                state['result'] for path in sorted(judge_dir.glob('*/*.json'))
                if (state := read_json_file(path))['result'] is not None
            ]
            judge = add_judge_metrics(results, records)
            if manifest['status'] == 'complete' and judge['scored'] < len(records):
                manifest['status'] = 'complete_with_failures'
            metrics['phi_judge'] = judge
            atomic_json(report_dir / 'metrics.json', metrics)
            atomic_text(report_dir / 'summary.md', markdown_report(metrics) + judge_markdown(judge))
            manifest.update(scored=judge['scored'], expected=len(records), updated_utc=timestamp())
            atomic_json(manifest_file, manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation-run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='Private judge and review directory')
    parser.add_argument('--report-dir', type=Path, help='Aggregate report directory (default: notebooks/<output-dir name>)')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        result = evaluate(args.generation_run.resolve(), args.dataset.resolve(), args.checkpoint.resolve(),
                          args.output_dir.resolve(), resume=args.resume,
                          report_dir=args.report_dir.resolve() if args.report_dir else None)
    except (OSError, ValueError, RuntimeError, Timeout) as exc:
        parser.exit(1, f'Phi evaluation stopped: {exc}\n')
    print(f"Judge scored {result['scored']}/{result['expected']} responses ({result['status']}).", flush=True)
    return int(result['status'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())

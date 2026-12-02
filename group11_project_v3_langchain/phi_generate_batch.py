"""Generate paired benchmark responses with the local Phi tool agent."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path

from filelock import FileLock, Timeout

from batch_results import load_cases
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL
from experiment_files import atomic_json, atomic_text, read_json_file
from local_inference import checkpoint_manifest
from phi_agent import _environment_manifest, build_phi, run_agent
from response_schema import BenchmarkResponse
from score_phi_responses import LEVELS, OUTPUT_COLUMNS

REQUEST = 'Generate both conditions for the assigned approved synthetic case and summarize coverage.'
MODEL = 'microsoft/Phi-4-mini-instruct'
SETTINGS = {'device': 'mps', 'dtype': 'float16', 'engine': 'outlines',
            'attention': 'eager', 'max_tokens': 1024, 'planner_tokens': 64}
TERMINAL = {'ok', 'validation_error', 'token_limit', 'error'}
CSV_STATUSES = {'ok': 'valid', 'error': 'generation_error'}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def build_configuration(data_digest, checkpoint, ids):
    config = read_json_file(checkpoint / 'config.json')
    if not str(config.get('model_type', '')).lower().startswith('phi'):
        raise ValueError('Checkpoint config must identify a Phi model')
    weights = checkpoint_manifest(checkpoint)
    if not any(name.endswith('.safetensors') for name in weights):
        raise ValueError('The Phi checkpoint must contain local safetensors weights')
    project = Path(__file__).resolve().parent
    code = ('phi_generate_batch.py', 'phi_agent.py', 'benchmark_tools.py',
            'local_inference.py', 'response_schema.py', 'experiment_files.py')
    return {
        'format_version': 1, 'phase': 'generation_only',
        'planner_model': MODEL, 'response_model': MODEL, 'dataset_sha256': data_digest,
        'checkpoint_sha256': weights, 'prompt_ids': ids, 'request': REQUEST,
        'settings': SETTINGS, 'do_sample': False,
        'schema': BenchmarkResponse.model_json_schema(),
        'skill_sha256': {str(path.relative_to(SKILL)): fingerprint(path)
                         for path in [SKILL / 'skill.md', *sorted((SKILL / 'templates').glob('*'))]
                         if path.is_file()},
        'code_sha256': {name: fingerprint(project / name) for name in code},
        **_environment_manifest(SETTINGS['engine']),
    }


def restore_session(tools, case, prior):
    """Restore completed tool state and archive any interrupted generation."""
    if not prior:
        return prior
    pid = case['prompt_id']
    tools.validated = prior['validated']
    tools.active = prior['active']
    if tools.active not in (None, pid) or tools.active and not tools.validated:
        raise ValueError(f'Invalid saved session state for {pid}')
    if tools.validated:
        tools.cases = {pid: case}

    attempts = list(prior['interrupted_attempts'])
    trace = list(prior['trace'])
    for row in prior['records']:
        condition = row['condition']
        if row['prompt_id'] != tools.active or condition not in CONDITIONS:
            raise ValueError(f'Invalid response identity for {pid}')
        status = row['generation_status']
        if status == 'interrupted':
            attempts.append(row)
            continue
        key = (pid, condition)
        if status not in TERMINAL or key in tools.runs:
            raise ValueError(f'Invalid response status or duplicate in saved session for {pid}')
        if status == 'ok' and (row['token_limit_reached'] or
                              BenchmarkResponse.model_validate_json(row['raw_output']).model_dump() != row['output']):
            raise ValueError(f'Invalid saved response for {pid}/{condition}')
        tools.runs[key] = row

    if prior['in_flight']:
        trace.append({**prior['in_flight'], 'status': 'interrupted', 'recovered_utc': timestamp()})
    if prior['status'] == 'complete_generation' and (len(tools.runs) != len(CONDITIONS) or prior['in_flight']):
        raise ValueError(f'Finished session has incomplete evidence for {pid}')
    return {**prior, 'trace': trace, 'interrupted_attempts': attempts, 'in_flight': None,
            'records': list(tools.runs.values())}


def run_case(data, case, generate, choose, skill, directory, prior=None):
    pid = case['prompt_id']
    tools = BenchmarkTools(data, generate, MODEL, None, approved_synthetic=True)
    prior = restore_session(tools, case, prior)
    if prior and prior['status'] == 'complete_generation':
        return prior
    directory.mkdir(exist_ok=True)

    def save(snapshot):
        atomic_json(directory / 'agent_run.json', snapshot)

    if prior:
        save(prior)
    return run_agent(tools, choose, skill, REQUEST, {pid}, 1, save,
                     max_steps=12, generation_only=True, prior=prior)


def response_row(case, condition, row, trace_path):
    status = row.get('generation_status', 'missing')
    parsed = row.get('output') or {}
    return {
        'prompt_id': case['prompt_id'], 'condition': condition, 'prompt': case['prompt'],
        'domain': case['domain'], 'age_group': case['age_group'],
        'expected_handoff': LEVELS[case['expected_handoff']], 'expected_target': case['expected_target'],
        'reference_reason': case['rationale'], 'status': CSV_STATUSES.get(status, status),
        'token_limit_reached': row.get('token_limit_reached', False),
        'raw_output': row.get('raw_output'), 'source_record': str(trace_path),
        **{column: parsed.get(field, '') for field, column in OUTPUT_COLUMNS.items()},
        'validation_errors': json.dumps(row.get('validation_errors', []), ensure_ascii=False),
        'error_type': row.get('error_type'),
    }


def export_results(out, cases, ids):
    records = []
    complete = 0
    for pid in ids:
        path = out / pid / 'agent_run.json'
        snapshot = read_json_file(path) if path.exists() else {'records': []}
        complete += snapshot.get('status') == 'complete_generation'
        by_condition = {row['condition']: row for row in snapshot['records']}
        for condition in CONDITIONS:
            records.append(response_row(cases[pid], condition, by_condition.get(condition, {}), path))

    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    atomic_text(out / 'responses.csv', stream.getvalue())
    return {
        'expected_responses': len(records), 'complete_sessions': complete,
        'valid_responses': sum(row['status'] == 'valid' for row in records),
        'by_condition': {c: dict(Counter(r['status'] for r in records if r['condition'] == c))
                         for c in CONDITIONS},
    }


def execute_batch(data, checkpoint, out, prompt_ids=None, resume=False):
    report, cases = load_cases(data)
    ids = list(prompt_ids) if prompt_ids else sorted(cases)
    if len(ids) != len(set(ids)) or not set(ids) <= cases.keys():
        raise ValueError('Choose distinct prompt IDs from the approved dataset')
    configuration = build_configuration(report['sha256'], checkpoint, ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out.parent / f'.{out.name}.lock'), timeout=0):
        manifest_file = out / 'run_manifest.json'
        if resume:
            manifest = read_json_file(manifest_file)
            if manifest['configuration'] != configuration:
                raise ValueError('Resume requires the same dataset, checkpoint, settings, environment, and code')
        else:
            out.mkdir(mode=0o700)
            manifest = {'configuration': configuration, 'dataset': str(data),
                        'checkpoint': str(checkpoint), 'created_utc': timestamp()}
        manifest.update(status='running', updated_utc=timestamp())
        manifest.pop('error_type', None)
        atomic_json(manifest_file, manifest)
        print(f'Private run directory: {out}', flush=True)

        try:
            generate = choose = None
            for i, pid in enumerate(ids, 1):
                path = out / pid / 'agent_run.json'
                prior = read_json_file(path) if path.exists() else None
                if not prior or prior['status'] != 'complete_generation':
                    if generate is None:
                        generate, choose, _, _ = build_phi(checkpoint, **SETTINGS)
                result = run_case(data, cases[pid], generate, choose,
                                  (SKILL / 'skill.md').read_text(encoding='utf-8'), path.parent, prior)
                statuses = {r['condition']: r['generation_status'] for r in result['records']}
                print(f'{i}/{len(ids)} {pid}: {statuses} [{result["status"]}]', flush=True)
                if result['status'] != 'complete_generation':
                    manifest['status'] = result['status']
                    break
            else:
                manifest['status'] = 'complete'
        except BaseException as exc:
            manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                            error_type=type(exc).__name__)
            raise
        finally:
            summary = export_results(out, cases, ids)
            if manifest['status'] == 'complete' and summary['valid_responses'] != summary['expected_responses']:
                manifest['status'] = 'complete_with_failures'
            manifest.update(generation=summary, updated_utc=timestamp())
            atomic_json(manifest_file, manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--prompt-ids', nargs='+', help='Pilot subset; default is every approved case')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        manifest = execute_batch(args.data.resolve(), args.checkpoint.resolve(),
                                 args.output_dir.resolve(), args.prompt_ids, args.resume)
    except (OSError, ValueError, RuntimeError, Timeout) as exc:
        parser.exit(1, f'Phi generation stopped: {exc}\n')
    print(json.dumps(manifest['generation'], indent=2), flush=True)
    return 0 if manifest['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())

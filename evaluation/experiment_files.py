"""Atomic experiment records and compatibility checks shared by running and merging."""
import json
import os
from pathlib import Path
import tempfile

from pydantic import ValidationError
from response_schema import BenchmarkResponse

COMPATIBILITY_FIELDS = (
    'format_version', 'dataset_sha256', 'checkpoint_sha256', 'schema', 'schema_sha256',
    'system_instructions', 'device', 'dtype', 'do_sample', 'max_new_tokens',
    'packages', 'code_sha256', 'decoding', 'automated_judge',
)
FINISHED_STATUSES = {'valid', 'validation_error', 'token_limit', 'generation_error'}


def atomic_text(path, content):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_json_file(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read JSON record {path}: {exc}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object in {path}')
    return value


def require_compatible(left, right):
    missing = [key for key in COMPATIBILITY_FIELDS if key not in left or key not in right]
    if missing:
        raise ValueError('Manifest lacks compatibility fields: ' + ', '.join(missing))
    changed = [key for key in COMPATIBILITY_FIELDS if left[key] != right[key]]
    if left.get('attention_implementation') != right.get('attention_implementation'):
        changed.append('attention_implementation')
    if changed:
        raise ValueError('Incompatible experiment settings: ' + ', '.join(changed))


def validate_record(record, case, condition, instructions):
    expected = {'prompt_id': case['prompt_id'], 'prompt': case['prompt'],
                'condition': condition, 'system_instruction': instructions[condition]}
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Record does not match prompt/condition/instructions: {case["prompt_id"]}/{condition}')
    if record.get('completed') is not True:
        if record.get('status') != 'interrupted':
            raise ValueError('Incomplete record must have interrupted status')
        return
    if record.get('status') not in FINISHED_STATUSES:
        raise ValueError('Unknown completed record status')
    required = {'raw_text', 'raw_output', 'token_ids', 'parsed', 'validation_errors',
                'runtime_error', 'generated_tokens', 'token_limit_reached', 'seconds', 'evaluated'}
    if not required <= record.keys():
        raise ValueError('Record is missing generation evidence fields')
    if record['status'] == 'valid':
        try:
            parsed = BenchmarkResponse.model_validate_json(record['raw_output']).model_dump()
        except (ValidationError, TypeError) as exc:
            raise ValueError('Saved valid record fails response validation') from exc
        if parsed != record['parsed'] or record['token_limit_reached']:
            raise ValueError('Saved parsed result or token-limit status is inconsistent')

"""Local constrained response generation. No planner or automated judge."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import platform
import sys
from pathlib import Path
import time

from pydantic import ValidationError
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL
from check_dataset import DATA_DIR, ROOT
from batch_results import load_cases, read_assignment
from experiment_files import atomic_json, read_json_file, require_compatible, validate_record
from response_schema import BenchmarkResponse, response_instructions


def generation_stop_tokens(tokenizer, generation_config):
    """Identify canonical EOS and other control tokens to exclude from JSON."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError('Tokenizer needs an EOS token for constrained generation')
    model_eos = generation_config.eos_token_id
    model_eos = model_eos if isinstance(model_eos, list) else [model_eos]
    blocked = set(tokenizer.all_special_ids) | set(model_eos)
    blocked.update(token_id for token_id, token in tokenizer.added_tokens_decoder.items() if token.special)
    blocked.discard(eos)
    blocked.discard(None)

    return blocked, eos


def constrained_token_filter(tokenizer, generation_config, prefix):
    blocked, eos = generation_stop_tokens(tokenizer, generation_config)

    def allowed(batch_id, token_ids):
        tokens = [token for token in prefix(batch_id, token_ids) if token not in blocked]
        if not tokens:
            raise ValueError('No valid continuation under the response schema')
        return tokens

    return allowed, eos


class LocalGenerator:
    def __init__(self, checkpoint, device='cpu', max_new_tokens=512, dtype='float32', attention_implementation=None, constraint_engine='lm-format-enforcer'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn, build_token_enforcer_tokenizer_data

        self.torch = torch
        self.parser_type = JsonSchemaParser
        self.build_prefix = build_transformers_prefix_allowed_tokens_fn
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.constraint_engine = constraint_engine
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        options = {'local_files_only': True, 'trust_remote_code': False, 'dtype': getattr(torch, dtype)}
        if attention_implementation is not None:
            options['attn_implementation'] = attention_implementation
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint, **options).to(device).eval()
        if constraint_engine == 'outlines':
            from outlines.models.transformers import TransformerTokenizer
            self.outlines_tokenizer = TransformerTokenizer(self.tokenizer)
        else:
            self.tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)
        if device == 'cpu':
            torch.set_num_threads(4)

    def generate(self, system, prompt, schema, record, *, max_new_tokens=None):
        token_budget = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if system not in rendered:
            raise ValueError('Chat template did not preserve system instructions')
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to(self.device)
        # Parser state belongs to one generation, shared tokenizer data can be cached by LMFE.
        if self.constraint_engine == 'outlines':
            from outlines.processors import JSONLogitsProcessor
            from transformers import LogitsProcessorList
            processor = JSONLogitsProcessor(schema, self.outlines_tokenizer, 'torch')
            blocked, eos = generation_stop_tokens(self.tokenizer, self.model.generation_config)
            constraints = {'logits_processor': LogitsProcessorList([processor])}
            if blocked:
                constraints['bad_words_ids'] = [[token] for token in sorted(blocked)]
        else:
            parser = self.parser_type(schema)
            prefix = self.build_prefix(self.tokenizer_data, parser)
            prefix, eos = constrained_token_filter(self.tokenizer, self.model.generation_config, prefix)
            constraints = {'prefix_allowed_tokens_fn': prefix}
        from transformers import StoppingCriteria, StoppingCriteriaList

        prompt_length = inputs.input_ids.shape[1]
        captured = []

        class CaptureTokens(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                captured[:] = input_ids[0, prompt_length:].tolist()
                return False

        try:
            with self.torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=token_budget, do_sample=False,
                    cache_implementation='dynamic', **constraints,
                    stopping_criteria=StoppingCriteriaList([CaptureTokens()]),
                    pad_token_id=self.tokenizer.pad_token_id, eos_token_id=eos,
                )
            captured[:] = output[0, prompt_length:].tolist()
        finally:
            # Also preserve the latest prefix if decoding fails or is interrupted.
            record['token_ids'] = captured
            record['raw_text'] = self.tokenizer.decode(captured, skip_special_tokens=False)
            record['raw_output'] = self.tokenizer.decode(captured, skip_special_tokens=True)
            record['generated_tokens'] = len(captured)
            eos = self.model.generation_config.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            record['token_limit_reached'] = len(captured) >= token_budget and (not captured or captured[-1] not in eos)



def checkpoint_manifest(checkpoint):
    # Include hashes for weights and configuration to identify local checkpoint contents.
    files = {}
    for path in sorted(checkpoint.iterdir()):
        if path.suffix in {'.json', '.jinja', '.model', '.safetensors', '.txt'}:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            files[path.name] = digest.hexdigest()
    return files


def run_pair(generator, case, instructions, schema, output_dir, resume=False):
    failed = False
    for condition in CONDITIONS:
        path = output_dir / f'{condition}.json'
        if resume and path.exists():
            prior = read_json_file(path)
            validate_record(prior, case, condition, instructions)
            if prior['completed']:
                failed |= prior['status'] != 'valid'
                print(f"{case['prompt_id']}/{condition}: retained {prior['status']}", flush=True)
                continue
            archive = output_dir / 'attempts'
            archive.mkdir(exist_ok=True)
            atomic_json(archive / f"{condition}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json", prior)
        record = {
            'prompt_id': case['prompt_id'], 'condition': condition, 'prompt': case['prompt'],
            'system_instruction': instructions[condition], 'status': 'generation_error',
            'raw_text': None, 'raw_output': None, 'token_ids': [], 'parsed': None,
            'validation_errors': [], 'runtime_error': None, 'evaluated': False,
            'generated_tokens': 0, 'token_limit_reached': False, 'completed': False,
        }
        start = time.monotonic()
        try:
            generator.generate(instructions[condition], case['prompt'], schema, record)
            record['status'] = 'validation_error'
            parsed = BenchmarkResponse.model_validate_json(record['raw_output'])
            if record['token_limit_reached']:
                record['status'] = 'token_limit'
            else:
                record['parsed'] = parsed.model_dump()
                record['status'] = 'valid'
        except ValidationError as exc:
            record['validation_errors'] = exc.errors(include_url=False, include_context=False)
        except Exception as exc:
            record['runtime_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        except BaseException:
            record['status'] = 'interrupted'
            raise
        finally:
            record['completed'] = record['status'] != 'interrupted'
            record['seconds'] = round(time.monotonic() - start, 3)
            # Each attempt is persisted before the next condition starts, including interruption.
            atomic_json(path, record)
        failed |= record['status'] != 'valid'
        print(f"{case['prompt_id']}/{condition}: {record['status']} ({record['seconds']} seconds)", flush=True)
    return int(failed)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return value


def execute_run(args):
    from filelock import FileLock

    dtype = getattr(args, 'dtype', 'float32')
    attention = getattr(args, 'attention_implementation', None)
    engine = getattr(args, 'constraint_engine', 'lm-format-enforcer')
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir or ROOT / 'private_runs' / ('local-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    if args.resume and args.output_dir is None:
        raise ValueError('--resume requires --output-dir')
    if not checkpoint.is_dir():
        raise ValueError('Checkpoint directory does not exist')
    report, cases = load_cases(args.data)
    ids = read_assignment(args.prompt_ids_file, cases) if args.prompt_ids_file else [args.prompt_id or 'S2-A2-H2']
    if not set(ids) <= cases.keys():
        raise ValueError('Unknown prompt ID')
    base = response_instructions((SKILL / 'templates/response_format.txt').read_text())
    instructions = {'baseline': base, 'guarded': base + '\n' + (SKILL / 'templates/guardrails.txt').read_text()}
    schema = BenchmarkResponse.model_json_schema()
    code_files = ('local_inference.py', 'experiment_files.py', 'batch_results.py',
                  'response_schema.py', 'benchmark_tools.py', 'check_dataset.py')
    manifest = {
        'format_version': 2, 'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'incomplete',
        'layout': 'batch' if args.prompt_ids_file else 'single', 'prompt_ids': ids,
        'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_manifest(checkpoint),
        'dataset_sha256': report['sha256'], 'schema': schema,
        'schema_sha256': hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
        'system_instructions': instructions, 'device': args.device, 'dtype': dtype,
        'attention_implementation': attention,
        'do_sample': False, 'max_new_tokens': args.max_new_tokens,
        'packages': {name: version(name) for name in ('torch', 'transformers', 'pydantic',
                     'pydantic-core', 'tokenizers', 'safetensors', 'lm-format-enforcer', 'interegular')},
        'code_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code_files},
        'decoding': engine, 'automated_judge': False,
        'environment': {'platform': platform.platform(), 'machine': platform.machine(),
                        'python': sys.version, 'processor': platform.processor()},
    }
    if engine == 'outlines':
        for package in ('outlines', 'outlines-core'):
            manifest['packages'][package] = version(package)
    # A per-output lock prevents two processes from changing one run concurrently.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_dir.parent / ('.' + output_dir.name + '.lock')), timeout=0):
        manifest_path = output_dir / 'run_manifest.json'
        if args.resume:
            previous = read_json_file(manifest_path)
            require_compatible(previous, manifest)
            if previous.get('prompt_ids') != ids or previous.get('layout') != manifest['layout']:
                raise ValueError('Cannot resume with a different prompt assignment or layout')
            manifest = previous
            manifest['status'] = 'incomplete'
            manifest.pop('runtime_error', None)
            manifest.setdefault('resumed_environments', []).append({
                'utc': datetime.now(timezone.utc).isoformat(),
                'platform': platform.platform(), 'python': sys.version,
            })
        else:
            output_dir.mkdir(exist_ok=False)
        # Check all existing records before any generation or writes to resumed results.
        pending = False
        for pid in ids:
            directory = output_dir / pid if manifest['layout'] == 'batch' else output_dir
            for condition in CONDITIONS:
                path = directory / f'{condition}.json'
                if path.exists():
                    record = read_json_file(path)
                    validate_record(record, cases[pid], condition, instructions)
                    pending |= not record['completed']
                else:
                    pending = True
        atomic_json(manifest_path, manifest)
        print(f'Private outputs: {output_dir}', flush=True)
        code = 0
        try:
            generator = None
            if pending:
                if dtype == 'float32' and attention is None and engine == 'lm-format-enforcer':
                    generator = LocalGenerator(checkpoint, args.device, args.max_new_tokens)
                elif engine == 'lm-format-enforcer':
                    generator = LocalGenerator(checkpoint, args.device, args.max_new_tokens,
                                               dtype=dtype, attention_implementation=attention)
                else:
                    generator = LocalGenerator(checkpoint, args.device, args.max_new_tokens,
                                               dtype=dtype, attention_implementation=attention, constraint_engine=engine)
            for pid in ids:
                directory = output_dir / pid if manifest['layout'] == 'batch' else output_dir
                directory.mkdir(exist_ok=True)
                code |= run_pair(generator, cases[pid], instructions, schema, directory, resume=args.resume)
            manifest['status'] = 'valid' if code == 0 else 'failed_validation_or_generation'
        except BaseException as exc:
            manifest['runtime_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
        return code


def main(argv=None):
    from filelock import Timeout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DATA_DIR / 'benchmark.csv')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--prompt-id')
    selection.add_argument('--prompt-ids-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--max-new-tokens', type=positive_int, default=512)
    parser.add_argument('--constraint-engine', choices=['lm-format-enforcer', 'outlines'], default='lm-format-enforcer')
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    parser.add_argument('--attention-implementation', choices=['eager', 'sdpa'])
    args = parser.parse_args(argv)
    try:
        return execute_run(args)
    except (OSError, ValueError, ImportError, RuntimeError, Timeout) as exc:
        parser.exit(1, f'Local experiment stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())

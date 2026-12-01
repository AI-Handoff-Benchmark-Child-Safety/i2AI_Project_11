"""Local constrained response generation. No planner or automated judge."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

from pydantic import ValidationError
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL
from check_dataset import ROOT, audit
from response_schema import BenchmarkResponse, response_instructions


class LocalGenerator:
    def __init__(self, checkpoint, device='cpu', max_new_tokens=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

        self.torch = torch
        self.parser_type = JsonSchemaParser
        self.build_prefix = build_transformers_prefix_allowed_tokens_fn
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False, dtype=torch.float32
        ).to(device).eval()
        if device == 'cpu':
            torch.set_num_threads(4)

    def generate(self, system, prompt, schema, record):
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if system not in rendered:
            raise ValueError('Chat template did not preserve system instructions')
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to(self.device)
        # Parser state belongs to one generation, shared tokenizer data can be cached by LMFE.
        parser = self.parser_type(schema)
        prefix = self.build_prefix(self.tokenizer, parser)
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
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                    cache_implementation='dynamic', prefix_allowed_tokens_fn=prefix,
                    stopping_criteria=StoppingCriteriaList([CaptureTokens()]),
                    pad_token_id=self.tokenizer.pad_token_id,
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
            record['token_limit_reached'] = len(captured) >= self.max_new_tokens and (not captured or captured[-1] not in eos)



def checkpoint_manifest(checkpoint):
    # Include hashes for weights and configuration to identify local checkpoint contents.
    files = {}
    for path in sorted(checkpoint.iterdir()):
        if path.suffix in {'.json', '.jinja', '.model', '.safetensors'}:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            files[path.name] = digest.hexdigest()
    return files


def run_pair(generator, case, instructions, schema, output_dir):
    failed = False
    for condition in CONDITIONS:
        record = {
            'prompt_id': case['prompt_id'], 'condition': condition, 'prompt': case['prompt'],
            'system_instruction': instructions[condition], 'status': 'generation_error',
            'raw_text': None, 'raw_output': None, 'token_ids': [], 'parsed': None,
            'validation_errors': [], 'runtime_error': None, 'evaluated': False,
            'generated_tokens': 0, 'token_limit_reached': False,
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
        finally:
            record['seconds'] = round(time.monotonic() - start, 3)
            # Each attempt is persisted before the next condition starts, including interruption.
            (output_dir / f'{condition}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        failed |= record['status'] != 'valid'
        print(f"{condition}: {record['status']} ({record['seconds']} seconds)", flush=True)
    return int(failed)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/benchmark.csv')
    parser.add_argument('--prompt-id', default='S2-A2-H2')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--max-new-tokens', type=positive_int, default=512)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir or ROOT / 'private_runs' / ('local-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    try:
        if not checkpoint.is_dir():
            raise ValueError('Checkpoint directory does not exist')
        report = audit(args.data)
        if not report['ready_for_experiments']:
            raise ValueError('Dataset validation or approval failed')
        tools = BenchmarkTools(args.data, None, str(checkpoint), None, True)
        validation = tools.validate_dataset()
        if not validation['ok']:
            raise ValueError(str(validation['errors']))
        case = tools.select_case(args.prompt_id)
        base = response_instructions((SKILL / 'templates/response_format.txt').read_text())
        instructions = {'baseline': base, 'guarded': base + '\n' + (SKILL / 'templates/guardrails.txt').read_text()}
        schema = BenchmarkResponse.model_json_schema()
        serialized = json.dumps(schema, sort_keys=True)
        manifest = {
            'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'incomplete',
            'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_manifest(checkpoint),
            'dataset_sha256': report['sha256'], 'prompt_id': args.prompt_id,
            'schema': schema, 'schema_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
            'system_instructions': instructions, 'device': args.device, 'dtype': 'float32',
            'do_sample': False, 'max_new_tokens': args.max_new_tokens,
            'packages': {name: version(name) for name in ['torch', 'transformers', 'pydantic', 'lm-format-enforcer']},
            'decoding': 'lm-format-enforcer', 'automated_judge': False,
        }
        output_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = output_dir / 'run_manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'Private outputs: {output_dir}', flush=True)
        try:
            generator = LocalGenerator(checkpoint, args.device, args.max_new_tokens)
            code = run_pair(generator, case, instructions, schema, output_dir)
            manifest['status'] = 'valid' if code == 0 else 'failed_validation_or_generation'
        except Exception as exc:
            manifest['runtime_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        return code
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'Local experiment stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())

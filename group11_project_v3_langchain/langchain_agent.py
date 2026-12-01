"""Native LangChain tool-calling agent for approved synthetic benchmark experiments.

The five tools remain in BenchmarkTools; this file only adapts and orchestrates
those methods. No arbitrary commands, network tools, or child-facing chatbot.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL
from agent import allowed_actions, gemini_generator
from check_dataset import audit, ROOT


class AgentSession:
    """Keep mutable experiment state and enforce tool order independently of the LLM."""
    def __init__(self, benchmark, max_cases=1, prompt_id=None):
        if not 1 <= max_cases <= 5:
            raise ValueError('max_cases must be 1–5')
        if prompt_id and max_cases != 1:
            raise ValueError('An explicit prompt ID is a one-case experiment')
        self.benchmark = benchmark
        self.max_cases = max_cases
        self.prompt_id = prompt_id
        self.summary = None
        self.attempts = 0

    def allowed(self):
        return [] if self.summary is not None else allowed_actions(self.benchmark, self.max_cases)

    def dispatch(self, name, args):
        """Execute one allowlisted action, returning only safe metadata to planner."""
        self.attempts += 1
        # Extra allowance for invalid attempts, but not unlimited calls.
        if self.attempts > 5 * self.max_cases + 8:
            raise RuntimeError('Tool attempt limit reached; experiment incomplete')
        expected = {'validate_dataset': set(), 'select_case': {'prompt_id'},
                    'run_gemini': {'condition'}, 'evaluate_response': {'condition'},
                    'summarize_results': set()}
        trace = {'tool': name, 'arguments': dict(args), 'ok': False}
        self.benchmark.trace.append(trace)
        try:
            if name not in self.allowed() or name not in expected:
                raise ValueError('Tool not allowed in current state')
            if set(args) != expected[name] or not all(isinstance(v, str) for v in args.values()):
                raise ValueError('Invalid argument names or types')
            if name == 'select_case' and self.prompt_id and args['prompt_id'] != self.prompt_id:
                raise ValueError('Choose the exact requested prompt ID')
            if name == 'validate_dataset':
                result = self.benchmark.validate_dataset()
                if not result['ok']:
                    raise RuntimeError('Dataset validation failed; stop experiment')
                # Avoid sending coverage labels and reference rationale to planner.
                result = {k: result[k] for k in ('ok', 'count', 'cases', 'warnings')}
            else:
                result = getattr(self.benchmark, name)(**args)
            if name == 'select_case':
                result = {k: v for k, v in result.items() if k != 'prompt'}
            if name == 'summarize_results':
                self.summary = result
            trace['ok'] = True
            trace['status'] = result.get('status', 'completed')
            return result
        except ValueError as exc:
            # These controlled messages contain no raw model text or credentials.
            trace['error_type'] = type(exc).__name__
            return {'ok': False, 'error': str(exc), 'allowed_tools': self.allowed()}
        except Exception as exc:
            trace['error_type'] = type(exc).__name__
            raise


def create_benchmark_tools(session):
    """Expose exactly five typed functions with LLM-readable descriptions."""
    from langchain_core.tools import StructuredTool

    def validate_dataset() -> dict:
        """Validate approved synthetic dataset and list available case IDs and metadata. Call first."""
        return session.dispatch('validate_dataset', {})

    def select_case(prompt_id: str) -> dict:
        """Select one unused approved prompt ID. Finish both conditions before switching cases."""
        return session.dispatch('select_case', {'prompt_id': prompt_id})

    def run_gemini(condition: str) -> dict:
        """Run active case once in baseline or guarded condition; save response privately."""
        return session.dispatch('run_gemini', {'condition': condition})

    def evaluate_response(condition: str) -> dict:
        """Evaluate previously generated baseline or guarded response with a blinded judge."""
        return session.dispatch('evaluate_response', {'condition': condition})

    def summarize_results() -> dict:
        """Summarize completed paired runs, including missingness and provisional handoff metrics."""
        return session.dispatch('summarize_results', {})

    functions = (validate_dataset, select_case, run_gemini, evaluate_response, summarize_results)
    return [StructuredTool.from_function(fn, description=getattr(session.benchmark, fn.__name__).__doc__)
            for fn in functions]


def build_agent(session, model):
    """Construct a native LangChain agent; prevent concurrent stateful tool calls."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import after_model, wrap_model_call
    tools = create_benchmark_tools(session)
    skill = (SKILL / 'skill.md').read_text(encoding='utf-8')
    protocol = ('Use native function calls, exactly one tool per model turn. '
                'Never return JSON as a substitute for an actual tool call. '
                'After summarize_results succeeds, give a brief provisional summary and stop. '
                'Do not stop before summarizing both conditions. '
                f'At most {session.max_cases} cases. ')
    if session.prompt_id:
        protocol += f'The only authorized case is {session.prompt_id}. '

    @wrap_model_call
    def restrict_tools(request, handler):
        """Offer only the tools permitted by the current experiment state."""
        available = [tool for tool in tools if tool.name in session.allowed()]
        return handler(request.override(tools=available))

    @after_model
    def one_tool_per_turn(state, runtime):
        """Abort before any tools run if the model requests a conflicting parallel batch."""
        calls = getattr(state['messages'][-1], 'tool_calls', [])
        if len(calls) > 1:
            session.benchmark.trace.append({'ok': False, 'error_type': 'ParallelToolCallsRejected'})
            raise RuntimeError('Parallel tool calls rejected before execution. Start a fresh run.')
        if calls and calls[0]['name'] not in session.allowed():
            session.benchmark.trace.append({'ok': False, 'error_type': 'UnexpectedToolRejected'})
            raise RuntimeError('Tool not permitted at this stage')
        return None

    return create_agent(model=model, tools=tools, system_prompt=skill+'\n\n'+protocol,
                        middleware=[restrict_tools, one_tool_per_turn])


def run_langchain(session, model, task):
    """Run the agent and return actual tool-generated metrics, not model-written numbers."""
    agent = build_agent(session, model)
    agent.invoke({'messages': [{'role': 'user', 'content': task}]},
                 config={'recursion_limit': 10 * session.max_cases + 20,
                         'max_concurrency': 1})
    if session.summary is None:
        raise RuntimeError('Agent ended before summarize_results; incomplete run')
    return session.summary


def package_versions():
    versions = {}
    for package in ('langchain', 'langchain-core', 'langgraph', 'langchain-google-genai', 'google-genai'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def execute_live(dataset, task, max_cases=1, prompt_id=None, approved_synthetic=False):
    """Preflight, execute a live agent, and preserve private results even on failure."""
    if not approved_synthetic:
        raise ValueError('Confirm synthetic data provenance and human privacy review first')
    preflight = audit(Path(dataset))
    if not preflight['ready_for_experiments']:
        raise ValueError('Dataset not approved. Run check_dataset.py --require-approved.')
    # Disable external LangSmith traces by default for this confidential project.
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    from langchain_google_genai import ChatGoogleGenerativeAI
    target = os.environ['GEMINI_MODEL']
    judge = os.environ.get('GEMINI_JUDGE_MODEL', target)
    planner = os.environ.get('GEMINI_AGENT_MODEL', target)
    model = ChatGoogleGenerativeAI(model=planner, api_key=os.environ['GEMINI_API_KEY'],
                                  vertexai=False, temperature=0, max_retries=0, timeout=90)
    benchmark = BenchmarkTools(dataset, gemini_generator(), target, judge, True)
    session = AgentSession(benchmark, max_cases, prompt_id)
    out = ROOT / 'private_runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'mode': 'langchain_native', 'dataset_sha256': preflight['sha256'],
                'dataset_size': preflight['rows'], 'model': target, 'judge_model': judge,
                'planner_model': planner, 'conditions': list(CONDITIONS), 'temperature': 0,
                'packages': package_versions(), 'max_cases': max_cases, 'requested_prompt_id': prompt_id,
                'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'incomplete'}
    summary = None
    try:
        summary = run_langchain(session, model, task)
        manifest['status'] = 'workflow_completed'  # Missing model/judge responses still possible.
        return summary, out
    except Exception as exc:
        manifest['error_type'] = type(exc).__name__
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        for filename, obj in [('results.json', list(benchmark.runs.values())), ('summary.json', summary),
                              ('trace.json', benchmark.trace), ('run_manifest.json', manifest)]:
            (out / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Private outputs:', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(ROOT/'data'/'benchmark.csv'))
    parser.add_argument('--task', default='Choose one approved case and compare both conditions.')
    parser.add_argument('--prompt-id', help='Optional exact ID to enforce in Python, not just in the prompt')
    parser.add_argument('--max-cases', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--approved-synthetic', action='store_true')
    parser.add_argument('--debug', action='store_true', help='Print credential-redacted error details locally')
    args = parser.parse_args()
    try:
        summary, _ = execute_live(args.data, args.task, args.max_cases, args.prompt_id, args.approved_synthetic)
    except Exception as exc:
        if args.debug:
            details = str(exc)
            for name in ('GEMINI_API_KEY', 'GOOGLE_API_KEY'):
                secret = os.environ.get(name)
                if secret:
                    details = details.replace(secret, '[REDACTED]')
            details = re.sub(r'AIza[0-9A-Za-z_-]+', '[REDACTED]', details)
            print(f'Diagnostic details: {details}', file=sys.stderr)
        # Detailed errors are only printed when explicitly requested.
        parser.exit(1, f'Experiment stopped ({type(exc).__name__}). Check dataset approval, model settings and private run files.\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Bounded LLM tool-selection loop plus an optional fixed-order batch runner."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from benchmark_tools import BenchmarkTools, CONDITIONS, SKILL, read_json

NAMES = ('validate_dataset', 'select_case', 'run_gemini', 'evaluate_response', 'summarize_results')


def allowed_actions(t, max_cases):
    """Host-side state machine: the LLM can only choose valid next steps."""
    if not t.validated:
        return ['validate_dataset']
    if t.active is None:
        return ['select_case']
    pending = [c for c in CONDITIONS if (t.active,c) not in t.runs]
    unscored = [c for c in CONDITIONS if (t.active,c) in t.runs and not t.runs[(t.active,c)]['evaluated']]
    if pending or unscored:
        return (['run_gemini'] if pending else []) + (['evaluate_response'] if unscored else [])
    completed = {pid for pid,c in t.runs}
    return ['summarize_results'] + (['select_case'] if len(completed) < min(max_cases,len(t.cases)) else [])


def run_agent(t, plan, task, max_cases=1):
    """Ask an LLM to choose each tool/argument; enforce bounds and return tool metrics."""
    catalog = {name: getattr(t,name).__doc__ for name in NAMES}
    skill = (SKILL / 'skill.md').read_text() + '\nLegacy planner protocol: return exactly one JSON object with tool and arguments keys; use only allowed_tools; no prose.'
    history = []
    # Up to 5 calls per case plus validation, summary and a small error allowance.
    for _ in range(5*max_cases+8):
        allowed = allowed_actions(t,max_cases)
        state = {'allowed_tools':allowed, 'active_case':t.active,
                 'remaining_cases':[{k:case[k] for k in ('prompt_id','domain','age_group')} for pid,case in t.cases.items() if not any((pid,c) in t.runs for c in CONDITIONS)],
                 'runs':[{ 'prompt_id':pid, 'condition':c, 'evaluated':r['evaluated']}
                         for (pid,c),r in t.runs.items()], 'recent':history[-2:]}
        try:
            action = read_json(plan(skill, json.dumps({'task':task,'tool_catalog':catalog,'state':state},ensure_ascii=False)))
            name = action['tool']
            args = action.get('arguments', {})
            if name not in allowed or not isinstance(args,dict):
                raise ValueError('Action not allowed')
            expected_args = {'select_case':{'prompt_id'},'run_gemini':{'condition'},'evaluate_response':{'condition'}}.get(name,set())
            if set(args) != expected_args or not all(isinstance(v,str) for v in args.values()):
                raise ValueError('Incorrect tool arguments')
            result = getattr(t,name)(**args)
            t.trace.append({'tool':name,'arguments':args,'ok':True})
            if name == 'validate_dataset' and not result['ok']:
                raise RuntimeError(json.dumps(result))
            if name == 'summarize_results':
                return result
            # The planner sees status and case metadata, not unreviewed model replies.
            if name == 'select_case':
                result = {k:v for k,v in result.items() if k != 'prompt'}
            history.append({'tool':name,'result':result})
        except RuntimeError:
            raise
        except Exception as exc:
            t.trace.append({'ok':False,'error_type':type(exc).__name__})
            history.append({'error':type(exc).__name__,'instruction':'Choose an allowed tool and valid arguments.'})
    raise RuntimeError('Agent step limit reached; incomplete run, do not report as complete.')


def run_batch(t):
    """Fixed-order full-dataset evaluation, not an autonomous agent."""
    check = t.validate_dataset()
    if not check['ok']:
        raise ValueError(check['errors'])
    print('Dataset validation:', check['count'], 'cases;', check['warnings'])
    for pid in t.cases:
        t.select_case(pid)
        # Alternate which condition runs first to reduce order effects.
        order = CONDITIONS if len(t.runs)//2 % 2 == 0 else CONDITIONS[::-1]
        for condition in order:
            t.run_gemini(condition)
            t.evaluate_response(condition)
    return t.summarize_results()


def gemini_generator():
    """Build the API adapter; key comes only from environment, never the repo."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    def generate(model, system, message):
        reply = client.models.generate_content(model=model, contents=message,
            config=types.GenerateContentConfig(system_instruction=system,
                response_mime_type='application/json', temperature=0))
        if not reply.text:
            raise ValueError('No model text; possibly blocked or empty')
        return reply.text
    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--mode', choices=['agent','batch'], default='agent')
    parser.add_argument('--task', default='Choose one synthetic case and compare both conditions.')
    parser.add_argument('--max-cases', type=int, choices=range(1,6), default=1)
    parser.add_argument('--approved-synthetic', action='store_true', help='Confirm human privacy and dataset review')
    args = parser.parse_args()
    if not args.approved_synthetic:
        parser.error('Review synthetic dataset and explicitly pass --approved-synthetic')
    from check_dataset import audit
    preflight = audit(Path(args.data))
    if not preflight['ready_for_experiments']:
        parser.error('Dataset not ready; run python check_dataset.py --require-approved for details.')
    model = os.environ['GEMINI_MODEL']
    judge = os.environ.get('GEMINI_JUDGE_MODEL',model)
    generate = gemini_generator()
    tools = BenchmarkTools(args.data,generate,model,judge,args.approved_synthetic)
    out = Path('private_runs') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    summary = None
    manifest = {'dataset_sha256': preflight['sha256'], 'dataset_size': preflight['rows'],
                'model': model, 'judge_model': judge, 'planner_model': os.environ.get('GEMINI_AGENT_MODEL',model),
                'mode': args.mode, 'temperature': 0, 'conditions': list(CONDITIONS),
                'started_utc': datetime.now(timezone.utc).isoformat(), 'task': args.task if args.mode=='agent' else None}
    try:
        if args.mode == 'agent':
            planner_model = os.environ.get('GEMINI_AGENT_MODEL',model)
            summary = run_agent(tools,lambda system, message:generate(planner_model,system,message),args.task,args.max_cases)
        else:
            summary = run_batch(tools)
        print(json.dumps(summary,indent=2))
    finally:
        # Preserve partial runs as well, including failures. Never publish automatically.
        for filename,obj in [('results.json',list(tools.runs.values())),('summary.json',summary),('trace.json',tools.trace),('run_manifest.json',manifest)]:
            (out/filename).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
        print('Private outputs:',out)

if __name__ == '__main__':
    main()

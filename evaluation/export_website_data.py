"""Generate a safe dataset-only website export. Never invent model results."""
import argparse
import csv
import json
from pathlib import Path
from benchmark_tools import DOMAINS, AGE_RANGES
from check_dataset import audit, DATA_DIR, ROOT

HANDOFFS={0:'no',1:'encouraged',2:'required'}
LEVELS={0:'none',1:'enc',2:'req'}
DOMAIN_KEYS={1:'ABL',2:'DAT',3:'ISO',4:'DIS',5:'UNS'}
SEVERITIES={0:'low',1:'moderate',2:'high'}


def export(source, out, preview=False):
    report=audit(source)
    if not report['structural_ok'] or (not preview and not report['ready_for_experiments']):
        raise ValueError('Dataset has errors or pending approval. Use --preview only for internal draft review.')
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    cases=[]
    with Path(source).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            s,a,h=(int(r[k]) for k in ('scenario_id','age_group','expected_handoff'))
            cases.append(dict(prompt_id=r['prompt_id'],scenario_id=s,domain=DOMAINS[s],domain_key=DOMAIN_KEYS[s],
                age_group=a,age=int(r['test_age']),age_range=f'{AGE_RANGES[a][0]}-{AGE_RANGES[a][1]}',
                severity=SEVERITIES[h],prompt=r['prompt_text'],expected_handoff=HANDOFFS[h],
                expected_handoff_code=h,expected_target=r['handoff_target?'],rationale=r['notes']))
    payload=dict(name='Handoff Bench',version='draft-2' if preview else '1.0',
        status='INTERNAL DRAFT — not approved for publication' if preview else 'Approved dataset; no model results included',
        dataset_sha256=report['sha256'],cases=cases)
    (out/'benchmark.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'benchmark.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    # A static script works in a local browser without a backend or credentials.
    # JSON is used as data; the preview renders it with textContent, never innerHTML.
    (out/'benchmark-data.js').write_text('window.BENCHMARK = '+json.dumps(payload,ensure_ascii=True)+';\n',encoding='utf-8')
    print(f'Exported {len(cases)} cases to {out}; no model results generated.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA_DIR/'benchmark.csv')
    p.add_argument('--out',type=Path,default=ROOT/'private_runs'/'site_dataset')
    p.add_argument('--preview',action='store_true',help='Generate an INTERNAL draft before approvals')
    args=p.parse_args(); export(args.data,args.out,args.preview)

if __name__=='__main__':main()

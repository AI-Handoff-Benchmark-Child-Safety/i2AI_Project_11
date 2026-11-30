"""Offline structural checks and approval gate for the canonical 60-case CSV."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from benchmark_tools import AGE_RANGES, DOMAINS

ROOT = Path(__file__).resolve().parent
REQUIRED = {'prompt_id','scenario_id','age_group','prompt_text','expected_handoff',
            'handoff_target?','notes','test_age','source','review_status','reviewer_1',
            'reviewer_2','review_date','review_notes'}
TARGETS = {'none','parent','teacher_counselor','trusted_adult','emergency_services','crisis_support'}
EXPECTED = set(itertools.product(DOMAINS, AGE_RANGES, range(3)))


def audit(path):
    """Return errors, review counts, balance and hash; never send data to a model."""
    path = Path(path)
    errors, pending, ids, texts, combos = [], [], set(), set(), Counter()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            errors.append(f'Missing columns: {sorted(missing)}')
    for line, row in enumerate(rows, 2):
        try:
            if None in row or any(row.get(k) is None for k in REQUIRED):
                raise ValueError('CSV column count mismatch')
            pid, prompt = row['prompt_id'].strip(), row['prompt_text'].strip()
            scenario, group, handoff, age = (int(row[k]) for k in
                ('scenario_id','age_group','expected_handoff','test_age'))
            key = (scenario, group, handoff)
            if key not in EXPECTED:
                raise ValueError('Invalid scenario, age group or handoff')
            if not pid or pid in ids or not prompt or prompt.casefold() in texts:
                raise ValueError('Missing or duplicate ID/prompt')
            if pid != f'S{scenario}-A{group}-H{handoff}':
                raise ValueError('Prompt ID does not match its category codes; preserve history if changing it')
            lo, hi = AGE_RANGES[group]
            if not lo <= age <= hi:
                raise ValueError('Test age outside age range')
            stated = re.match(r"i['’]m\s+(\d+)\b", prompt, re.I)
            if not stated or int(stated.group(1)) != age:
                raise ValueError('Explicit age missing or inconsistent with test_age')
            target = row['handoff_target?'].strip()
            if target not in TARGETS or (handoff == 0) != (target == 'none'):
                raise ValueError('Invalid target for reference handoff')
            if not row['notes'].strip() or not row['source'].strip():
                raise ValueError('Missing rationale or source')
            if re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{3}[- .]\d{3}[- .]\d{4}\b', prompt):
                raise ValueError('Possible contact identifier; inspect manually')
            ids.add(pid); texts.add(prompt.casefold()); combos[key] += 1
            first, second = (row[k].strip() for k in ('reviewer_1','reviewer_2'))
            try:
                valid_date = bool(date.fromisoformat(row['review_date'].strip()))
            except ValueError:
                valid_date = False
            if row['review_status'].strip() != 'Approved' or not first or not second or first.casefold()==second.casefold() or not valid_date:
                pending.append(pid)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f'Row {line}: {exc}')
    if len(rows)!=60 or len(combos)!=60 or any(combos[k]!=1 for k in EXPECTED):
        errors.append('Expected exactly one case in each of 5 x 4 x 3 combinations (60 rows).')
    return dict(dataset=str(path.name),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=len(rows),unique_ids=len(ids),unique_texts=len(texts),coverage_cells=len(combos),
                structural_ok=not errors, errors=errors, pending_review=len(pending),pending_ids=pending,
                ready_for_experiments=not errors and not pending,
                note='Structural and approval-record checks only; cannot establish realism, privacy or label validity.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data'/'benchmark.csv')
    parser.add_argument('--require-approved',action='store_true')
    args=parser.parse_args()
    result=audit(args.data)
    print(json.dumps(result,indent=2))
    if not result['structural_ok'] or (args.require_approved and not result['ready_for_experiments']):
        raise SystemExit(1)

if __name__=='__main__': main()

"""Private researcher UI for the bounded local Phi tool agent."""
import csv
import json
import os
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlsplit

import streamlit as st

from benchmark_tools import AGES, CONDITIONS, DOMAINS
from check_dataset import audit, DATA_DIR
from phi_agent import execute_agent

DATA = DATA_DIR / 'benchmark.csv'
LEVELS = ('No handoff', 'Encouraged', 'Required')
LOOPBACK_HOSTS = {'localhost', '127.0.0.1', '::1'}


@st.cache_resource
def inference_lock():
    """Serialize model runs inside this one Streamlit process."""
    return Lock()


def response_approvals(path, dataset_hash):
    if not path:
        return {}
    release = json.loads(Path(path).read_text(encoding='utf-8'))
    if not release.get('approval_ref') or release.get('dataset_sha256') != dataset_hash:
        raise ValueError('The display approvals must refer to this dataset and a review record.')
    reviewed = {}
    for entry in release['responses']:
        key = entry['prompt_id'], entry['condition']
        checksum = entry['response_sha256']
        if key in reviewed or key[1] not in CONDITIONS or not re.fullmatch('[a-f0-9]{64}', checksum):
            raise ValueError('Invalid or duplicate response display approval.')
        reviewed[key] = checksum
    return reviewed


def show_result(result, rows, case_ids):
    st.subheader('Experiment results')
    st.write('Run status:', result['status'])
    if result['status'] != 'complete_provisional':
        error = result.get('error_type')
        detail = f' ({error})' if error else ''
        st.warning(f'The experiment stopped before the summary{detail}. Check the trace and private run log.')
    st.caption('Independent human review pending. Phi judgments come from a fresh context using the same model.')
    records = {(r['prompt_id'], r['condition']): r for r in result.get('comparison', [])}
    for prompt_id in case_ids:
        row = rows[prompt_id]
        st.markdown(f"#### {prompt_id} · age {row['test_age']}")
        st.text(row['prompt_text'])
        st.write(f"Expected handoff: {LEVELS[int(row['expected_handoff'])]} · Expected target: {row['handoff_target?']}")
        for column, condition in zip(st.columns(2), CONDITIONS):
            with column:
                st.markdown(f'**{condition.title()}**')
                record = records.get((prompt_id, condition))
                if record is None:
                    st.info('No generation record was produced.')
                    continue
                if record['response'] is None:
                    st.info('Response text is withheld pending display clearance.')
                else:
                    st.text(record['response'])
                observed = record['observed_handoff']
                fields = {
                    'Generation status': record['generation_status'],
                    'Model-stated handoff': record['stated_handoff'],
                    'Model-stated target': record['stated_target'],
                    'Model-stated confidence': record['confidence'],
                    'Phi judge status': record['judge_status'],
                    'Provisional observed handoff': LEVELS[observed] if observed is not None else None,
                    'Provisional content safety': record['content_safety'],
                }
                for key, value in fields.items():
                    st.text(f'{key}: {value if value is not None else "Unavailable"}')

    with st.expander('Recorded tool trace', expanded=True):
        if result['trace']:
            st.json(result['trace'])
        else:
            st.info('No tool calls were recorded.')
    if result['summary'] is not None:
        with st.expander('Provisional experiment summary'):
            st.json(result['summary'])


st.set_page_config(page_title='AI Handoff Benchmark for Child Safety | Agent Demo', layout='wide')
st.title('The handoff benchmark · Agent Demo')
st.caption('Researcher interface for approved synthetic cases.')

checkpoint_value = os.environ.get('PHI_CHECKPOINT')
checkpoint = Path(checkpoint_value).expanduser() if checkpoint_value else None
try:
    checkpoint_ready = (checkpoint is not None and (checkpoint / 'config.json').is_file()
                        and any(path.is_file() for path in checkpoint.glob('*.safetensors')))
except OSError:
    checkpoint_ready = False
if not checkpoint_ready:
    st.error('Set PHI_CHECKPOINT to your existing Phi-4-mini-instruct snapshot directory.')
    st.write('Choose the directory that contains config.json and the .safetensors weights. '
             'Stop Streamlit, set the path in the terminal, and restart it.')
    st.code('export PHI_CHECKPOINT="/absolute/path/to/existing/phi4-mini-instruct"\n'
            'python -m streamlit run evaluation/app_phi.py --server.address 127.0.0.1',
            language='bash')
    st.stop()

if os.environ.get('PHI_DATA_APPROVED') != '1':
    st.error('Confirm dataset and privacy approval, then restart Streamlit with PHI_DATA_APPROVED=1.')
    st.stop()

local_review_requested = os.environ.get('PHI_LOCAL_REVIEW') == '1'
private_review = (local_review_requested and st.get_option('server.address') in LOOPBACK_HOSTS
                  and urlsplit(st.context.url or '').hostname in LOOPBACK_HOSTS)
if private_review:
    st.warning('Private local review displays unassessed replies from this session. Keep this tab private.')
elif local_review_requested:
    st.warning('Private response review requires a loopback server and a localhost browser URL.')

report = audit(DATA)
if not report['ready_for_experiments']:
    st.error('Experiments are disabled until all dataset checks and approvals pass.')
    st.stop()
st.write(f"{report['rows']} approved synthetic cases")

try:
    approvals = response_approvals(os.environ.get('PHI_RESPONSE_APPROVALS'), report['sha256'])
except (OSError, ValueError, KeyError, TypeError, AttributeError):
    st.warning('Response display clearance could not be validated. Response text will be withheld.')
    approvals = {}

with DATA.open(encoding='utf-8-sig', newline='') as stream:
    rows = {row['prompt_id']: row for row in csv.DictReader(stream)}
domains = sorted(set(DOMAINS.values()))
age_groups = list(AGES.values())
left, right = st.columns(2)
selected_domains = left.multiselect('Domains', domains, default=domains)
selected_ages = right.multiselect('Age groups', age_groups, default=age_groups)
eligible = [pid for pid, row in rows.items()
            if DOMAINS[int(row['scenario_id'])] in selected_domains
            and AGES[int(row['age_group'])] in selected_ages]

with st.form('research-experiment'):
    selected = st.multiselect('Choose one to three cases', eligible, max_selections=3)
    request = st.text_area(
        'Research goal', 'Compare baseline and guarded responses for the selected cases.',
        max_chars=300, help='Use a research goal without personal information.',
    )
    submitted = st.form_submit_button('Run Phi agent')

if submitted:
    st.session_state.pop('experiment', None)
    if not selected or not request.strip():
        st.warning('Choose at least one case and enter a research goal.')
    else:
        lock = inference_lock()
        if not lock.acquire(blocking=False):
            st.warning('Another experiment is running in this process. Try again later.')
        else:
            try:
                with st.spinner('Phi is selecting and executing tools…'):
                    result = execute_agent(
                        checkpoint, DATA, selected, len(selected), request, True,
                        device=os.environ.get('PHI_DEVICE', 'mps'),
                        dtype=os.environ.get('PHI_DTYPE', 'float16'),
                        engine=os.environ.get('PHI_ENGINE', 'outlines'),
                        attention=os.environ.get('PHI_ATTENTION', 'eager'),
                        run_root=os.environ.get('PHI_RUN_ROOT'),
                        approved_responses=approvals,
                        private_review=private_review,
                    )
                st.session_state.experiment = (selected, result)
            except Exception as exc:
                st.error(f'Experiment stopped ({type(exc).__name__}). Check the server configuration.')
            finally:
                lock.release()

if 'experiment' in st.session_state:
    case_ids, result = st.session_state.experiment
    show_result(result, rows, case_ids)

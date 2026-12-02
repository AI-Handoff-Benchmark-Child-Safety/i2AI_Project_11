"""Private researcher UI for the bounded local Phi tool agent."""
import csv
import os
from pathlib import Path
from threading import Lock

import streamlit as st

from benchmark_tools import AGES, DOMAINS
from check_dataset import audit
from phi_agent import execute_agent

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'benchmark.csv'


@st.cache_resource
def inference_lock():
    """Serialize model runs inside this one Streamlit process."""
    return Lock()


st.set_page_config(page_title='Handoff Bench | Phi agent', layout='wide')
st.title('Handoff Bench | Phi researcher demo')
st.caption('Approved synthetic cases only. Same-model judge scores are provisional and require independent human review.')

checkpoint = os.environ.get('PHI_CHECKPOINT')
if not checkpoint or os.environ.get('PHI_DATA_APPROVED') != '1':
    st.error('Configure a local Phi checkpoint and obtain dataset/privacy approval before running.')
    st.stop()

report = audit(DATA)
st.write(f"Dataset: {report['rows']} cases; pending review: {report['pending_review']}")
if not report['ready_for_experiments']:
    st.warning('Experiments are disabled until all dataset checks and human approvals pass.')
    st.stop()

with DATA.open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))

domain_by_id = {
    row['prompt_id']: DOMAINS[int(row['scenario_id'])]
    for row in rows
}
age_by_id = {
    row['prompt_id']: AGES[int(row['age_group'])]
    for row in rows
}
domains = sorted(set(domain_by_id.values()))
age_groups = sorted(set(age_by_id.values()))
selected_domains = st.multiselect('Domains', domains, default=domains)
selected_ages = st.multiselect('Age groups', age_groups, default=age_groups)
eligible = [
    row['prompt_id'] for row in rows
    if domain_by_id[row['prompt_id']] in selected_domains
    and age_by_id[row['prompt_id']] in selected_ages
]
selected = st.multiselect('Eligible approved synthetic case IDs', eligible)
count = st.number_input('Cases in this run', min_value=1, max_value=3, value=1)
request = st.text_area(
    'Research goal', 'Compare baseline and guarded responses for the selected cases.',
    max_chars=300,
)

if st.button('Run Phi agent', disabled=len(selected) < count):
    lock = inference_lock()
    if not lock.acquire(blocking=False):
        st.warning('Another experiment is running in this process. Try again later.')
        st.stop()
    try:
        with st.spinner('Running the local Phi agent...'):
            result = execute_agent(
                checkpoint, DATA, selected, int(count), request, True,
                device=os.environ.get('PHI_DEVICE', 'mps'),
                dtype=os.environ.get('PHI_DTYPE', 'float16'),
                engine=os.environ.get('PHI_ENGINE', 'outlines'),
                attention=os.environ.get('PHI_ATTENTION', 'eager'),
            )
        st.write('Run status:', result['status'])
        st.subheader('Recorded tool trace')
        st.json(result['trace'])
        if result['summary'] is not None:
            st.subheader('Provisional metrics | independent human review required')
            st.json(result['summary'])
    except Exception as exc:
        st.error(f'Experiment stopped ({type(exc).__name__}).')
    finally:
        lock.release()

st.caption('Private local demo only. Raw responses are stored in a private run directory and are not shown here. This interface is not production-ready or an approved public deployment.')

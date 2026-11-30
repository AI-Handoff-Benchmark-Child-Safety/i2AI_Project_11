"""Optional researcher-facing local/private Streamlit interface (not for children)."""
import csv
from pathlib import Path
import streamlit as st
from check_dataset import audit, ROOT
from langchain_agent import execute_live

st.set_page_config(page_title='Handoff Bench | Research demo', layout='wide')
st.title('Handoff Bench — research agent')
st.caption('Synthetic benchmark only. No real child messages or personal information. Provisional scores require human review.')
dataset = ROOT / 'data' / 'benchmark.csv'
report = audit(dataset)
st.write(f"Dataset: {report['rows']} cases; pending review: {report['pending_review']}")
if not report['ready_for_experiments']:
    st.warning('Experiments are disabled until all reference labels and reviewers are recorded.')
    st.stop()
with dataset.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
by_id = {r['prompt_id']: r for r in rows}
selected = st.selectbox('Approved synthetic benchmark case', list(by_id))
st.write(by_id[selected]['prompt_text'])
confirmed = st.checkbox('Our team confirmed the synthetic dataset, privacy and permission for this experiment.')
if st.button('Run one paired experiment', disabled=not confirmed):
    try:
        summary, out = execute_live(dataset, f'Evaluate approved prompt {selected} under both conditions.',
                                    prompt_id=selected, approved_synthetic=True)
        st.session_state['summary'] = summary
        st.success('Workflow completed. Inspect scored and missing counts before interpreting results.')
    except Exception as exc:
        st.session_state.pop('summary', None)
        st.error(f'Workflow stopped ({type(exc).__name__}). Check the server terminal and private run files.')
if 'summary' in st.session_state:
    st.json(st.session_state['summary'])
st.caption('This is a local/private prototype. Do not expose a credential-backed endpoint publicly without authentication and quotas. Raw outputs stay server-side.')

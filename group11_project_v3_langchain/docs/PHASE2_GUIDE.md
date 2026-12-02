# Phi tool agent guide

## Purpose

`phi_agent.py` is a small interactive planner that uses Phi-4-mini-instruct to choose
among the five Python tools in `benchmark_tools.py`. At every step, the host creates a
menu containing only currently legal actions. Phi returns one constrained JSON integer
choice; Python checks it and dispatches the selected tool. The planner cannot call
arbitrary functions, execute code, access the network, or change tool arguments.

This is a bounded local demo for one to three approved synthetic cases. It is separate
from the fixed-order 60-case batch workflow in `local_inference.py`.

## Set up a local environment

Use the Python version and dependency lock documented for the team's checkpoint. From
this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.lock.txt
python -m unittest -v test_phi_agent.py test_offline.py test_dataset.py test_response_schema.py
```

Extract the Phi checkpoint outside Git and use its absolute directory path. The model
loads locally with remote code disabled. No API key, hosted model, Gemini package, or
LangChain package is used.

## Data approval gate

The canonical `data/benchmark.csv` now has 60 rows marked `Approved`, following the
project team's approval. Reviewer identities and approval dates are not recorded in the
shared files. Keep the team's signoff record with the project. The CLI flag
`--approved-synthetic` is not a substitute for human review: the dataset validator
still rejects unapproved rows.

For development, `data/example_synthetic.csv` is a clearly labeled fixture. Its results
are software tests, not benchmark findings. Check the frozen canonical file with:

```bash
python check_dataset.py --require-approved
```

## Run the local agent

Example using only the synthetic fixture and a CPU smoke configuration:

```bash
python phi_agent.py \
  --checkpoint /absolute/path/to/phi4-mini-instruct \
  --data data/example_synthetic.csv \
  --ids DEMO-001 DEMO-002 \
  --count 1 \
  --request "Compare baseline and guarded responses for the selected case." \
  --approved-synthetic \
  --device cpu --dtype float32 --engine lm-format-enforcer --attention eager
```

Use an approved canonical dataset and approved IDs only after the team's human
approval. The interactive agent accepts one to three cases and defaults to the
documented Phi MPS/float16/Outlines settings. It permits a different condition order.
The normal paired batch workflow retains its separate 512-token default and all existing
assignments, manifests, records, merger, and review exports.

Phi gets only the current legal action menu and a research request. Candidate case IDs
are hidden because the canonical IDs encode expected handoff values; the menu shows
only a candidate alias, domain, and age group. Generator inputs contain only the
condition instructions and synthetic prompt. The judge gets only that prompt, the
child-facing response, and judge instructions in a fresh conversation. Generation and
judge status are recorded independently. Same-model judge results are provisional and
all require independent human review.

Each run is saved privately under `private_runs/phi-agent/<run-id>/` with an atomic
manifest and `agent_run.json`. The private file retains raw outputs for authorized
review. CLI and UI return only run status, action trace, and provisional summary; they
do not print child-facing responses.

## Optional local Streamlit interface

```bash
python -m pip install -r requirements-app.txt
export PHI_CHECKPOINT=/absolute/path/to/phi4-mini-instruct
export PHI_DATA_APPROVED=1  # only after actual review and privacy approval
streamlit run app_phi.py
```

Optional settings are `PHI_DEVICE`, `PHI_DTYPE`, `PHI_ENGINE`, and `PHI_ATTENTION`.
The app is a local/private prototype; it has a one-process lock and is not a secured
multi-user deployment. Do not expose it publicly without authentication, per-user data
isolation, resource limits, secure logging, and explicit approval.

## Batch evaluation remains separate

After dataset approval, the full-benchmark workflow remains the existing paired local
runner. Use `local_inference.py` with `assignments/person-a.txt` or
`assignments/person-b.txt`; merge the private output directories with
`batch_results.py`. Follow `PHI_HANDOFF.md` for the reproducible two-computer setup.
Do not mix interactive records with the 120 expected batch condition records.

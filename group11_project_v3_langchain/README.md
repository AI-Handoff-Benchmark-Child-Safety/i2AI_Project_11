# Handoff Bench local project

This folder contains the approved-data gate, paired local inference pipeline, bounded
Phi tool agent, and private review workflow. It is a researcher project, not an app for
children.

The directory name retains a legacy `langchain` label. The active agent uses Phi with
Python-controlled tools and the child-safety skill; LangChain code and dependencies
are no longer used.

> **Current data status:** the project team reports approving all 60 canonical
> benchmark rows, and their `review_status` values are now `Approved`. Reviewer
> identities and approval dates remain blank in the shared files. The clearly
> synthetic `data/example_synthetic.csv` is for software tests only. No live Phi
> agent run or public deployment is verified.

See [`docs/PHI_AGENT_MIGRATION_SUMMARY.md`](docs/PHI_AGENT_MIGRATION_SUMMARY.md) for
changed files, verification results, and remaining live checks.

## Phi tool agent

`phi_agent.py` uses the local Phi-4-mini-instruct checkpoint for planning, response
generation, and judging. At each step, Phi selects an integer from a constrained JSON
menu. Python checks the menu choice against the current state and invokes exactly one
of five documented tools. This is model-directed tool selection with Python dispatch;
a live checkpoint demo is still required to verify its behavior for course evaluation.
The agent handles one to three approved cases per run.
Canonical prompt IDs encode handoff labels, so the planner menu shows case aliases,
domain, and age group instead of raw IDs. The generator and judge get fresh, separate
contexts; the same-model judge is provisional and every judged record requires
independent human review.

The agent records private manifests, traces, and raw results under
`private_runs/phi-agent/<run-id>/`. Its command-line and Streamlit results omit
child-facing response text. There is no API, Gemini, or LangChain dependency in this
workflow.

### Five tools

1. `validate_dataset()` checks case structure and the human approval status.
2. `select_case(prompt_id)` selects an eligible, unused case without exposing the
   reference label to the tested model.
3. `run_phi(condition)` generates one baseline or guarded response and preserves
   generation errors and partial output.
4. `evaluate_response(condition)` sends only the synthetic prompt and response to a
   separate same-checkpoint judge context. Generation and judge status remain distinct;
   every same-model judgment is marked for independent review.
5. `summarize_results()` reports provisional matched-pair metrics, missingness, and
   age/domain breakdowns. It does not publish results.

The planner protocol and data/release policies are in
[`skills/child-safety-benchmark/skill.md`](skills/child-safety-benchmark/skill.md).
`templates/response_format.txt` applies to both conditions; `guardrails.txt` is added
only for guarded generation; `judge_prompt.txt` guides the blinded judge. The human
review and experiment manifest templates remain available for reviewers.

## Setup and tests

Use the project’s Python 3.12 environment and install the pinned local dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.lock.txt
python -m unittest -v test_phi_agent.py test_offline.py test_dataset.py test_response_schema.py
```

Run the dataset gate for the approved canonical data:

```bash
python check_dataset.py --require-approved
```

The approved fixture can be used to exercise a local checkpoint without treating its
output as research evidence:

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

The project team reports approving the canonical dataset, and its prompt statuses and
revision decisions are marked `Approved`. Reviewer identities and dates remain blank
in the shared files. Confirm the team's signoff and privacy/provenance records before
research runs. `--approved-synthetic` does not override the CSV approval checks.

## Optional local researcher interface

Install the separate Streamlit requirements and configure the approved local dataset
and checkpoint only after review:

```bash
python -m pip install -r requirements-app.txt
export PHI_CHECKPOINT=/absolute/path/to/phi4-mini-instruct
export PHI_DATA_APPROVED=1
streamlit run app_phi.py
```

The app is a private local prototype with a one-process lock. It is not production-ready
or approved for public access. A hosted deployment would require authentication,
per-user isolation, resource limits, secure logs, and separate approval.

## Full benchmark batch workflow

The fixed-order 60-case paired pipeline remains separate and unchanged. Its default
generation limit remains 512 tokens. See [`docs/PHI_HANDOFF.md`](docs/PHI_HANDOFF.md)
for matching environments, assignment-based runs, resume behavior, merge checks, and
human review. Keep batch assignments, run records, merger outputs, and review exports
intact; do not mix them with interactive agent records.

## Key files

- `phi_agent.py`: constrained planner, action menu, local checkpoint adapter, private
  run writer, and CLI.
- `benchmark_tools.py`: five stateful tools and provisional metric calculations.
- `local_inference.py`: paired full-benchmark response generator.
- `batch_results.py`, `experiment_files.py`: assignments, atomic records, resume, and
  merge validation.
- `app_phi.py`: optional local researcher interface; `app.py` remains a compatibility
  entry point.
- `test_phi_agent.py`, `test_offline.py`, `test_batch_runs.py`: controller, tool, and
  batch fixture tests.

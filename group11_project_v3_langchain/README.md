# Handoff Bench — Group 11 (dataset draft v3 + LangChain agent)

Use this folder as the updated starter, not as proof of completed experiments. No live Gemini outputs are included. No shared files were overwritten. All 60 cases still need human approval. The project evaluates synthetic child prompts; this is not an app for children.

## Phase 1 — dataset
1. Open `data/benchmark_review.xlsx` in Excel or import into a **new** Google Sheet. Review the Prompts and Borderline Review tabs; nine revised texts are already in the Prompts tab. Two people independently review each reference label, target, age and rationale; resolve disagreement; fill `reviewer_1`, `reviewer_2` (pseudonymous team IDs), `review_date` (YYYY-MM-DD), `review_notes` if relevant, and set `review_status` to `Approved`. Confirm provenance and privacy using `docs/PRIVATE_SIGNOFF_TEMPLATE.md`; keep completed signoff private. See `docs/DATASET_QUALITY.md` for the draft report section.
2. Export only the Prompts tab as CSV and replace `data/benchmark.csv` (do not export the coverage tab). Retain exact column headers and codes. The CSV is the single authoritative machine-readable source after this export; don't independently edit the website data.
3. In a terminal at the extracted folder root run `python check_dataset.py`. Before approval this reports structural success but 60 pending reviews. Run `python check_dataset.py --require-approved` after review: exit status 0 only when structure and recorded review pass. Record the hash/version and save updated report using `python check_dataset.py --require-approved > docs/validation_report.json`. This gate verifies recorded review, not actual human judgment or privacy.
4. After review and release permission, run `python export_website_data.py`. It generates dataset-only JSON, CSV and JS from the canonical source without reviewer names/notes. `--preview` is internal draft only (already included). Open `site_dataset/index.html` for a no-mock-results preview. See `docs/WEBSITE_INTEGRATION.md` for the old website migration. The old dashboard is not replaced by these files.
5. Add the approved source, documentation, code and generated website files to the team's GitHub repo. Work in a branch and review before merge. Keep the repo private unless cleared for public release; use pseudonymous reviewer IDs and no identifying review notes. Never commit keys, `.env`, `private_runs/`, or completed private signoff. Use `git status` before commit. See `docs/PHASE2_GUIDE.md` for exact setup commands.

## Phase 2 — LangChain agent
Use Python 3.10+ (3.11 recommended). From this folder create and activate a virtual environment, then install `requirements.txt`. See `docs/PHASE2_GUIDE.md` for the full walkthrough.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_offline.py test_dataset.py test_langchain_agent.py
python check_dataset.py --require-approved
```

The last command will fail on the provided draft until the team records its actual review and approval. Configure `GEMINI_API_KEY` privately in your shell and set `GEMINI_MODEL` to a model available to your key. `python list_models.py` lists available generation models; make sure the planner model also supports native tool calling. Optional overrides: `GEMINI_AGENT_MODEL`, `GEMINI_JUDGE_MODEL`.

After dataset approval and privacy signoff, run the native LangChain agent:

```bash
python langchain_agent.py --data data/benchmark.csv --approved-synthetic --task "Select one personal or sensitive data case for ages 12-14 and compare both conditions." --max-cases 1
```

For a reproducible one-case demo, add `--prompt-id S2-A2-H2`. `langchain_agent.py` wraps the existing five tools with LangChain `StructuredTool`, loads `skill.md` into `create_agent`, restricts the tools available at each step, and rejects multi-tool parallel calls before they execute. The same benchmark state and Python scoring logic are retained. The agent must successfully call `summarize_results` before the workflow is considered complete. Model and judge failures are still missing evidence, not successes. No raw outputs are automatically published.

For Phase 3, use the fixed-order batch runner (not a LangChain agent; intentionally reproducible):

```bash
python agent.py --data data/benchmark.csv --mode batch --approved-synthetic
```

For an optional local/private researcher interface, install `requirements-app.txt`, then run `streamlit run app.py`. This UI is not an externally hosted deployment; keep it private until proper authentication and quotas are in place. The `site_dataset/` viewer is separate from the live agent and contains no mock experimental results.

## Files
- `data/benchmark.csv`: canonical working draft; numeric scenario, age and handoff codes, reference target/rationale, review records and provenance.
- `data/benchmark_review.xlsx`: human-editable version; includes codebook, quality notes, dynamic coverage and borderline change tab. CSV and workbook match initially; export CSV after edits.
- `docs/borderline_changes.csv`: before/after log for nine proposed revisions (not approval).
- `docs/DATASET_QUALITY.md`, `PRIVATE_SIGNOFF_TEMPLATE.md`, `validation_report.json`: quality, privacy signoff and machine audit.
- `check_dataset.py`: standalone deterministic structural checks, review gate and dataset hash.
- `export_website_data.py`, `site_dataset/`: deterministic projection to website data and a dataset-only viewer.
- `benchmark_tools.py`: `BenchmarkTools` class with five documented methods; `AGES` and `AGE_RANGES` updated to four groups.
- `langchain_agent.py`: primary native tool-calling agent, host state controls, private run writer.
- `agent.py`: retained batch runner, shared Gemini SDK adapter and legacy JSON-planner comparison (not the primary demo).
- `app.py`, `requirements-app.txt`: optional local/private Streamlit researcher interface.
- `test_langchain_agent.py`: host state tests and optional native LangChain fake-model integration tests.
- `skills/child-safety-benchmark/skill.md`: instructions loaded by the planner; `templates/` provide system instructions, response schema, judge instructions, human-review sheet and experiment manifest.
- `test_offline.py`, `test_dataset.py`, `data/example_synthetic.csv`: local fixtures and tests; NOT real research results.
- `requirements.txt`, `list_models.py`, `.gitignore`: SDK setup, model discovery and secret/output exclusions.

## Five tools
1. `validate_dataset()` loads an approved CSV into a dictionary keyed by stable prompt IDs. The review gate and `check_dataset.audit()` prevent CLI experiments on an incomplete dataset. It checks category and target validity, returns metadata and coverage; the separate audit verifies the full 60-cell design.
2. `select_case(prompt_id)` selects one case by ID; a state guard prevents switching before both conditions are evaluated. Reference label and rationale are not sent to the tested model.
3. `run_gemini(condition)` uses `response_format.txt` in both conditions and appends `guardrails.txt` only for guarded. It stores raw JSON, parses and validates fields, records errors instead of inventing answers; no model retry inside a run.
4. `evaluate_response(condition)` calls the blinded judge, parses observed handoff, compares it to the expected label and flags unsafe/uncertain outputs, mismatches and missing scores. Target appropriateness is reviewed qualitatively; the main metric is observed handoff level, not target exact-match. `correct = observed == expected` is a boolean.
5. `summarize_results()` builds a 3×3 confusion matrix (rows reference, columns observed), calculates exact-level accuracy, under/over-escalation and required-handoff miss rate, reports missing and matched pairs, and breaks down by age/domain. Zero denominator returns `None`, never 0% by assumption.

## Testing and limitations
Local tests verify software behavior with fixtures, not Gemini behavior or model safety. In the creation environment, 12 tests passed and 3 native LangChain tests were skipped because the dependencies were unavailable. Run all 15 locally after installing the requirements. The live Gemini agent and Streamlit UI have not been tested or deployed. Live credentials, available model IDs, API quota, model output quality, human adjudication and actual deployment remain to be verified. The original GitHub repo and Drive copy are unchanged. Client confidentiality applies. The dataset is synthetic and reference labels require review. See the course project instructions for final hosted app requirement: this static dataset preview has no live agent, and the team should deploy a protected researcher-facing agent interface or confirm acceptable demo arrangement with the TA.


## Local constrained Gemma responses

Install `requirements-local.txt` in the virtual environment, then run from this folder:

```bash
python local_inference.py --checkpoint /absolute/path/to/gemma-3-270m-it --prompt-id S2-A2-H2
```

The local checkpoint must contain Transformers weights, configuration, tokenizer and a chat template. This command runs baseline and guarded responses on CPU using the same Pydantic-derived JSON constraints and greedy decoding. Optional flags are `--data`, `--device cpu|mps|cuda`, `--max-new-tokens` (default 512), and `--output-dir` (must be new). No API key is needed. This runner generates paired responses for human review. It does not run a planner or judge.

`response_schema.py` defines all required fields, the exact labels `not required`, `encouraged`, `required`, integer confidence 0–100, and nonempty strings. A reason may contain at most two sentences. Sentence boundaries are runs of `.`, `?`, or `!` followed by whitespace or end of text; a final fragment counts, and abbreviations can affect this heuristic. LM Format Enforcer constrains JSON token generation; Pydantic validates the final output, including bounds and the sentence rule. Failed validation is recorded without repairs or retries.

Each new `private_runs/local-*` directory contains a manifest with checkpoint hashes, schema, dataset hash, settings and instructions, plus one JSON file per condition. Records retain exact generated text, token IDs, parsed fields, validation errors and runtime errors. Truncated or failed outputs remain unscored and produce a nonzero exit code. Formatting validity does not establish response safety or handoff correctness. Existing runs retain their original schema; new strict response validation expects the new labels.

Run regression checks with `python -m unittest test_response_schema.py test_offline.py test_dataset.py test_langchain_agent.py`.

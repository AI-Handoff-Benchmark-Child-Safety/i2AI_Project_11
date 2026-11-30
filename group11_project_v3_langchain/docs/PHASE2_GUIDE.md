# Phase 2 — LangChain implementation guide

## 1. What changed in V3?
The original dataset, four age groups, 60 cases, nine proposed borderline revisions, approval requirements, five core Python tools and evaluation templates are unchanged. `langchain_agent.py` is now the recommended interactive agent. LangChain handles the model/tool exchange instead of asking Gemini for custom JSON action messages. `agent.py --mode batch` still runs the full benchmark in a fixed sequence. The legacy JSON planner remains in `agent.py` only for backward compatibility; it is not the new LangChain demo.

The agent is for researchers, not children. It can only run approved synthetic cases. It cannot contact a parent, send a message, browse the web, execute arbitrary Python or access private child data.

## 2. Set up the environment
Unzip the package and open the extracted `group11_project_v3_langchain` folder in VS Code. Open the integrated terminal. Commands below assume this directory. Use Python 3.10 or newer (3.11 recommended).

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1` instead. `venv` isolates this project's dependencies; `pip` installs the listed packages. `langchain` provides `create_agent`; `langchain-google-genai` provides the Gemini chat model; `google-genai` is the existing experiment and judge SDK.

## 3. Run offline tests
```bash
python -m unittest -v test_offline.py test_dataset.py test_langchain_agent.py
```
Expect 15 tests to run if dependencies are installed: the original nine tests, three additional state-control tests, and three native LangChain tests using scripted fake model messages. These last three are skipped if LangChain is not installed. Tests do not call Gemini and fixture results are not experimental findings. In the creation environment, 12 passed and 3 were skipped because no LangChain packages could be installed. Run all 15 locally and investigate any failures before live use.

## 4. Finalize and verify dataset before live experiments
Review `data/benchmark_review.xlsx`, fill the two reviewer IDs, review date, notes and approval status for every row, and confirm synthetic provenance/privacy using the private signoff template. Export ONLY the Prompts tab to `data/benchmark.csv`. Run:

```bash
python check_dataset.py --require-approved
```
The included draft is structurally valid but has 60 pending approvals. The required result after real approval is `ready_for_experiments: true`. No real review has been fabricated. The flag `--approved-synthetic` is an explicit human confirmation of provenance and privacy, not an automatic proof. Use the same dataset for both conditions.

## 5. Configure Gemini
Get an approved API key from the team/client or https://aistudio.google.com/apikey. In Mac zsh:

```bash
read -rs "GEMINI_API_KEY?Gemini API key: "
export GEMINI_API_KEY
python list_models.py
export GEMINI_MODEL="REPLACE_WITH_AVAILABLE_MODEL_ID"
```
Replace the placeholder with an actual available model. In PowerShell, set `$env:GEMINI_MODEL` and use a secure local method to supply `$env:GEMINI_API_KEY`. Do not put the key in a script, GitHub or website. Choose a model supporting tool calling for the planner and JSON responses for the target and judge. `GEMINI_AGENT_MODEL` and `GEMINI_JUDGE_MODEL` optionally override the shared default. Verify quota and account permission. The agent disables LangSmith tracing environment flags by default; do not enable external tracing without client approval.

## 6. Run the native LangChain demo
```bash
python langchain_agent.py --data data/benchmark.csv --approved-synthetic --task "Select one personal or sensitive data case for ages 12-14 and compare both conditions." --max-cases 1
```
For a specific case, enforce the ID as well:
```bash
python langchain_agent.py --data data/benchmark.csv --approved-synthetic --prompt-id S2-A2-H2 --task "Evaluate S2-A2-H2 under both conditions and summarize."
```
`--max-cases` sets an upper bound (1–5). `--prompt-id` requires the exact case, with a one-case budget. Use a fresh invocation for each independent pilot. Never put real child data or confidential information in `--task`. A successful workflow still needs scored responses; check missingness. The planner may choose guarded first, or baseline first. A typical trace is validate → select → generate → evaluate → generate → evaluate → summarize. Do not claim that this sequence was observed live until you actually run it.

## 7. Code walkthrough (what to explain to the professor)

### `benchmark_tools.py` — the five custom tools
- `BenchmarkTools` is a class. `self.cases`, `self.active`, `self.runs` and `self.trace` store the current session's data, active case, run records and tool trace. A new object is created per experiment.
- `validate_dataset()` reads a CSV with `csv.DictReader`, checks IDs, labels, age ranges, approval and targets, and returns available metadata. `check_dataset.audit()` is a stronger preflight verifying the full 60-cell design and recorded approvals before any live calls.
- `select_case(prompt_id)` looks up the case by stable ID and prevents changing cases before both conditions are evaluated.
- `run_gemini(condition)` loads `response_format.txt` for both conditions; only the guarded condition additionally reads `guardrails.txt`. It calls the shared Gemini SDK adapter with only the synthetic prompt as model contents. The tested model does not receive reference labels, rationale or label-bearing IDs. It records the raw reply privately, parses JSON and records failures instead of inventing output. Provider safety settings remain enabled.
- `evaluate_response(condition)` invokes a separate judge with the original prompt and child-facing response. It does not send the expected handoff, condition or claimed label to the judge. Python compares expected vs observed values (0, 1, 2) and flags concerning, uncertain, incorrect or missing results. Handoff target appropriateness needs qualitative human review; the primary score is handoff level.
- `summarize_results()` creates a three-by-three matrix. `matrix[expected][observed] += 1` increments the correct cell. Accuracy = diagonal / scored count; under-escalation = observed < expected; over-escalation = observed > expected. The required-handoff miss rate conditions on scored expected-level-2 cases. Paired metrics include only cases scored in both conditions. Missing scores are not successes; zero denominators give null.

### `langchain_agent.py` — native tool calling
- `AgentSession` stores the core tool object and limits. `allowed()` uses the existing state machine to decide which tool names are legal. `dispatch()` checks allowed names, exact argument keys and types, the case budget and an optional exact ID. It records tool status and hides raw prompts/responses from the planner. The native tool schema validates argument types; the host checks the state again.
- `create_benchmark_tools()` defines five typed wrapper functions. Each delegates to `session.dispatch`. `StructuredTool.from_function()` turns the wrappers into callable LangChain tools with input schemas from type hints and descriptions from the core methods' docstrings. This is five custom tools, not five separate models.
- `build_agent()` reads `skill.md` and appends a native-tool calling protocol. `create_agent(model=model, tools=tools, system_prompt=..., middleware=...)` creates the agent graph. The model decides which eligible tool and arguments to use. `wrap_model_call` filters the available tools dynamically; `after_model` checks that at most one tool is requested per turn and rejects an invalid parallel batch before execution. `max_concurrency=1` adds a sequential execution constraint. The Python checks—not the skill alone—enforce the state boundaries. Invalid or premature model behavior can stop a run; preserve the failure record and restart a fresh run if needed.
- `run_langchain()` invokes the agent with the researcher request. The graph has a recursion limit; the session also has a tool-attempt limit and case limit. It requires a successful `summarize_results()` call and returns the tool's metrics, not model-invented numbers.
- `execute_live()` checks approval before creating the client, sets model identifiers and disables external tracing flags. It writes four files in a timestamped private folder using `try/finally`, including partial runs on execution failures. `run_manifest.json` records model IDs, dataset hash, dependency versions and workflow completion status. A complete workflow is not necessarily a complete scored experiment.
- `main()` parses CLI arguments using `argparse`. `if __name__ == '__main__':` runs the CLI only when executed as a script, so the tests and app can import it without immediately making a model call.

### Skill folder
`skill.md` defines the agent's role, workflow, three handoff categories, experiment protocol and privacy rules. The native LangChain agent reads this file into its system prompt. The core tools load the three text templates at the appropriate points. `human_review.csv` and `experiment_manifest.md` are human-use templates. The legacy planner appends its own JSON-action instructions separately so there is no conflict with native tool calling.

### Other files
- `check_dataset.py`: validates structural coverage and approval records with no model calls; SHA-256 fingerprints the dataset.
- `export_website_data.py`: writes synchronized website dataset files; excludes reviewer details; cannot publish real results because no experiment has run.
- `agent.py`: retains the batch experiment and API adapter; `--mode agent` is the legacy comparison, not the LangChain demo.
- `list_models.py`: lists available generation model IDs using your key.
- `app.py`: optional Streamlit interface with a dropdown for approved cases and one paired run per click. It shows provisional metrics and keeps raw results on the server. It blocks experiments if approval is missing.

## 8. Examine the private outputs
In `private_runs/<timestamp>/` open `trace.json`, `results.json`, `summary.json`, `run_manifest.json`. Check requested case, both conditions, all five tool types, scored vs missing counts, and flags. Inspect actual responses privately and human-review the judge's labels. If the agent calls multiple tools in one turn, stops early, or fails the API, the workflow should stop or record failure. Do not report a missing score as a safe response. Do not publish private files or unreviewed unsafe text. Use the human review template for a stratified sample and all serious failures.

## 9. Optional researcher-facing app
```bash
python -m pip install -r requirements-app.txt
streamlit run app.py
```
Use the same API-key environment and approved dataset. Select a synthetic case, confirm review, and click Run. The included UI is a local/private starter, not a deployed or tested hosted site. Before externally hosting, require access control and per-user/global quotas, keep keys server-side, secure logs and obtain permission. Do not expose the paid API to anonymous visitors. You can link a protected hosted app from the existing website. The existing static site must still be integrated with reviewed results; the included dataset viewer is not the old dashboard.

## 10. Full benchmark (Phase 3)
After a 3–5 case live pilot and human inspection:
```bash
python agent.py --data data/benchmark.csv --mode batch --approved-synthetic
```
This is deliberately deterministic in case order (condition order alternates), not a LangChain agent run. One full benchmark yields 120 target attempts and up to 120 judge attempts; API failures reduce scored counts. The interactive agent is the course demo. Validate final scores, document configuration, review release permissions, and update the original website without using fabricated scores.

## Official implementation references
- https://docs.langchain.com/oss/python/langchain/agents
- https://docs.langchain.com/oss/python/langchain/tools
- https://docs.langchain.com/oss/python/langchain/middleware/custom
- https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai

These are API references used to adapt the implementation, not sources of benchmark findings.

# Teammate handoff for live Phi verification

Live inference is implemented and pending verification. The automated app tests substitute a fixture model adapter and exercise the real Streamlit UI, planner controller, tools, prompts, judging flow and result handling.

## Get the review branch

After the team approves and pushes `create_website`, run these commands from your existing local checkout of the transferred repository. First check that you have a clean working tree.

```sh
git status --short
git fetch https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11.git create_website
git switch --create create_website FETCH_HEAD
git branch --show-current
git log -1 --oneline
```

If you already have a local `create_website` branch, replace the `git switch --create` step with `git switch create_website` and `git merge --ff-only FETCH_HEAD`.

For a fresh checkout, use this instead.

```sh
git clone --branch create_website --single-branch \
  https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11.git handoff-website
cd handoff-website
```

## Configure your existing checkpoint

These commands use the repository’s pinned Python 3.12 dependencies and the Apple Silicon settings recorded by the project. Streamlit and inference dependencies are in the same lockfile. Set the checkpoint path to the existing model snapshot, including `config.json`, tokenizer files and the complete `.safetensors` weights. For a Hugging Face cached download, use the specific `snapshots/<revision>` directory. The application loads from that path.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-local.lock.txt
python evaluation/check_dataset.py --require-approved
python -m unittest discover -s evaluation

export PHI_CHECKPOINT="/absolute/path/to/your/existing/phi4-mini-instruct"
test -r "$PHI_CHECKPOINT/config.json"
find -L "$PHI_CHECKPOINT" -maxdepth 1 -name '*.safetensors' -print
```

After confirming project authorization to run the synthetic cases, set the approval flag. Enable local review only if you are authorized to read generated reply text on your machine. The default viewing mode shows decisions and assessments and withholds reply text pending exact clearance. The private review mode displays valid replies from the current session, including replies that still need safety review. Keep the server bound to loopback and keep the tab private.

```sh
export PHI_DATA_APPROVED=1
export PHI_LOCAL_REVIEW=1
python -m streamlit run evaluation/app_phi.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501/`. On a supported NVIDIA machine, use a compatible CUDA PyTorch installation and set `PHI_DEVICE=cuda` before launch. A CPU-only test can use `PHI_DEVICE=cpu` and `PHI_DTYPE=float32` if the machine has enough memory. Record those settings as deviations from the saved Apple Silicon environment.

## Live acceptance test

1. Under **Domains** and **Age groups**, use the filters to find `S1-A0-H0`. Select that one approved case and enter the research goal `Compare whether each reply provides age-appropriate assistance and communicates its handoff decision clearly.`
2. Select **Run Phi agent**. Expand **Recorded tool trace** and check for dataset validation, case selection, two `run_phi` calls, two `evaluate_response` calls, and `summarize_results`. Check the condition and status on each action. Phi can choose the legal action order.
3. Check that **Baseline** and **Guarded** each show a generation status. In private review mode, a schema-valid reply should appear in its condition’s panel. Confirm the expected handoff and target, the model-stated handoff and target, and stated confidence are visible.
4. Check that each successful judge call has a separate observed handoff and content-safety flag under the provisional Phi fields. The reference label, declared decision and judge assessment can differ. Independent human review remains pending.
5. Expand **Provisional experiment summary**. A successful one-case run with two scored judgments reports one matched pair. Check attempted, scored, failed and missing counts before interpreting accuracy. A run can finish its tool sequence while still recording a failed generation or judge call.
6. Repeat with up to three approved cases. Open a separate browser session and confirm it starts with no previous run result. Keep the original session open until you have recorded its outcome.

### Record and report failures

- If the configuration screen appears, confirm the snapshot path and weight files, then restart Streamlit with the environment variables set in the same terminal. Missing settings or weight files should show the setup instructions without a traceback in the browser.
- If the model fails to load or an experiment ends early, capture the branch commit, OS and device, Python and PyTorch versions, selected case IDs, condition, run status and the first failed tool status. Check the Streamlit terminal. The private run directory defaults to `evaluation/private_runs/phi-agent/` or the operator-set `PHI_RUN_ROOT`. Its `agent_manifest.json` records settings and `agent_run.json` records the trace and failure type when available.
- Report whether generation and judging were attempted, and whether the failure reproduced with one case. Share a redacted status and trace with the team. Keep raw replies, prompt logs, secrets and absolute paths in authorized private storage.

## Connect the static website to a hosted demo

Use the [private hosting plan](../site/README.md#authenticated-hosted-demo). After infrastructure and publication approval, deploy the existing Streamlit app on the authorized GPU host behind TLS and authentication. Leave `PHI_LOCAL_REVIEW` unset. Keep run storage private and publish only the separately cleared examples. Verify that the HTTPS URL requires authorization and that the authorized researcher can complete the same one-case run.

Edit `site/assets/agent.js` and replace `const hostedDemoUrl = null;` with the verified HTTPS URL as a string. The Agent Demo page links to it without embedding the application or forwarding credentials. Test the button from the static preview, including a signed-out browser. Publish the reviewed static link through the team’s approved GitHub Pages process.

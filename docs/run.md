# Run the agentic Phi evaluation

Run these commands from the repository root. Use Python 3.12 and a local Microsoft Phi-4-mini-instruct checkpoint with safetensors weights. The full-benchmark generation command uses Apple MPS with float16, eager attention, and Outlines. The saved reports cover the same 60 approved prompts under baseline and guarded conditions.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-local.lock.txt
python evaluation/check_dataset.py --require-approved
python -m unittest discover -s evaluation
```

## Streamlit researcher interface

Follow the [teammate live-test guide](teammate-live-test.md) for checkout, checkpoint configuration, private response comparison and reporting. Live Phi inference is pending verification. Set `PHI_CHECKPOINT` to your existing snapshot directory and set `PHI_DATA_APPROVED=1` after confirming dataset and privacy approval.

```sh
export PHI_CHECKPOINT=/absolute/path/to/phi4-mini-instruct
export PHI_DATA_APPROVED=1
python -m streamlit run evaluation/app_phi.py --server.address 127.0.0.1
```

To run a single approved case from the CLI:

```sh
python evaluation/phi_agent.py --checkpoint "$PHI_CHECKPOINT" \
  --ids S3-A2-H2 --approved-synthetic
```

In Streamlit, filter by age or domain, select one to three cases, and click **Run Phi agent** to compare baseline and guarded responses. The comparison and recorded tool statuses stay in the current browser session. The demo writes private artifacts under `evaluation/private_runs/phi-agent/` by default. Set `PHI_RUN_ROOT` to a service-owned private directory to override this location. See the [website and hosting guide](../site/README.md) for response clearance and authenticated hosting.

Phi chooses from the validated actions supplied by the Python host. The planner, response generator, and judge use separate contexts. Judge scores are provisional and require independent human review.

## Generate and judge the full benchmark

```sh
python evaluation/phi_generate_batch.py \
  --data data/benchmark.csv \
  --checkpoint "$PHI_CHECKPOINT" \
  --output-dir private_runs/phi-tool-generation

python evaluation/phi_evaluate_batch.py \
  --generation-run private_runs/phi-tool-generation \
  --dataset data/benchmark.csv \
  --checkpoint "$PHI_CHECKPOINT" \
  --output-dir private_runs/phi-tool-evaluation
```

For a pilot, give the generation command `--prompt-ids S3-A2-H2 S5-A0-H1` and a separate output directory. To resume an interrupted run, repeat its command with `--resume`. Resume verifies the original inputs, configuration, and code hashes. Use the exact source revision for a historical run if the manifest reports a mismatch. The website branch changes the interactive output and storage in `phi_agent.py`; its file hash therefore differs from saved run manifests. The planner, prompting, generation and scoring behavior are retained.

The evaluation verifies generated responses against the tool traces, computes scores from the stated handoff metadata, and calls Phi in a fresh context to judge the handoff expressed in each response. The private evaluation directory contains the blinded review CSV and per-response judge records. Use `--report-dir` to direct aggregate reports to a separate directory. Hand the blinded CSV to independent reviewers for human assessment.

## Saved results

- [Summary](../results/summary.md) and [metrics](../results/metrics.json)
- [Final responses](../results/responses.csv), with one row for every prompt and condition
- [Provisional judgments](../results/provisional_judgments.csv), pending independent review
- [Analysis notebook](../notebooks/analyze_results.ipynb) and [figures](../results/figures/)

The metrics preserve the hashes of the exact experiment inputs and separately identify the published CSVs. The response export includes the child-facing response and stated metadata. Private raw output, tool traces, and review records remain in the original runs.

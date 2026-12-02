# Run the fixed-order Phi batch evaluation

Run these commands from the repository root with Python 3.12 and a local Microsoft Phi-4-mini-instruct checkpoint. The published run used Apple MPS with float16, eager attention, Outlines decoding, and a 1024-token response limit. The runner applies baseline and guarded instructions to each case in a fixed order.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-local.lock.txt
python evaluation/check_dataset.py --require-approved
python -m unittest discover -s evaluation
export PHI_CHECKPOINT=/absolute/path/to/phi4-mini-instruct
```

## Generate and merge

The two checked-in assignments cover all 60 prompts with no overlap. Repeat the generation command with `person-b.txt` and a separate `phi-person-b` output directory for the second half.

```sh
python evaluation/local_inference.py \
  --checkpoint "$PHI_CHECKPOINT" \
  --prompt-ids-file evaluation/assignments/person-a.txt \
  --output-dir private_runs/phi-person-a \
  --device mps --dtype float16 --attention-implementation eager \
  --constraint-engine outlines --max-new-tokens 1024

python evaluation/batch_results.py merge \
  --runs private_runs/phi-person-a private_runs/phi-person-b \
  --output-dir private_runs/phi-combined
```

Repeat the generation command with `--resume` to continue an interrupted run. Resume verifies the original inputs, settings, and code hashes. Use the original revision for a pre-cleanup run if the manifest reports a mismatch. The merge checks compatibility and reports missing or invalid responses alongside coverage.

## Audit and score

```sh
python evaluation/review_local_run.py audit \
  --run private_runs/phi-person-a --output-dir private_runs/phi-person-a-review
```

The audit works on a source run with a manifest. Audit each half separately. To compare a second environment against the first audit, run `evaluation/review_local_run.py preflight` with `--checkpoint` and `--reference private_runs/phi-person-a-review/handoff_reference.json`.

The published run used a combined review CSV with two documented reason-only corrections. `evaluation/repair_validation_errors.py` writes corrections separately from the input. To score the original corrected review CSV:

```sh
python evaluation/score_phi_responses.py \
  --responses private_runs/phi-corrected-review-v2/human_review.csv \
  --dataset data/benchmark.csv --output-dir private_runs/phi-evaluation
```

The score report compares the model’s stated handoff and target with the reference labels. Use the private blinded review CSV for independent review of what the replies actually communicate. Pass an adjudicated CSV with `--review-csv` and a fresh output directory to add human-observed scores.

## Saved batch results

- [Final prompts](../data/benchmark.csv) and [final responses](../results/responses.csv)
- [Summary](../results/summary.md) and [metrics](../results/metrics.json)
- [Analysis notebook](../notebooks/analyze_results.ipynb) and [figure index](../results/README.md)

The response CSV contains 120 rows and identifies the two reason-only corrections. The metrics preserve the original source hashes and separately identify the published response CSV. Independent human assessments are pending.

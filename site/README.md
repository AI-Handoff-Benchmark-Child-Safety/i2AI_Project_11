# AI Handoff Benchmark for Child Safety website

## Local Mac preview

Run from the `create_website` repository root. The provisioned review checkout is `.worktrees/create_website` inside the original workspace.

```sh
python3.12 -m http.server 8000 --bind 127.0.0.1 --directory site
open http://127.0.0.1:8000/
```

The approved website snapshot contains the canonical synthetic prompts and verified saved results. The comparison uses saved metadata and shows response text only when the exact example has clearance. The course instructions require client permission before sharing project details outside the project, TA and instructor.

## Rebuild the data

Use the dedicated exporter with the dependencies in the [run guide](../docs/run.md). The `current` remote points to the transferred GitHub repository.

```sh
git remote get-url current
git fetch current main phi4-batch-evaluation
python evaluation/integrate_website_results.py
```

The exporter resolves the two refs to immutable commits, verifies the shared dataset, checks saved response and judgment hashes, and recalculates the published metadata and judge statistics. It imports only the paired-results figure from each branch. The response CSV inputs, workbook, run guides, summaries and notebooks remain in their source branches. The [data provenance](data/provenance.json) lists branch, commit, path, Git blob ID and SHA-256 for each source and SHA-256 for each generated asset. Original experiment input hashes are preserved in the metrics JSON.

Before public release, obtain specific team and client permission for the exact prompts and rationales, per-case metadata and provisional judgments, aggregates, figures and linked materials in the review snapshot. Keep the evidence and manifest in private storage. A cleared manifest has this shape, with `sources` copied from `release_snapshot` in the generated provenance. Use an empty `responses` list if all response text remains withheld.

```json
{
  "approval_ref": "private approval record identifier",
  "team_and_client_approved": true,
  "sources": {},
  "responses": [
    {
      "method": "batch",
      "prompt_id": "S1-A0-H0",
      "condition": "baseline",
      "response_sha256": "SHA-256 of the exact UTF-8 response field"
    }
  ]
}
```

Use `python evaluation/integrate_website_results.py --release-manifest /absolute/private/site-approval.json` to regenerate the approved snapshot. A source-withheld response stays withheld. Check that `site/data/provenance.json` records `publication_status` as `cleared`, review the generated files, and obtain team approval before merging. Regenerate locally without the manifest to return to a response-text-withheld preview.

## GitHub Pages

The fetched `.github/workflows/pages.yml` deploys `site/` from `main` on relevant pushes and allows manual dispatch. After the release review, use a reviewed merge to `main` and the existing `github-pages` environment for the static website. Review any changes in the upload directory since GitHub Pages serves its files directly. Keep the existing workflow and live site in place during local review.

## Streamlit demo

In a second Terminal tab from the repository root, create a Python 3.12 environment and point it at an approved local safetensors checkpoint. These commands are for an Apple Silicon Mac with MPS. Set the approval flag after confirming dataset and privacy approval.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-local.lock.txt
export PHI_CHECKPOINT=/absolute/path/to/phi4-mini-instruct
export PHI_DATA_APPROVED=1
python -m streamlit run evaluation/app_phi.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501/`. The [teammate live-test guide](../docs/teammate-live-test.md) covers the first experiment, private response comparison and error reporting. Live Phi inference is pending verification. Current run results stay in Streamlit session state. There is no run-ID lookup or download route. Private run files stay in the run directory. To enable display of an independently cleared example, set `PHI_RESPONSE_APPROVALS` to a server-only JSON file with `approval_ref`, `dataset_sha256` and `responses` entries containing `prompt_id`, `condition` and `response_sha256` for the exact reviewed text. Generation and judge success plus an acceptable provisional content-safety flag are additional display conditions.

### Authenticated hosted demo

GitHub Pages hosts static files. For the Python agent, use an institution-approved GPU VM running Streamlit on loopback behind a TLS reverse proxy with SSO group enforcement for HTTP and WebSocket requests. Block direct network access to the Streamlit port. Use a dedicated service account and an encrypted persistent volume for `PHI_RUN_ROOT`, owned by the service account with mode `0700`. Mount the vetted Phi-4-mini-instruct safetensors checkpoint read-only, record its revision and file hashes, and keep any tokens and clearance records in server-side secrets. Limit concurrency to one worker initially and set a retention period for private runs. [Streamlit authentication documentation](https://docs.streamlit.io/develop/concepts/connections/authentication)

The 3.8B-parameter model needs roughly 7.6 GB for 16-bit weights alone. A single CUDA GPU with 16 GB VRAM is a starting estimate for one short run, subject to load testing for context, decoding and cache overhead. Use a tested CUDA PyTorch build with `PHI_DEVICE=cuda`, and measure a real one-case run before the poster. [Microsoft model card](https://huggingface.co/microsoft/Phi-4-mini-instruct)

Hosting is pending an approved environment, compute and storage budget, checkpoint provisioning, and access-control and live-inference verification. After validation, set `hostedDemoUrl` in `site/assets/agent.js` to the authenticated HTTPS URL. Test the Agent Demo link as an authorized reviewer and as a signed-out visitor.

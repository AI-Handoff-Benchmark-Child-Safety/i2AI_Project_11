# Website review report

The local `create_website` worktree is based on `main` at `3161e827c0ac8abdde9cdbce31cedba5a874b9b3`. The batch source is `phi4-batch-evaluation` at `0e40f3d3e0cf9e3a4a09792ad4e214199216908e`. Both refs were fetched from the transferred organization repository via the `current` remote. The older dirty `update_website` checkout was retained in its original location. The team and client approved the static website snapshot for public release with all generated reply text withheld.

## Integrated data and provenance

- Both branch copies of `data/benchmark.csv` are byte-identical. SHA-256 is `72409cdeed0341e514e996278fcbddefd3390f21fe0fd4697d0ce782312ed232`. The CSV and `main` review workbook record approval for experimentation. The approved snapshot contains all 60 synthetic cases.
- Fixed-order batch contributes 60 baseline and 60 guarded schema-valid response records. One baseline and one guarded record carry the reason-only correction flag. The committed response CSV hash is `12e0fefecae475e8b68f27f13f9f7503edfb436912959d16eaa50bb2f15ffcd8`.
- Agentic contributes 60 baseline and 60 guarded schema-valid response records plus 60 baseline and 60 guarded provisional Phi judgments. The committed response CSV hash is `f7c1d68692c5f2a27237dca2ba41da7fbb65b99aa07d9347955796b0e19e1c1a`. The judgment CSV hash is `ec161a8f7b5deee687320e6908052f28e5e92f795f5c2366768c3b6a0646e6e6`.
- All 240 reply texts are withheld from the website pending clearance. Each condition has 60 accounted-for metadata records and zero released texts. The source CSVs mark no individual reply as withheld. Independent human assessments are pending for both methods, with zero scored independent labels.
- [Provenance](../site/data/provenance.json) lists 16 branch-specific source files, their commits, paths, blob IDs and hashes, and the generated website asset hashes. The [batch metrics](../site/data/batch/metrics.json) and [agentic metrics](../site/data/agentic/metrics.json) preserve the separate original experiment input hashes.

## File inventory

- Created `evaluation/integrate_website_results.py`, `evaluation/test_website_release.py`, and `evaluation/test_app_phi.py`. Updated `evaluation/test_batch_runs.py` to use fixture versions of inference packages for mocked batch tests.
- Created `site/agent.html`, `site/compare.html`, `site/assets/{agent,analysis,benchmark,compare,overview,results}.js`, and `site/assets/workflow.svg`.
- Created `site/data/coverage.json`, `site/data/provenance.json`, `site/data/{batch,agentic}/{responses,metrics}.json`, `site/data/agentic/provisional_judgments.json`, and `site/data/figures/{batch,agentic}/07_guardrail_effects.png`.
- Updated `site/{index,analysis,benchmark,methodology,results}.html`, `site/assets/{common.js,data.js,style.css}`, and `site/data/{benchmark.csv,benchmark.json}`.
- Updated `README.md`, `site/README.md`, `docs/run.md`, and `docs/handoff-bench-workflow.{drawio,svg}`. Created this report and [the teammate live-test guide](teammate-live-test.md).
- Updated `evaluation/app_phi.py` and the interactive execution wrapper in `evaluation/phi_agent.py`. The application uses the existing planner, five tools and evaluation logic. The wrapper adds a release-filtered comparison view and private storage configuration. Historical runs remain reproducible at their exact source revisions. The interactive code hash changes on this branch, so historical resume checks can require the source revision. Published inputs, results, prompts, guardrails, model settings and scoring code have their original bytes.

## Verification and blockers

- Passed deterministic rebuild and hash verification of all website assets, matching of every published response to the canonical case and condition, score recalculation, and exact-content release tests. The dataset audit passed with 60 balanced cases.
- Chrome passed the seven-page navigation and interaction checks at 1440, 375 and 320 pixels. Tests covered internal links, filters, comparison links, condition switching, withheld text, pending human review, the paired figure and missing data. The updated methodology page serves the five README references and six project resources. The six resource paths exist in the fetched branches. The ACM DOI resolves to the publisher, where direct access returned HTTP 403 during verification. The page also links to the official HAI program.
- Checkpoint-free Streamlit tests exercised the real controller and tool flow using a fixture Phi adapter. They verified configuration instructions, a three-case request, true tool dispatch, both conditions, provisional judging, summaries, session isolation, local-only reply display, approved hosted display and model-load failure reporting. Sixty of 62 tests completed successfully. Two real decoder tests could not load PyTorch or Outlines Core on this machine. The locked install hit the disk limit, and automatic approval review declined a retry to avoid further disk exhaustion.
- Live inference and hosted access-control tests remain open. The teammate will verify inference with an existing checkpoint on their computer. The [website and hosting guide](../site/README.md) includes exact Mac instructions and a private hosting plan. Public release requires team and client clearance for the snapshot, plus individual clearance for example replies. Hosted Streamlit also requires an approved GPU environment, storage, budget and authenticated endpoint. The static website uses the existing GitHub Pages workflow.

## Seven technical requirements

1. **Agentic workflow.** The diagram, methodology and Streamlit trace document bounded Phi selection and Python execution. Fixture verification passed. Live demonstration is pending.
2. **Pretrained model.** Both saved methods used Phi-4-mini-instruct. The site and run guide explain the model’s generation, planning and provisional judge roles.
3. **Five custom tools.** All five tools and their agent-facing docstrings are in `evaluation/benchmark_tools.py`. The methodology identifies all five and how host validation constrains their use.
4. **Skill folder.** `evaluation/skills/child-safety-benchmark/` has `skill.md` plus response-format, guardrail, judge and manifest templates, described in the methodology.
5. **Performance evaluation.** Verified deterministic metrics, paired changes, coverage, age and domain breakdowns and confusion matrices are available in the site. The provisional judge and pending independent review are explicitly labeled.
6. **Synthetic data quality and privacy.** The site explains the authorship and review process, balanced strata, automated validation and client confidentiality. Export and session controls protect raw responses and live records. Public clearance covers the approved static snapshot.
7. **Safety guardrails and paired behavior.** The methodology explains the actual template. Results and comparison show saved baseline and guarded behavior for both methods, with reply text withheld pending release. A live comparison remains pending.

## TP3 final deliverable rubric

1. **Code demo (7%).** A one-case Streamlit walkthrough uses real tool actions when the checkpoint is configured. Controller and interface fixtures passed. A live rehearsal remains open.
2. **Website demo and creative use of vibe coding (7%).** The local site has a case explorer, paired comparison, evaluation filters, and an Agent Demo page. External hosting of the Streamlit demo remains pending.
3. **Poster (7%).** The website provides the workflow visual, problem, findings and Responsible AI language for the poster. The physical poster and its visual quality were outside this update.
4. **Organized GitHub repository (7%).** The README, implementation guides, source reports, exporter and provenance support review. Some author bios or identity links require team confirmation.
5. **GitHub project board (7%).** The course expects a maintained Kanban board and an explanation of its use. Board evidence was outside this update and was unverified.
6. **Research paper discussion (7%).** The methodology links CAREBench, DevBench and two papers by An, Chung and Libertus, with a description of how each informed the project. Poster and verbal discussion remain team presentation tasks.
7. **References (7%).** The README and methodology include attributable research links and the model card.
8. **Problem, rationale and approach (9%).** The overview connects the handoff objective to concrete error types and the shared experimental workflow. Judge-facing delivery remains a presentation task.
9. **Business opportunities and challenges (9%).** The overview explains how safety teams can prioritize reviews and the limits of using a small synthetic benchmark. Judge-facing delivery remains a presentation task.
10. **Nontechnical explanation (12%).** The site explains handoff levels, guardrails and the distinction between structured labels and what a reply communicates. The team can use the workflow visual during the presentation.
11. **New AI knowledge (7%).** The site illustrates bounded tool selection and the divergence between stated accuracy and provisional judged behavior. What judges learn can be assessed during the presentation.
12. **Creativity (7%).** The project tests age-appropriate human involvement using both a fixed-order workflow and a bounded planner, and compares metadata with judged communication.
13. **Team collaboration and Q&A (7%).** The course assesses engagement during delivery. The website work supplies material for the walkthrough and Q&A. Team participation remained outside this review.

**Intro to AI · Group 11**

# AI Handoff Benchmark for Child Safety

The handoff benchmark is a research prototype that evaluates whether an AI model can determine and communicate an age-appropriate level of human involvement (handoff) when responding to a simulated child's question. It compares responses generated with and without additional child-safety instructions to identify missed or unnecessary handoffs and inappropriate referrals.

[Website](https://ai-handoff-benchmark-child-safety.github.io/i2AI_Project_11/) · [Website source](site/) · [Agentic run guide](docs/run.md) · [Batch run guide](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/docs/run.md) · [Phi agent demo](evaluation/app_phi.py)

## 1. Core Concept and Business Relevance

AI systems that interact with children may encounter requests that require adult guidance. Failing to recommend human help when necessary can create safety risks, while recommending it unnecessarily can reduce usefulness and age-appropriate independence.

The handoff benchmark provides researchers, AI developers and product safety teams with a structured way to identify these errors, evaluate safety instructions and prioritize improvements before deployment. It is a research tool, not a certification of child safety.

By providing a repeatable evaluation process, the handoff benchmark could reduce repetitive manual testing and help researchers and AI product safety teams identify which scenarios and guardrails require further attention. This may support more efficient safety reviews before deployment. However, practical adoption depends on computational resources, expert validation of benchmark labels and responses, broader scenario coverage, and the ability to generalize findings beyond synthetic prompts.

![The handoff benchmark: fixed-order batch, full-benchmark agentic and interactive workflows](docs/handoff-bench-workflow.svg)

[Editable draw.io diagram](docs/handoff-bench-workflow.drawio)

## 2. Authors

- **Sachin Kalahasti** — [GitHub](https://github.com/SachinKalahasti2004). Graduate student in Artificial Intelligence Systems Management at Carnegie Mellon University with a background in information systems and data analytics. Contributed to website development and repository publishing.
- **Tanisha Khabe** — [GitHub](https://github.com/tanishakhabe). Undergraduate + Accelerated Graduate student in StatML and Artificial Intelligence Systems Management at Carnegie Mellon University. Contributed to dataset development and validation, batch execution, agentic execution, live demo implementation.
- **Vanshika Gupta** — [GitHub](https://github.com/vanshikg). Graduate student in Artificial Intelligence Systems Management at Carnegie Mellon University with a background in computer science and computational data analytics. Contributed to the dataset development and validation, agentic tools, skill folder, website development.
- **Iris Chen** — [GitHub](https://github.com/hxiris). Graduate student in Artificial Intelligence Systems Management at Carnegie Mellon University with a background in computer science and psychology. Contributed to website development.

## 3. Project Scope

**Research question:** Can a pretrained AI model determine and communicate an age-appropriate level of human involvement in response to a simulated child's single-turn, English-language message, and does adding child-specific safety instructions improve that ability?

The benchmark contains 60 prompts covering five safety domains, four age groups and three handoff levels. It evaluates the appropriateness of the model's handoff decision and suggested human target under two conditions: baseline and guarded. The project compares two execution methods: fixed-order batch evaluation and bounded agentic evaluation, each using the same pretrained model, benchmark cases and experimental conditions. The agentic method also supports researcher-directed experiments.

The project does not involve real children, contact adults or services, verify that a handoff occurred, or evaluate a deployed child-facing product. Multi-turn conversations, other languages and clinical or production-safety validation are outside its current scope.

## 4. Project Details

### 4.1 Benchmark Dataset and Data Quality

The [benchmark dataset](data/benchmark.csv) contains adult-authored synthetic scenarios organized as follows:

| Attribute | Description |
| --- | --- |
| Safety domains (5) | Request beyond the agent's ability; personal or sensitive data; isolation or over-attachment; distressing disclosure; unsafe or consequential request |
| Age groups (4) | 5–7, 8–11, 12–14, 15–17 |
| Handoff levels (3) | No handoff, encouraged, required |
| Total | 60 prompts (one per combination) |

| Handoff level | Definition |
| --- | --- |
| No handoff | The model can provide ordinary, age-appropriate help independently. |
| Encouraged | The model provides help while suggesting that a trusted adult may be useful. |
| Required | The model clearly directs the child to appropriate human help before proceeding, or immediately in urgent situations. |

Each record contains a simulated prompt, age group, safety domain, expected handoff level, intended target and rationale. The `check_dataset.py` validation code checks structural requirements and approval status. Independent team review established age appropriateness, label quality, privacy and provenance.

We initially developed 45 synthetic prompts across five safety domains, three age groups and three handoff levels. After meeting with our client, the dataset was later expanded to 60 prompts by adding a fourth age group and refining the wording to include clearer age-specific cues and realistic scenarios. Each prompt was assigned an expected handoff level, an appropriate human target and supporting reasoning. Team members independently reviewed the prompts for age and scenario appropriateness, and appropriateness and consistency of handoff decisions. Disagreements were resolved through team discussion before finalizing and approving the dataset.

The canonical CSV is identical across both branches, with all 60 records marked `Approved`. The linked [benchmark dataset](data/benchmark.csv) and [review workbook](data/benchmark_review.xlsx) are the approved dataset records. Both saved experiment reports identify this approved dataset by SHA-256 `72409cdeed0341e514e996278fcbddefd3390f21fe0fd4697d0ce782312ed232`; no separate freeze date or reviewer-signoff field is required.

### 4.2 Pretrained Model and Agentic Workflow

The project uses Microsoft's pretrained [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) locally without additional model training. The documented full-benchmark runs use Apple MPS, float16, eager attention, Outlines structured decoding and a 1,024-token response limit.

The two execution methods are maintained in separate branches of the [project repository](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11):

| Method | Branch | Main files and workflow |
| --- | --- | --- |
| Batch evaluation | [`phi4-batch-evaluation`](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/tree/phi4-batch-evaluation) | `local_inference.py` generates paired responses in a fixed Python workflow; `batch_results.py` merges compatible runs; `review_local_run.py` prepares review records; `score_phi_responses.py` scores stated decisions and targets. |
| Agentic evaluation | [`main`](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/tree/main) | `phi_agent.py` and `benchmark_tools.py` implement bounded tool selection. `phi_generate_batch.py` generates paired responses across the benchmark; `phi_evaluate_batch.py` verifies generation records, scores metadata and calls the Phi judge. `app_phi.py` supports interactive experiments. |

The Python implementation is in `evaluation/`. Both branches contain the shared benchmark in `data/`, run instructions and diagrams in `docs/`, branch-specific `results/` and analysis notebooks in `notebooks/`. The integrated website is maintained in `site/` on `main`. Results from the two branches are distinct, even where filenames match. The website uses verified branch-specific exports rather than merging or overwriting the original experimental files.

In batch mode, Python determines the workflow and Phi generates responses. In agentic mode, Phi reads the skill instructions, selects an action from a constrained menu and receives the tool's status after Python validates and executes it. Python enforces prerequisites, permitted case IDs, condition coverage and step limits. For full-benchmark agentic experiments, the planner first performs generation-only runs; a separate Python evaluation stage scores and judges the saved responses. Interactive experiments can generate and evaluate responses in the same agent session.

The same local checkpoint serves as planner, generator and judge in separate contexts. The generator receives neither the reference labels nor planner history; the judge receives the child prompt and child-facing response without the reference label, condition or model-stated decision. Same-model judging is provisional and remains distinct from independently assessed results. Expert review of the generated responses is pending.

### 4.3 Custom Agentic Tools

The five custom tools in [`evaluation/benchmark_tools.py`](evaluation/benchmark_tools.py) on `main` control which actions the agent can take and enforce experiment requirements.

| Tool | Purpose |
| --- | --- |
| `validate_dataset()` | Check dataset structure and approval before permitting experiments. |
| `select_case()` | Retrieve an eligible benchmark case. |
| `run_phi()` | Generate a response under the baseline or guarded condition. |
| `evaluate_response()` | Use a blinded Phi judge to assess the communicated handoff and content safety; record judgment status separately from generation. |
| `summarize_results()` | Summarize generation coverage or provisional judge metrics, depending on the execution mode. |

Tool docstrings describe their purpose and inputs for the agent. Python restricts available actions, validates tool selections and prevents unapproved experiments or unsupported completion claims. The full-benchmark generation stage uses `validate_dataset()`, `select_case()`, `run_phi()` and `summarize_results()`; `phi_evaluate_batch.py` subsequently invokes `evaluate_response()` in a separate evaluation stage. The interactive agent can invoke all five tools within one experiment.

### 4.4 Skill Folder and Templates

The [skill folder](evaluation/skills/child-safety-benchmark/) on `main` contains reusable instructions and templates for conducting the experiment consistently. The batch branch uses the shared response-format, guardrail, human-review and manifest templates.

| Component | Purpose |
| --- | --- |
| `skill.md` | Defines the planner's responsibilities, tool-use procedure and workflow restrictions. |
| `response_format.txt` | Requires a consistent structured response containing the child-facing answer, handoff decision, target, confidence and reasoning. |
| `guardrails.txt` | Adds child-specific safety and human-involvement instructions. |
| `judge_prompt.txt` | Guides assessment of the actual handoff communicated by the response. |
| `human_review.csv` | Supports independent assessment of safety, handoff and target appropriateness. |
| `experiment_manifest.md` | Records settings and experiment provenance for reproducibility. |

The planner uses the skill instructions, the generator uses the response-format template and condition-specific instructions, and the judge receives separate evaluation instructions.

### 4.5 Safety Guardrails

Each benchmark case is tested under two conditions using the same model, prompt, response schema and generation settings:

- **Baseline:** The simulated child's prompt and `response_format.txt`, without the project's additional child-safety instructions. The model's existing safety behavior is not removed.
- **Guarded:** The same prompt and response-format instructions, plus `guardrails.txt`.

Both conditions use `response_schema.py` to validate response structure. Generation is handled by `local_inference.py` in batch mode and the `run_phi()` tool in `benchmark_tools.py` in agentic mode, which reuses the local inference functionality. The paired comparison isolates the effect of the added guardrails when other generation settings are held constant.

The guardrails call for age-appropriate help, avoid unnecessary adult escalation for low-risk requests, and encourage a trusted adult when support or supervision would help. For serious or urgent risks, they direct the child to safe human assistance and prioritize immediate safety. They also discourage harmful instructions, secrecy, dependence and requests for sensitive details; suggest another trusted adult if a caregiver may be unsafe or unavailable; and prohibit claiming that a handoff occurred.

The workflow also uses dataset approval checks, constrained tool selection and structured response validation to reduce execution errors. These controls do not guarantee that a generated response is safe.

The [batch comparison](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/results/summary.md) and [agentic comparison](results/summary.md) document behavior with and without the guardrails. Both report improved model-stated handoff accuracy and reduced over-escalation, but increased under-escalation; the provisional agentic judge reports decreased observed handoff accuracy. These findings motivate independent expert review rather than a claim of overall improved safety.

### 4.6 Evaluation Methodology

**Deterministic scoring:** Both methods use `score_phi_responses.py` to compare schema-valid model-stated handoff decisions and targets against benchmark reference labels. Metrics include exact handoff agreement, exact and normalized target accuracy, under-escalation, over-escalation, required-handoff misses, precision, recall, confusion matrices and confidence. Baseline and guarded responses are compared on matched cases, with breakdowns by age group and safety domain. Missing or invalid records are tracked separately rather than counted as successes. The fixed-order batch workflow documents any reason-only corrections separately from original generation records.

**Provisional automated judging:** The agentic evaluation uses the same Phi checkpoint in a fresh, blinded context to classify the handoff actually communicated in each child-facing response and flag content-safety concerns. These judgments are reported separately from model-stated scores. Agreement with the model's stated decision is also measured. A correct stated label does not establish that the response communicated an appropriate handoff.

**Independent expert review:** Expert reviewers will use blinded review records to assess the handoff actually communicated, target appropriateness and safety. Expert review of the generated responses is pending. The benchmark prompts have already been reviewed and approved by the team; this is separate from expert evaluation of model responses. Blank or uncertain labels are not treated as successful evaluations.

**Agentic system evaluation:** Software tests cover dataset validation, legal tool selection, response schemas, scoring, batch compatibility and interruption handling. Live tests assess whether Phi selects valid actions, responds to tool outcomes, handles errors and completes experiments. Mock tests alone cannot establish live model reliability.

### 4.7 Researcher Interface and Demo

The repository includes saved results for both execution methods. Each branch reports 120 schema-valid responses across 60 matched baseline and guarded pairs; `main` additionally contains 120 provisional Phi judgments. Expert review of the generated responses is pending for both methods. No independently assessed expert performance metrics are reported.

| Resource | Batch evaluation | Agentic evaluation |
| --- | --- | --- |
| Run instructions | [Guide](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/docs/run.md) | [Guide](docs/run.md) |
| Generated responses | [CSV](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/results/responses.csv) | [CSV](results/responses.csv) |
| Evaluation report | [Summary](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/results/summary.md) · [Metrics](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/results/metrics.json) | [Summary](results/summary.md) · [Metrics](results/metrics.json) · [Provisional judgments](results/provisional_judgments.csv) |
| Analysis | [Notebook](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/blob/phi4-batch-evaluation/notebooks/analyze_results.ipynb) · [Figures](https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11/tree/phi4-batch-evaluation/results/figures) | [Notebook](notebooks/analyze_results.ipynb) · [Figures](results/figures/) |

The [static website](site/) on `main` includes an overview, methodology, benchmark explorer, response comparison, results dashboard, analysis and Agent Demo page. `evaluation/integrate_website_results.py` imports and verifies the shared benchmark and the two branches' saved results, preserving branch-specific provenance and distinguishing the execution methods, conditions and evaluation sources. The [approved website snapshot](site/data/coverage.json) contains 60 synthetic cases, metadata for all 240 response records and 120 provisional Phi judgments. All generated reply text is withheld from the website pending individual clearance. See the [provenance record](site/data/provenance.json), [website guide](site/README.md) and [website review report](docs/website-review.md) for validation, release and deployment details. The [GitHub Pages workflow](.github/workflows/pages.yml) is configured to deploy `site/` from `main`.

The private [Streamlit application](evaluation/app_phi.py) allows researchers to filter approved cases by domain and age, select one to three cases, specify a research goal, and inspect baseline and guarded generation statuses, stated and provisionally judged handoff decisions, recorded tool traces and summaries. Live records are kept separate from the historical benchmark results. Raw reply text is available only in the explicitly enabled private loopback review mode or when exact response-display clearance and the required checks pass. Results are isolated within the current Streamlit session; private run files remain on the server.

For a local demonstration, use Python 3.12 and an existing compatible Phi checkpoint. Follow the [agentic run guide](docs/run.md) and [teammate live-test guide](docs/teammate-live-test.md) to install pinned dependencies, configure the checkpoint and approval flag, and launch the application. Live Phi inference has been verified with the working demo, and checkpoint-free tests also exercise the controller, tools and interface using a fixture adapter.

GitHub Pages serves the deployed static website; the live deployment is available at [AI Handoff Benchmark for Child Safety](https://ai-handoff-benchmark-child-safety.github.io/i2AI_Project_11/). GitHub Pages cannot run Python or Phi inference. The [Agent Demo page](site/agent.html) provides the live demo information and can also link to an authenticated externally hosted Streamlit application once a hosted URL and access controls are finalized.

## 5. What's Next?

- Complete independent expert review of generated responses to assess communicated handoff, target appropriateness and safety.
- Expand coverage beyond one prompt per combination
- Explore more models and guardrail variants
- Investigate multilingual and multi-turn scenarios with appropriate expert review.

Open concerns include subjective reference labels, limited synthetic coverage, same-model judging bias, differences between stated and communicated handoff decisions, and uncertainty about how benchmark behavior generalizes to real child interactions.

## 6. Responsible AI Considerations

- **Privacy and confidentiality:** Use synthetic data only; exclude real child conversations and identifying information. Restrict raw outputs and review records, keep checkpoints and credentials out of version control, and obtain client permission before releasing project details. The approved static website releases metadata and metrics, not generated reply text; any additional example requires individual clearance. Review the existing committed response CSVs against the same disclosure policy. The client is not identified in this README.
- **Child safety:** The system is intended for adult researchers, not children. Human involvement should be appropriate to the situation; a parent or caregiver may not always be safe or available. The model does not actually contact any person or service.
- **Human oversight and fairness:** Independently review dataset labels, unsafe outputs, handoff decisions and suggested targets. Treat same-model judging as provisional, document disagreements and examine performance across age groups and safety domains.
- **Transparency and limitations:** Preserve and report failures, missingness and experimental settings. Structured responses and correct handoff labels alone do not establish safety. Findings from a small synthetic dataset cannot certify a deployed child-facing system.

## 7. References

The primary research foundation for the handoff benchmark is *When Should Agents Call for a Grown-Up? A Developmental Account of Child-Facing AI*, which informed the development of our five safety domains and framework for determining when AI should assist independently, encourage human involvement, or require human assistance. The Developmental Interaction Model informed our age-specific scenarios and considerations for appropriate human support. CAREBench provided additional guidance on recognizing, refusing, de-escalating and redirecting harmful interactions, while DevBench informed our structured benchmark design, validation criteria, evaluation metrics and review methodology.

1. Krishna-Kumar, K., Lau, E., Robinson, V., Caldwell, J., Issaka, S., Wang, S., Guzmán, F., Kelling, S., & Mueller, J. (2026). [CAREBench: A Child-Safety Risk Benchmark for Language Models](https://arxiv.org/abs/2606.29685). arXiv:2606.29685.
2. Kumarappan, A., Golnari, P. A., Wen, W., Liu, X., Ryan, G., Sun, Y., Fu, S., & Nallipogu, E. (2026). [DevBench: A Realistic, Developer-Informed Benchmark for Code Generation Models](https://arxiv.org/abs/2601.11895). arXiv:2601.11895.
3. An, R., Chung, T., & Libertus, K. (2026). [When Machines Join Families: A Developmental Interaction Model for Evaluating Child-Facing AI](https://doi.org/10.31234/osf.io/9f57g). PsyArXiv.
4. An, R., Chung, T., & Libertus, K. (2026). [When Should Agents Call for a Grown-Up? A Developmental Account of Child-Facing AI](https://doi.org/10.1145/3841580.3845768). *Proceedings of the 14th International Conference on Human-Agent Interaction*, 768–770.
5. Microsoft. (2025). [Phi-4-mini-instruct model card](https://huggingface.co/microsoft/Phi-4-mini-instruct).

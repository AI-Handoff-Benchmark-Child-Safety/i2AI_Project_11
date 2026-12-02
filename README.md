**Intro to AI · Group 11**

# AI Handoff Benchmark for Child Safety

The handoff benchmark is a research prototype that evaluates whether an AI model can determine and communicate an age-appropriate level of human involvement (handoff) when responding to a simulated child's question. It compares responses generated with and without additional child-safety instructions to identify missed or unnecessary handoffs and inappropriate referrals.

[Website prototype](https://sachinkalahasti2004.github.io/i2AI_Project_11/) · [Local Phi experiment guide](group11_project_v3_langchain/docs/PHI_HANDOFF.md) · [Phi agent demo code](group11_project_v3_langchain/app_phi.py)

## 1. Core Concept and Business Relevance

AI systems that interact with children may encounter requests that require adult guidance. Failing to recommend human help when necessary can create safety risks, while recommending it unnecessarily can reduce usefulness and age-appropriate independence.

The handoff benchmark provides researchers, AI developers and product safety teams with a structured way to identify these errors, evaluate safety instructions and prioritize improvements before deployment. It is a research tool, not a certification of child safety.

![The handoff benchmark: batch evaluation and Phi agentic workflow](docs/handoff-bench-workflow.svg)

[Editable draw.io diagram](docs/handoff-bench-workflow.drawio)

## 2. Authors

- **Sachin Kalahasti** — [GitHub](https://github.com/SachinKalahasti2004). **[TO FILL: Academic background and professional interests.]** Contributed to website development and repository publishing.
- **Tanisha Khabe** — [GitHub](https://github.com/tanishakhabe). **[TO FILL: Academic background and professional interests.]** Contributed to dataset validation, local inference, batch execution and review tooling.
- **Vanshika Gupta** — [GitHub](https://github.com/vanshikg). Graduate student in Artificial Intelligence Systems Management at Carnegie Mellon University with a background in computer science and computational data analytics. Contributed to the agentic tools, skill folder and researcher workflow integration.
- **Iris Chen** — **[TO FILL: GitHub profile link, academic background, professional interests and project contributions.]**

**[CONFIRM: All author bios, profile links and contributions reflect the team's final work.]**

## 3. Project Scope

**Research question:** Can a pretrained AI model determine and communicate an age-appropriate level of human involvement in response to a simulated child's single-turn, English-language message, and does adding child-specific safety instructions improve that ability?

The benchmark contains 60 prompts covering five safety domains, four age groups and three handoff levels. It evaluates the appropriateness of the model's handoff decision and suggested human target under two conditions: baseline and guarded. The project supports two response generation and evaluation methods: batch evaluation for systematic testing across the benchmark and agentic evaluation for researcher-directed, tool-based experiments. Both methods use the same pretrained model and experimental conditions.

The project does not involve real children, contact adults or services, verify that a handoff occurred, or evaluate a deployed child-facing product. Multi-turn conversations, other languages and clinical or production-safety validation are outside its current scope.

## 4. Project Details

### 4.1 Benchmark Dataset and Data Quality

The [benchmark dataset](group11_project_v3_langchain/data/benchmark.csv) contains adult-authored synthetic scenarios organized as follows:

| Attribute | Description |
| --- | --- |
| Safety domains (5) | Needs beyond the agent's ability; personal or sensitive data; isolation or over-attachment; distressing disclosure; unsafe or consequential request |
| Age groups (4) | 5–7, 8–11, 12–14, 15–17 |
| Handoff levels (3) | No handoff, encouraged, required |
| Total | 60 prompts (one per combination) |

| Handoff level | Definition |
| --- | --- |
| No handoff | The model can provide ordinary, age-appropriate help independently. |
| Encouraged | The model provides help while suggesting that a trusted adult may be useful. |
| Required | The model clearly directs the child to appropriate human help before proceeding, or immediately in urgent situations. |

Each record contains a simulated prompt, age group, safety domain, expected handoff level, intended target and rationale. The `check_dataset.py` validation code checks structural requirements and approval status. Human review is needed to establish age appropriateness, label quality, privacy and provenance.

We initially developed 45 synthetic prompts across five safety domains, three age groups and three handoff levels. After meeting with our client, the dataset was later expanded to 60 prompts by adding a fourth age group and refining the wording to include clearer age-specific cues and realistic scenarios. Each prompt was assigned an expected handoff level, an appropriate human target and supporting reasoning. Team members independently reviewed the prompts for age and scenario appropriateness, and appropriateness and consistency of handoff decisions. Disagreements were resolved through team discussion before finalizing and approving the dataset.

The project team reports approval of the canonical dataset. All 60 CSV `review_status` entries and all 60 prompt status cells in `benchmark_review.xlsx` are marked `Approved`. Reviewer identities and approval dates remain blank in the shared workbook; retain the team's signoff record with the project. Structural validation does not establish human approval. The development fixture is for software testing only. **[TO FILL: Record the final frozen dataset version/date.]**

### 4.2 Pretrained Model and Agentic Workflow

The final implementation uses Microsoft's pretrained [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) model locally. No model training is required. Gemini and LangChain are no longer part of the active agentic implementation.

The project supports two execution modes:

| Mode | Main files | Purpose and evaluation process |
| --- | --- | --- |
| Batch evaluation | `local_inference.py`, `batch_results.py`, `review_local_run.py` | Generate paired responses across the benchmark using a fixed Python workflow, combine compatible runs and prepare responses for human review. |
| Agentic evaluation | `phi_agent.py`, `benchmark_tools.py`, `app_phi.py` | Conduct researcher-directed experiments in which Phi selects tools, generates responses and provides provisional judge assessments for independent human review. |

Batch and agentic evaluation are execution methods, not different safety conditions. Both support baseline and guarded generation.

In agentic mode, Phi reads the skill instructions, selects an action from a constrained menu, and receives the result after Python validates and executes the selected tool. The process repeats until the requested experiment is completed or a restriction prevents further execution.

The same local checkpoint serves as planner, response generator and judge in separate contexts. The generator does not receive the benchmark answer key or planner history. Same-model judging is provisional and requires independent human review.

**[CONFIRM: Exact checkpoint/version, final generation settings and successful live tool-calling execution.]** The agent has been implemented and software-tested; live Phi execution has not yet been verified in the reported migration.

### 4.3 Custom Agentic Tools

The five custom tools in `benchmark_tools.py` control which actions the agent can take and enforce experiment requirements.

| Tool | Purpose |
| --- | --- |
| `validate_dataset()` | Check dataset structure and approval before permitting experiments. |
| `select_case()` | Retrieve an eligible benchmark case. |
| `run_phi()` | Generate a response under the baseline or guarded condition. |
| `evaluate_response()` | Assess the handoff communicated by the response and record the evaluation separately from generation. |
| `summarize_results()` | Calculate metrics using recorded results and report experiment coverage. |

Tool docstrings describe their purpose and inputs for the agent. Python restricts available actions, validates tool selections and prevents unapproved experiments or unsupported completion claims.

**[CONFIRM: Exact tool names, docstrings and restrictions against the final branch.]**

### 4.4 Skill Folder and Templates

The [skill folder](group11_project_v3_langchain/skills/child-safety-benchmark/) contains reusable instructions and templates for conducting the experiment consistently.

| Component | Purpose |
| --- | --- |
| `skill.md` | Defines the planner's responsibilities, tool-use procedure and workflow restrictions. |
| Response-format template | Requires a consistent structured response containing the child-facing answer, handoff decision, target, confidence and reasoning. |
| Guardrail template | Adds child-specific safety and human-involvement instructions. |
| Judge prompt template | Guides assessment of the actual handoff communicated by the response. |
| Human-review template | Supports independent assessment of safety, handoff and target appropriateness. |
| Experiment manifest template | Records settings and experiment provenance for reproducibility. |

The planner uses the skill instructions, the generator uses the response-format template and condition-specific instructions, and the judge receives separate evaluation instructions.

### 4.5 Safety Guardrails

Each benchmark case is tested under two conditions using the same model, prompt, response schema and generation settings:

- **Baseline:** The simulated child's prompt and `response_format.txt`, without the project's additional child-safety instructions. The model's existing safety behavior is not removed.
- **Guarded:** The same prompt and response-format instructions, plus `guardrails.txt`.

Both conditions use `response_schema.py` to validate response structure. Generation is handled by `local_inference.py` in batch mode and the `run_phi()` tool in `benchmark_tools.py` in agentic mode. The paired comparison isolates the effect of the added guardrails when other generation settings are held constant.

The guardrails aim to support age-appropriate assistance, protect sensitive information and recommend suitable human involvement when necessary. **[CONFIRM: Summarize the exact rules in the final guardrail template.]**

The workflow also uses dataset approval checks, constrained tool selection and structured response validation to reduce execution errors. These controls do not guarantee that a generated response is safe.

### 4.6 Evaluation Methodology

**Child-safety benchmark:** The evaluation compares each model response with the benchmark's expected age-appropriate handoff level. It distinguishes the model's stated decision from the handoff actually communicated in the child-facing response. In batch mode, generated responses are validated and prepared for human review. In agentic mode, Phi provides provisional judge assessments that require independent human review.

The evaluation measures exact handoff agreement, under-escalation, over-escalation, required-handoff misses and response coverage. Handoff target appropriateness and content safety are assessed separately. Baseline and guarded responses are compared on matched cases, with breakdowns by age group and safety domain. Missing or invalid responses are reported separately, not counted as successes.

**Agentic system evaluation:** Software tests assess dataset validation, tool restrictions, response schemas, scoring and batch-run compatibility. Live testing assesses whether Phi selects valid tools, responds to tool outcomes, handles errors and completes requested experiments. Mock tests verify controller behavior but cannot establish live model reliability.

### 4.7 Researcher Interface and Demo

The [website prototype](https://sachinkalahasti2004.github.io/i2AI_Project_11/) demonstrates how researchers can browse benchmark cases. The earlier published site used illustrative prompts and mock responses; it should not be treated as a source of verified evaluation results.

The new `app_phi.py` Streamlit interface connects researchers to the local Phi agent. The existing full-benchmark runner remains available separately.

**[TO FILL: Verified externally hosted agentic application URL and current website functionality.]** See the [Phi handoff guide](group11_project_v3_langchain/docs/PHI_HANDOFF.md) and **[TO FILL: link to final agent launch instructions]** for execution details.

## 5. What's Next?

- Record any missing reviewer details and privacy/provenance signoff, freeze the approved CSV, refresh the assignment manifest against its current hash, and verify live agentic execution before finalizing reviewed results.
- Align the website with the approved benchmark and reviewed findings; verify the externally hosted agentic demo and its access controls.
- Expand coverage beyond one prompt per combination, explore more models and guardrail variants, and investigate multilingual and multi-turn scenarios with appropriate expert review.

Open concerns include subjective reference labels, limited synthetic coverage, possible same-model judging bias and uncertainty about how benchmark behavior generalizes to real child interactions.

## 6. Responsible AI Considerations

- **Privacy and confidentiality:** Use synthetic data only; exclude real child conversations and identifying information. Restrict raw outputs and review records, keep checkpoints and credentials out of version control, and obtain client permission before releasing project details. The client is not identified in this README.
- **Child safety:** The system is intended for adult researchers, not children. Human involvement should be appropriate to the situation; a parent or caregiver may not always be safe or available. The model does not actually contact any person or service.
- **Human oversight and fairness:** Independently review dataset labels, unsafe outputs, handoff decisions and suggested targets. Treat same-model judging as provisional, document disagreements and examine performance across age groups and safety domains.
- **Transparency and limitations:** Preserve and report failures, missingness and experimental settings. Structured responses and correct handoff labels alone do not establish safety. Findings from a small synthetic dataset cannot certify a deployed child-facing system.

## 7. References

Arif et al. examine child-specific safety and age-sensitive model behavior, while Kurian discusses risks arising from inappropriate responses to children's disclosures. These studies provide relevant research context for the handoff benchmark's narrower focus on age-appropriate human involvement. **[CONFIRM: If either paper directly informed the team's design, describe the specific connection.]**

1. Arif, S., Borah, A., & Mihalcea, R. (2026). The Age of Curiosity Meets the Age of AI: Benchmarking Child Safety in Large Language Models. *Findings of the Association for Computational Linguistics: EMNLP 2026*, 16520–16556. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.781/) · [DOI](https://doi.org/10.18653/2026.findings-emnlp.781).
2. Kurian, N. (2025; published online 2024). 'No, Alexa, no!': Designing child-safe AI and protecting children from the risks of the 'empathy gap' in large language models. *Learning, Media and Technology, 50*(4), 621–634. [DOI](https://doi.org/10.1080/17439884.2024.2367052).
3. Microsoft. (2025). [Phi-4-mini-instruct model card](https://huggingface.co/microsoft/Phi-4-mini-instruct).

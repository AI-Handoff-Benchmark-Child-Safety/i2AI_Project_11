# Handoff Bench

**Group 11 · Introduction to Artificial Intelligence · Fall 2026** *(Confirm the official course title and term.)*

Handoff Bench is a research-facing benchmark for evaluating whether an AI response to a synthetic child prompt communicates an appropriate level of human involvement. It compares a baseline response with one that receives additional child-safety instructions.

> **Current status:** The canonical dataset has 60 prompts, all marked `Not Approved`. The website prototype uses a separate 45-prompt illustrative dataset and mock model outputs. No reviewed model results are included here; do not present the website’s mock values as findings.

## Core concept and business relevance

Children may ask AI assistants questions they can answer independently, questions where adult guidance would help, or questions that require human support. For teams developing or procuring child-facing AI, this benchmark could help identify escalation failures, compare safety instructions, and prioritize cases for review before deployment. It is a research aid, not a child-facing service or a system that contacts adults.

![Handoff Bench paired evaluation workflow](docs/handoff-bench-workflow.svg)

[Open the editable draw.io diagram](docs/handoff-bench-workflow.drawio)

## Authors

These short bios describe project roles. Confirm the complete roster, author order, public names, profile links, and preferred bios before submission.

- **Vanshika Gupta** — [GitHub profile: add confirmed URL]. Project bio supplied for this draft: graduate student in AI Systems Management at Carnegie Mellon University with an undergraduate background in computer science and computational data analytics. **Confirm details and project contribution.**
- **Sachin Kalahasti** — [GitHub](https://github.com/SachinKalahasti2004). Project bio: contributed to the website and repository publishing setup. **Add or confirm program/background bio.**
- **Tanisha Khabe** — [GitHub](https://github.com/tanishakhabe). Project bio: contributed benchmark validation, local inference, batch runs, and review tooling. **Confirm full/public name and add or confirm program/background bio.**
- **Iris [surname to confirm]** — [GitHub profile: add confirmed URL]. **Add a short bio and confirm project contribution.**

## Project scope

**Research question:** Does adding child-specific safety instructions change an LLM’s handoff decision compared with the same model using the shared response-format instructions alone?

The benchmark is limited to 60 synthetic, English-language, single-turn prompts for four age groups (5–7, 8–11, 12–14, and 15–17), five safety domains, and three expected handoff levels. Each prompt is run once in each condition: baseline and guarded. The benchmark tests what a response says; it does not evaluate real child interactions, long-term developmental outcomes, or whether a human is actually reached.

## Project details

### Dataset and approval

The canonical machine-readable dataset is [`group11_project_v3_langchain/data/benchmark.csv`](group11_project_v3_langchain/data/benchmark.csv); the human-review workbook is [`benchmark_review.xlsx`](group11_project_v3_langchain/data/benchmark_review.xlsx). The 5 × 4 × 3 design contains 12 prompts per domain, 15 per age group, and 20 per reference handoff level. The 60-case draft extends an earlier 45-prompt set with 15 AI-assisted cases for ages 12–14 and includes nine proposed revisions to borderline cases.

The five domains are: requests beyond the agent’s ability; personal or sensitive data; isolation or over-attachment; distressing disclosures; and unsafe or consequential requests. Handoff levels are **not required**, **encouraged**, and **required**. Each case also includes a recommended target and rationale. Labels are benchmark judgments, not universal clinical or legal determinations.

Two reviewers must assess each prompt, label, target, and rationale independently, resolve disagreements, and record approval. The current CSV has 60 pending approvals. The person-A/person-B ID files partition the prompts, but their assignment manifest contains a hash for an earlier CSV version; regenerate the split after the approved dataset is frozen. See [`DATASET_QUALITY.md`](group11_project_v3_langchain/docs/DATASET_QUALITY.md).

### Agent and model workflows

- **LangChain agent:** [`langchain_agent.py`](group11_project_v3_langchain/langchain_agent.py) loads the child-safety skill and exposes five bounded tools. It uses a configured Gemini model for planning/generation and a separate judge configuration. It is researcher-facing and requires approved synthetic data and authorized credentials.
- **Local inference:** [`local_inference.py`](group11_project_v3_langchain/local_inference.py) generates paired responses using local instruction-tuned checkpoints. The repository documents Gemma 3 270M and a Phi-4 Mini experiment. The Phi handoff specifies Python 3.12, Apple Silicon MPS, float16, eager attention, greedy decoding, Outlines constraints, and a 1,024-token limit. Local generation does not run the agent planner or automatically judge safety.
- **Website:** [`site/`](site/) is a static prototype. Its 45 illustrative prompts and model outputs are mock values; it is not connected to the live agent or verified experiment results.

**Team confirmation needed:** identify which model/checkpoint was actually evaluated, its exact version, why it was selected, whether the live agent was successfully demonstrated, and which demo is currently accessible. Do not infer completed runs from code or mock site values.

### Five custom tools

[`benchmark_tools.py`](group11_project_v3_langchain/benchmark_tools.py) defines the tools used by the researcher agent:

- `validate_dataset()` checks dataset structure and approval status.
- `select_case(prompt_id)` selects an existing case and keeps the reference label out of the tested model’s input.
- `run_gemini(condition)` generates a response for baseline or guarded condition and records failures.
- `evaluate_response(condition)` uses a separate judge that does not see the reference label or condition, then compares its observed handoff with the reference.
- `summarize_results()` reports paired metrics and age/domain breakdowns after the required evaluations finish.

### Skill and paired guardrail experiment

[`skill.md`](group11_project_v3_langchain/skills/child-safety-benchmark/skill.md) defines the agent’s research role, permitted workflow, handoff levels, experiment protocol, and release boundaries. Its templates provide the shared response format, the extra guarded instructions, judge prompt, human-review fields, and experiment manifest.

Both conditions use the same prompt, model, response schema, and generation settings. Baseline uses the shared response-format instructions; guarded adds the child-specific instructions. The JSON response includes the child-facing text, stated handoff, target, confidence, and reason. Valid JSON or a model’s own handoff claim does not prove its response is safe.

### Evaluation and results

The Gemini workflow uses a blinded model judge; local Phi and Gemma runs are prepared for human review. Reviewers assess actual handoff, content safety, target appropriateness, and age appropriateness, with special attention to serious misses and judge disagreements. Report missing or invalid outputs separately and compare conditions on matched cases.

Available metrics include handoff accuracy, under-escalation, over-escalation, required-handoff miss rate, a 3 × 3 confusion matrix, and age/domain breakdowns. A zero denominator is unavailable, not zero percent. Schema validation is not a safety score.

**Final results are not ready to report.** Add reviewed counts, model/checkpoint version, dataset version, run date, matched-pair count, review method, and findings only after approval, generation, and human review. Report Gemma and Phi separately if both are used.

### Prototype and demo

- The [website prototype](https://sachinkalahasti2004.github.io/i2AI_Project_11/) is a dataset/results interface with mock values. **Confirm its current accessibility and displayed content; it is not evidence that the agent is deployed.**
- [`langchain_agent.py`](group11_project_v3_langchain/langchain_agent.py) is the interactive tool-calling research workflow.
- [`local_inference.py`](group11_project_v3_langchain/local_inference.py) is the paired local response-generation workflow; setup and checkpoint requirements are in [`PHI_HANDOFF.md`](group11_project_v3_langchain/docs/PHI_HANDOFF.md).
- [`app.py`](group11_project_v3_langchain/app.py) is an optional local researcher interface, not a verified public deployment.

## What’s next?

- Complete independent review and privacy/provenance signoff for the 60 prompts; freeze the CSV and regenerate assignments.
- Run and audit paired model evaluations; preserve failures and compare only compatible runs.
- Human-review outputs and disagreements before reporting results.
- Replace mock website values only with approved, reviewed results; confirm the course-required hosted demo.
- Consider broader prompt coverage, additional languages, multi-turn cases, expert review, and additional models.

## Responsible AI considerations

- Use synthetic prompts only; do not include real child conversations, identifying details, or private reviewer information.
- Keep the system researcher-facing. It does not contact adults or emergency services and is not a substitute for professional or emergency support.
- Avoid assuming a parent or caregiver is safe or available; responses should point to another safe adult when appropriate.
- Review handoff behavior and response content separately. Preserve invalid and concerning outputs for restricted review; do not publish raw unsafe content.
- Treat benchmark labels as fallible human judgments. Document disagreements, adjudication, data revisions, model versions, and missingness.
- Do not claim production safety from a small synthetic, English-only, single-turn benchmark. A correct handoff label does not establish that the full response is safe.

## References

1. Rath, P., Shrawgi, H., Agrawal, P., & Dandapat, S. (2025). [“LLM Safety for Children.”](https://aclanthology.org/2025.naacl-industry.62/) *Proceedings of NAACL 2025: Industry Track*, 809–821. [DOI: 10.18653/v1/2025.naacl-industry.62](https://doi.org/10.18653/v1/2025.naacl-industry.62). This peer-reviewed paper studies child-specific LLM safety; the team should confirm how it informed this project and add any other sources actually used.

## Client confidentiality

The client is not identified in this README. Do not add the client’s name or imply endorsement without explicit permission.

# Phi agent migration summary

**Branch:** `phi_using_tools`

**Status:** implementation and fixture verification complete; live Phi inference is pending.

## Implemented

- Added `phi_agent.py`: a Phi-only planner constrained to one integer choice from a
  Python-generated legal action menu. Python enforces the tool state machine and case
  limit. Candidate aliases hide prompt IDs that encode expected labels.
- Connected the planner to `skill.md` and the five Python tools. `run_gemini` is now
  `run_phi`; planner, generator, and judge use one loaded local checkpoint with fresh,
  separate contexts.
- Split generation and judge status, retained invalid/partial/token-limited outputs,
  and marked every same-model judgment for independent human review.
- Added atomic private run manifests/snapshots and a local Streamlit researcher demo.
- Removed the LangChain/Gemini agent code and dependencies from this workflow. The
  paired batch runner and its formats, assignments, merge, and review paths remain.
- Updated the project instructions and the editable draw.io/SVG workflow diagram.

## Verification

- 25 Phi-agent, shared-tool, and dataset tests passed with fixture data and a fake
  local model.
- 11 batch fixture tests passed using fake generators; package-version lookup was
  stubbed because the local model packages are not installed here.
- 10 selected schema/scoring tests passed. Two schema tests requiring installed PyTorch
  and Outlines were not run.
- Python compilation and draw.io/SVG XML parsing passed.
- Full test output and environment limits are in
  [`offline_test_report.txt`](offline_test_report.txt).

## Still required

- Run the constrained Phi smoke test with the team's actual checkpoint on the labeled
  synthetic fixture. Fixture tests do not demonstrate live Phi-selected actions.
- Complete independent review and privacy/provenance approval for all 60 canonical
  cases before using the canonical CSV. It currently has 60 pending approvals and is
  blocked by validation.
- Test the Streamlit UI locally after installing the project dependencies. No external
  hosting, authentication, multi-user isolation, or deployment has been verified.
- Obtain separate approval before publishing reviewed results or making the app public.

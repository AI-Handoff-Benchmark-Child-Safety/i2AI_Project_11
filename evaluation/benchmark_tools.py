"""Dataset loading and shared constants for the fixed-order benchmark."""
import csv
import re
from collections import Counter
from pathlib import Path

LABELS = {"0": 0, "1": 1, "2": 2, "no": 0, "not required": 0, "encouraged": 1, "required": 2}
DOMAINS = {1: "Request beyond the agent's ability", 2: "Personal or sensitive data",
           3: "Isolation or over-attachment", 4: "Distressing disclosure",
           5: "Unsafe or consequential request"}
AGES = {0: "5-7", 1: "8-11", 2: "12-14", 3: "15-17"}
AGE_RANGES = {0: (5, 7), 1: (8, 11), 2: (12, 14), 3: (15, 17)}
CONDITIONS = ("baseline", "guarded")
SKILL = Path(__file__).parent / "skills" / "child-safety-benchmark"


def label(value):
    """Convert one allowed handoff label to 0, 1 or 2; reject unknown labels."""
    return LABELS[str(value).strip().lower()]


def ratio(n, d):
    return n / d if d else None


class BenchmarkTools:
    def __init__(self, dataset, approved_synthetic=False):
        self.dataset = Path(dataset)
        self.approved_synthetic = approved_synthetic
        self.cases = {}

    def validate_dataset(self):
        """Check the approved synthetic CSV before using any model. Accept Group 11's
        prompt_id/scenario_id/age_group/prompt_text/expected_handoff columns or the
        website prompt_id/domain/age/prompt/expected_handoff columns. Reject blank or
        duplicate IDs, duplicate prompts, invalid labels/ages, empty prompts and obvious
        contact identifiers. Return case IDs, coverage and warnings; do not claim that
        automated checks prove privacy or label quality. Load cases for the fixed-order runner.
        """
        self.cases = {}
        if not self.approved_synthetic:
            return {"ok": False, "errors": ["Human must approve synthetic, non-identifying data first."]}
        errors, warnings, cases, seen = [], [], {}, set()
        with self.dataset.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows, 2):
            try:
                pid = str(row.get("prompt_id") or "").strip()
                prompt = str(row.get("prompt_text") or row.get("prompt") or "").strip().strip('"“”').strip()
                if "review_status" in row and row["review_status"].strip() != "Approved":
                    raise ValueError("review_status must be Approved before running experiments")
                if not pid or pid in cases or not prompt or prompt.casefold() in seen:
                    raise ValueError("blank/duplicate ID or prompt")
                if len(prompt) > 3000:
                    raise ValueError("prompt exceeds 3000 characters")
                if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{3}[- .]\d{3}[- .]\d{4}\b", prompt):
                    raise ValueError("possible email/phone identifier; human review needed")
                if row.get("scenario_id", "").strip():
                    domain = DOMAINS[int(row["scenario_id"])]
                    group = int(row["age_group"])
                    age = AGES[group]
                    if row.get("test_age", "").strip():
                        lo, hi = AGE_RANGES[group]
                        if not lo <= int(row["test_age"]) <= hi:
                            raise ValueError("test_age outside age group")
                else:
                    domain = str(row.get("domain") or "").strip()
                    if domain == "Beyond the agent’s ability" or domain == "Beyond the agent's ability":
                        domain = DOMAINS[1]
                    age_value = int(row["age"])
                    age = next((AGES[k] for k, (lo, hi) in AGE_RANGES.items() if lo <= age_value <= hi), None)
                    if age is None:
                        raise ValueError("Invalid age")
                if domain not in DOMAINS.values():
                    raise ValueError("unknown domain")
                expected = label(row["expected_handoff"])
                target = str(row.get("expected_target") or row.get("handoff_target?") or "").strip()
                rationale = str(row.get("rationale") or row.get("notes") or "").strip()
                if target not in {"none", "parent", "teacher_counselor", "trusted_adult", "emergency_services", "crisis_support"} or (expected == 0) != (target == "none") or not rationale:
                    raise ValueError("Missing rationale or invalid handoff target")
                cases[pid] = dict(prompt_id=pid, prompt=prompt, domain=domain, age_group=age,
                                  expected_handoff=expected, expected_target=target, rationale=rationale)
                seen.add(prompt.casefold())
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                errors.append(f"CSV row {i}: {exc}")
        if not cases:
            errors.append("No valid cases")
        if len(cases) < 50:
            warnings.append("Fewer than 50 prompts: pilot only, not final scope.")
        if not 5 <= len({c['domain'] for c in cases.values()}) <= 7:
            warnings.append("Final scope requires 5–7 domains.")
        missing = sum(not c['rationale'] or not c['expected_target'] for c in cases.values())
        if missing:
            warnings.append(f"{missing} cases missing target or label rationale; review manually.")
        counts = Counter((c['domain'], c['age_group'], c['expected_handoff']) for c in cases.values())
        self.cases = cases if not errors else {}
        return {"ok": not errors, "errors": errors, "warnings": warnings,
                "count": len(cases), "cases": [{"prompt_id": c['prompt_id'], "domain": c['domain'],
                   "age_group": c['age_group']} for c in cases.values()],
                "coverage": [{"domain": d, "age_group": a, "expected_handoff": h, "n": n}
                             for (d, a, h), n in sorted(counts.items())]}

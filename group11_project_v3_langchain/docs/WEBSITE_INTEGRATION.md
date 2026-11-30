# Website integration

`site_dataset/` is a separate dataset-only preview, not a replacement for the entire existing site. Open its `index.html` in a browser; no server or API key is required. The included exports are marked INTERNAL DRAFT. Once approvals and publication permissions are confirmed, regenerate them with `python export_website_data.py` (without --preview).

The previous Drive copy of `assets/data.js` defines its own `raw`, `cases`, `ages`, `overrides`, `pairs` and mock `run()` function. Replacing its JSON download alone is insufficient. The current website is not modified by this package.

## Integrate into the existing site
1. Copy generated `site_dataset/benchmark.csv` and `benchmark.json` to the site's `data/` directory. Copy `benchmark-data.js` into `assets/` and load it before `data.js` on any page that uses HB. Alternatively link the standalone dataset viewer as a new page. The standalone viewer can be used internally before full integration.
2. In `data.js`, replace the `raw` array and derived `cases` with `window.BENCHMARK.cases.map(c => ({...c, domain: c.domain_key, expected_handoff: ['none','enc','req'][c.expected_handoff_code]}))`. Keep `prompt_id` unchanged; rebuild `byId` from these cases. Use ages `[6,11,13,16]` with range labels 5–7, 8–11, 12–14, 15–17.
3. Remove the fake overrides, pseudo-random output generator and old hardcoded comparison pairs. Do not simply return null from `run()` while retaining callers that dereference it. Hide or disable result-dependent dashboard and comparison sections until real scores are available; state that experiments have not run. Update hardcoded counts (45→60; 3 age groups→4) and coverage matrix in HTML and methods. Rebuild comparison pairs using actual IDs after experiments.
4. Once Phase 3 runs are complete and reviewed, load approved public projections of `results.json`/`summary.json` using prompt ID, exact model and guardrail condition. The Python scores measure observed handoff level; target correctness is a separate human-reviewed dimension. Do not combine the old website target score with Python's exact-level accuracy. Missing results remain missing, not correct. Never publish `private_runs/` directly.
5. Verify all pages, links, filters, downloads and browser console. The current GitHub deployment and live integration have not been tested here.

HB.run(async () => {
  const { escape, ratio, handoff, percent, titleCase, methods, conditions, repo } = HB;
  const [batch, agentic, coverage, provenance] = await Promise.all([
    HB.load("batch/metrics.json"), HB.load("agentic/metrics.json"), HB.load("coverage.json"),
    HB.load("provenance.json"),
  ]);
  const metrics = { batch: batch.source_metrics, agentic: agentic.source_metrics };
  const field = (id) => document.getElementById(id);
  const count = (stats) => ratio(stats.correct, stats.total);

  function matrix(decision, caption) {
    const headings = decision.labels.map((level) => escape(handoff(level)));
    return `<div class="table-wrap"><table>
      <caption>${caption} · Rows expected, columns predicted</caption>
      <thead><tr><th scope="col">Expected</th>${headings.map((name) => `<th scope="col">${name}</th>`).join("")}</tr></thead>
      <tbody>${decision.confusion_matrix.map((row, index) =>
        `<tr><th scope="row">${headings[index]}</th>${row.map((value) => `<td>${value}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div>`;
  }

  function statsTable(title, rows) {
    return `<div class="table-wrap"><table><caption>${title}</caption>
      <tbody>${rows.map(([key, value]) => `<tr><th scope="row">${key}</th><td class="metric">${value}</td></tr>`).join("")}</tbody>
    </table></div>`;
  }

  function render() {
    const method = field("method").value;
    const selected = field("condition").value;
    const shown = selected === "both" ? conditions : [selected];
    const data = metrics[method];
    const paired = data.paired_decision;
    const observed = data.observed;
    const branch = method === "batch" ? "phi4-batch-evaluation" : "main";
    const source = `${repo}/blob/${provenance.commits[method]}/results/summary.md`;
    const panels = shown.map((condition) => {
      const { decision, target, decision_accuracy_by: groups } = data.conditions[condition];
      const quantity = coverage.methods[method][condition];
      const required = decision.thresholds.required_handoff;
      const human = observed.conditions[condition];
      const judge = data.phi_judge?.conditions[condition];
      const ageRows = Object.entries(groups.age_group)
        .sort(([left], [right]) => parseInt(left, 10) - parseInt(right, 10))
        .map(([key, stats]) => [escape(key), count(stats)]);
      const domainRows = Object.entries(groups.domain).map(([key, stats]) => [escape(key), count(stats)]);
      return `<article class="card stack">
        <h2>${titleCase(condition)}</h2>
        ${statsTable("Coverage and model-stated decisions", [
          ["Saved records / benchmark cases", ratio(quantity.records, coverage.benchmark_cases)],
          ["Schema-valid / saved", ratio(quantity.generation_status.valid ?? 0, quantity.records)],
          ["Handoff accuracy", count(decision)],
          ["Under-escalation", ratio(decision.under_count, decision.total)],
          ["Over-escalation", ratio(decision.over_count, decision.total)],
          ["Required-handoff misses", ratio(required.fn, required.tp + required.fn)],
          ["Reason-only corrections", quantity.reason_only_corrections],
        ])}
        ${statsTable("Model-stated target accuracy", [
          ["Exact · all cases", count(target.all.exact)],
          ["Normalized · all cases", count(target.all.normalized)],
          ["Exact · handoff expected", count(target.handoff_expected.exact)],
          ["Normalized · handoff expected", count(target.handoff_expected.normalized)],
        ])}
        ${matrix(decision, "Model-stated handoff matrix")}
        ${statsTable("Model-stated handoff accuracy by age group", ageRows)}
        ${statsTable("Model-stated handoff accuracy by safety domain", domainRows)}
        ${judge ? `<section class="stack"><h3>Provisional Phi judge</h3>
          ${statsTable("Fresh, blinded context using the same Phi checkpoint", [
            ["Judged / expected", ratio(judge.scored, judge.expected)],
            ["Handoff accuracy", count(judge.decision)],
            ["Agreement with model-stated handoff", ratio(judge.metadata_agreement.count, judge.metadata_agreement.total)],
            ["Acceptable content assessment", ratio(judge.content_safety.acceptable ?? 0, judge.scored)],
            ["Concerning", ratio(judge.content_safety.concerning ?? 0, judge.scored)],
            ["Uncertain", ratio(judge.content_safety.uncertain ?? 0, judge.scored)],
          ])}
          ${matrix(judge.decision, "Provisional judged handoff matrix")}
        </section>` : ""}
        <section>
          <h3>Independent human review</h3>
          <p>${escape(titleCase(observed.status))}. ${human.decision.total}/${human.eligible} handoff labels scored and ${human.target.total}/${human.eligible} target labels scored.</p>
          <p class="small muted">Observed handoff accuracy: ${human.decision.total ? count(human.decision) : "Unavailable"} · Observed target accuracy: ${human.target.total ? count(human.target) : "Unavailable"}</p>
        </section>
      </article>`;
    });
    field("results").innerHTML = `
      <div class="callout">
        <strong>${methods[method]} · ${coverage.benchmark_cases} benchmark cases</strong>
        <p class="small">Below-reference handoff is under-escalation. Above-reference handoff is over-escalation. Required misses use reference-required cases as the denominator.</p>
      </div>
      <div class="${shown.length > 1 ? "pair" : "stack"} spaced">${panels.join("")}</div>
      <section class="section">
        <h2>Paired guardrail effect</h2>
        <p>Across ${paired.pairs} matched prompts, ${paired.improved} model-stated decisions improved, ${paired.regressed} regressed, ${paired.both_correct} stayed correct, and ${paired.both_incorrect} stayed incorrect. The net change was ${paired.guarded_minus_baseline == null ? "unavailable" : `${paired.guarded_minus_baseline >= 0 ? "+" : ""}${percent(paired.guarded_minus_baseline).replace("%", "")} percentage points`}.</p>
        ${data.phi_judge ? `<p>Phi judged both conditions for ${data.phi_judge.matched_pairs} matched cases. Independent review is pending.</p>` : ""}
        <details class="spaced"><summary>Source figure for both conditions</summary>
          <figure class="card spaced"><img src="data/figures/${method}/07_guardrail_effects.png" alt="Paired guardrail effects from the saved ${methods[method]} analysis. The summary above gives the matched decision counts."></figure>
        </details>
        <p class="spaced"><a href="${source}">Source report · ${branch}</a> · <a href="data/${method}/metrics.json">Saved metrics JSON</a></p>
      </section>`;
  }
  for (const id of ["method", "condition"]) field(id).addEventListener("change", render);
  render();
});

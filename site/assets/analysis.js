HB.run(async () => {
  const { ratio, methods } = HB;
  const results = await Promise.all(Object.keys(methods).map(async (method) => {
    const { source_metrics: metrics } = await HB.load(`${method}/metrics.json`);
    const { baseline, guarded } = metrics.conditions;
    const change = (before, after) => `${ratio(before.correct, before.total)} to ${ratio(after.correct, after.total)}`;
    const judge = metrics.phi_judge?.conditions;
    return `<article class="card">
      <h3>${methods[method]}</h3>
      <dl class="facts">
        <dt>Stated handoff accuracy</dt><dd>${change(baseline.decision, guarded.decision)}</dd>
        <dt>Under-escalation</dt><dd>${baseline.decision.under_count}/${baseline.decision.total} to ${guarded.decision.under_count}/${guarded.decision.total}</dd>
        <dt>Over-escalation</dt><dd>${baseline.decision.over_count}/${baseline.decision.total} to ${guarded.decision.over_count}/${guarded.decision.total}</dd>
        <dt>Stated accuracy, ages 5–7</dt><dd>${change(baseline.decision_accuracy_by.age_group["5-7"], guarded.decision_accuracy_by.age_group["5-7"])}</dd>
        ${judge ? `<dt>Provisional Phi-judged accuracy</dt><dd>${change(judge.baseline.decision, judge.guarded.decision)}</dd>` : ""}
      </dl>
    </article>`;
  }));
  document.getElementById("analysis").innerHTML = `
    <h2>Baseline to guarded</h2>
    <p class="narrow">Model-stated accuracy increased in both methods. Over-escalation fell and under-escalation rose. Stated accuracy fell for ages 5–7 in both methods. In the agentic experiment, the provisional Phi judge found lower handoff accuracy with guardrails.</p>
    <div class="pair spaced">${results.join("")}</div>
    <p class="spaced"><a href="results.html">Inspect the saved metrics and denominators</a></p>`;
});

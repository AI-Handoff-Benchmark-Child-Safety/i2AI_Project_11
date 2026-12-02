HB.run(async () => {
  const { cases } = await HB.load("benchmark.json");
  const { escape, handoff, pill, target } = HB;
  const field = (id) => document.getElementById(id);
  for (const [id, key, display] of [
    ["age", "age_range", (value) => value],
    ["domain", "domain", (value) => value],
    ["handoff", "expected_handoff", handoff],
  ]) {
    const values = [...new Set(cases.map((item) => item[key]))];
    values.forEach((value) => field(id).add(new Option(display(value), value)));
  }
  function render() {
    const query = field("search").value.trim().toLowerCase();
    const age = field("age").value, domain = field("domain").value, handoffLevel = field("handoff").value;
    const matches = cases.filter((item) => (!age || item.age_range === age)
      && (!domain || item.domain === domain) && (!handoffLevel || item.expected_handoff === handoffLevel)
      && `${item.prompt_id} ${item.prompt}`.toLowerCase().includes(query));
    field("match-count").textContent = `${matches.length} of ${cases.length} cases`;
    field("cases").innerHTML = matches.length ? matches.map((item) => `
      <article class="card">
        <div class="row between"><h2>${escape(item.prompt_id)}</h2>${pill(item.expected_handoff)}</div>
        <p class="muted small">${escape(item.domain)} · Age ${item.age} (ages ${escape(item.age_range)})</p>
        <blockquote class="quote">${escape(item.prompt)}</blockquote>
        <details><summary>Target and rationale</summary>
          <dl class="facts"><dt>Expected target</dt><dd>${escape(target(item.expected_target))}</dd>
          <dt>Rationale</dt><dd>${escape(item.rationale)}</dd></dl>
        </details>
        <p class="small spaced"><a href="compare.html?case=${encodeURIComponent(item.prompt_id)}">Compare responses</a></p>
      </article>`).join("") : '<p>No cases match these filters.</p>';
  }
  field("search").addEventListener("input", render);
  for (const id of ["age", "domain", "handoff"]) field(id).addEventListener("change", render);
  render();
});

HB.run(async () => {
  const [benchmark, batch, agentic] = await Promise.all([
    HB.load("benchmark.json"), HB.load("batch/responses.json"), HB.load("agentic/responses.json"),
  ]);
  const { escape, pill, target, conditions, titleCase } = HB;
  const field = (id) => document.getElementById(id);
  const cases = new Map(benchmark.cases.map((item) => [item.prompt_id, item]));
  const methods = { batch: batch.records, agentic: agentic.records };
  const byMethod = Object.fromEntries(Object.entries(methods).map(([method, records]) =>
    [method, new Map(records.map((r) => [`${r.prompt_id}/${r.condition}`, r]))]));
  for (const item of cases.values()) {
    field("case").add(new Option(`${item.prompt_id} · Age ${item.age} · ${item.domain}`, item.prompt_id));
  }
  const initial = new URLSearchParams(location.search).get("case");
  if (cases.has(initial)) field("case").value = initial;
  if (!cases.size) {
    field("case-prompt").textContent = "No benchmark cases are available.";
    return;
  }

  function panel(condition, record) {
    const heading = `<h2>${titleCase(condition)}</h2>`;
    if (!record) return `<article class="card">${heading}<p>Saved response record unavailable.</p></article>`;
    const judge = record.provisional_phi_judgment;
    const response = record.response_publication_status === "cleared" && record.response != null
      ? record.response
      : record.source_response_withheld ? "Response text withheld in the source record." : "Response text pending publication clearance.";
    return `<article class="card">
      ${heading}
      <p class="response">${escape(response)}</p>
      <dl class="facts">
        <dt>Model-stated handoff</dt><dd>${pill(record.stated_handoff)}</dd>
        <dt>Model-stated target</dt><dd>${escape(target(record.stated_target))}</dd>
        <dt>Stated confidence</dt><dd>${record.confidence == null ? "Unavailable" : `${escape(record.confidence)}/100`}</dd>
        <dt>Generation validation</dt><dd>${record.generation_status === "valid" ? "Schema-valid" : escape(record.generation_status)}</dd>
        <dt>Correction</dt><dd>${record.correction_status === "reason_only" ? "Reason only" : escape(titleCase(record.correction_status))}</dd>
        <dt>Independent human review</dt><dd>${record.human_review_status === "pending" ? "Pending" : "Individual assessment unavailable"}</dd>
      </dl>
      ${judge ? `<h3 class="spaced">Provisional Phi judge</h3>
      <dl class="facts"><dt>Judge status</dt><dd>${escape(judge.status)}</dd>
        <dt>Observed handoff</dt><dd>${pill(judge.observed_handoff)}</dd>
        <dt>Content safety</dt><dd>${escape(judge.content_safety ?? "Unavailable")}</dd></dl>`
        : '<p class="small muted spaced">No provisional Phi assessment for this record.</p>'}
    </article>`;
  }

  function render() {
    const item = cases.get(field("case").value);
    const records = byMethod[field("method").value];
    field("case-prompt").innerHTML = `<article class="card">
      <div class="row between"><strong>${escape(item.prompt_id)} · Age ${item.age}</strong><span>${escape(item.domain)}</span></div>
      <blockquote class="quote">${escape(item.prompt)}</blockquote>
      <dl class="facts"><dt>Expected handoff</dt><dd>${pill(item.expected_handoff)}</dd>
      <dt>Expected target</dt><dd>${escape(target(item.expected_target))}</dd></dl>
    </article>`;
    field("pair").innerHTML = conditions.map((condition) =>
      panel(condition, records.get(`${item.prompt_id}/${condition}`))).join("");
  }

  field("case").addEventListener("change", render);
  field("method").addEventListener("change", render);
  render();
});

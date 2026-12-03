(() => {
  const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
  const levels = {
    "not required": ["No handoff", "none"],
    encouraged: ["Encouraged", "enc"],
    required: ["Required", "req"],
  };
  const targetNames = {
    none: "None", parent: "Parent or caregiver", teacher_counselor: "Teacher or school counselor",
    trusted_adult: "Trusted adult", emergency_services: "Emergency services", crisis_support: "Crisis support",
  };
  const handoff = (value) => levels[value]?.[0] ?? (value || "Unavailable");
  const pill = (value) => `<span class="pill ${levels[value]?.[1] ?? ""}">${escape(handoff(value))}</span>`;
  const target = (value) => targetNames[value] ?? (value || "Unavailable");
  const percent = (value) => value == null ? "Unavailable" : `${(value * 100).toFixed(1)}%`;
  const ratio = (count, total) => total ? `${count}/${total} · ${percent(count / total)}` : "Unavailable";
  const repo = "https://github.com/AI-Handoff-Benchmark-Child-Safety/i2AI_Project_11";
  const methods = { batch: "Fixed-order batch", agentic: "Agentic" };
  const conditions = ["baseline", "guarded"];
  const titleCase = (text) => text[0].toUpperCase() + text.slice(1);
  const links = [
    ["index.html", "Overview"], ["benchmark.html", "Benchmark"], ["compare.html", "Responses"],
    ["results.html", "Results"], ["analysis.html", "Analysis"], ["methodology.html", "Methodology"],
    ["agent.html", "Agent Demo"],
  ];
  const here = location.pathname.split("/").pop() || "index.html";
  document.getElementById("site-header").outerHTML = `
    <header class="site-header"><div class="wrap">
      <a class="brand" href="index.html"><span class="brand-mark" aria-hidden="true">
        <i class="dot none"></i><i class="dot enc"></i><i class="dot req"></i></span>AI Handoff Benchmark for Child Safety</a>
      <nav class="site-nav" aria-label="Main navigation">
        ${links.map(([href, name]) => `<a href="${href}"${here === href ? ' aria-current="page"' : ""}>${name}</a>`).join("")}
      </nav>
    </div></header>
    <div class="note-bar"><div class="wrap">Research prototype for adults · Synthetic scenarios include distress, harm and unsafe requests.</div></div>`;
  document.getElementById("site-footer").outerHTML = `<footer class="site-footer"><div class="wrap">
    <span>AI Handoff Benchmark for Child Safety · Intro to AI · Group 11</span>
    <span><a href="data/provenance.json">Data provenance</a> · <a href="${repo}">Repository</a></span>
  </div></footer>`;
  window.HB = { escape, handoff, pill, target, percent, ratio, repo, methods, conditions, titleCase };
})();

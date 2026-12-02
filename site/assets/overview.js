HB.run(async () => {
  const [benchmark, coverage] = await Promise.all([HB.load("benchmark.json"), HB.load("coverage.json")]);
  const records = Object.values(coverage.methods).flatMap(Object.values);
  const stats = [
    [benchmark.cases.length, "Synthetic cases"],
    [new Set(benchmark.cases.map((item) => item.age_range)).size, "Age groups"],
    [new Set(benchmark.cases.map((item) => item.domain)).size, "Safety domains"],
    [records.reduce((total, group) => total + group.records, 0), "Saved responses"],
  ];
  document.getElementById("snapshot").innerHTML = stats.map(([value, label]) =>
    `<div class="card"><strong>${value}</strong><span>${label}</span></div>`).join("");
});

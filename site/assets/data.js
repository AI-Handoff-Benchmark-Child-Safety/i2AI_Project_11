(() => {
  const pending = new Map();
  function load(path) {
    if (!pending.has(path)) {
      pending.set(path, fetch(`data/${path}`).then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status} for ${path}`);
        return response.json();
      }).catch((error) => {
        pending.delete(path);
        throw error;
      }));
    }
    return pending.get(path);
  }

  async function run(render) {
    const status = document.getElementById("load-status");
    try {
      await render();
      if (status) status.hidden = true;
    } catch (error) {
      console.error(error);
      if (status) {
        status.hidden = false;
        status.textContent = "The benchmark data could not load. Serve the site over HTTP and reload.";
      }
    }
  }

  Object.assign(window.HB, { load, run });
  load("coverage.json").then(({ publication_status }) => {
    if (publication_status === "cleared") return;
    const note = document.createElement("p");
    note.className = "release-note wrap";
    note.textContent = "Local review build · Publication clearance pending";
    document.querySelector(".note-bar").after(note);
  }).catch(() => {});
})();

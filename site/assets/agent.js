(() => {
  const hostedDemoUrl = null;
  const link = document.getElementById("launch-demo");
  const status = document.getElementById("demo-status");

  if (hostedDemoUrl) {
    try {
      const url = new URL(hostedDemoUrl);
      if (url.protocol !== "https:" || url.username || url.password) throw new Error("Expected a verified HTTPS URL");
      link.href = url.href;
      link.textContent = "Open hosted Streamlit demo";
      link.hidden = false;
      status.textContent = "Sign in with an authorized researcher account.";
      return;
    } catch (error) {
      console.error("Agent Demo URL is invalid", error);
    }
  }

  if (["localhost", "127.0.0.1"].includes(location.hostname)) {
    link.href = "http://127.0.0.1:8501/";
    link.textContent = "Open running local demo";
    link.hidden = false;
  }
})();

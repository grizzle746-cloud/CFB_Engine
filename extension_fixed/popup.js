(async function(){
  const $ = (s) => document.querySelector(s);
  const statusEl = $("#status");
  const toggleEl = $("#toggle");

  async function getActiveTabId(){
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    return tab && tab.id;
  }

  async function updateStatus(){
    const tabId = await getActiveTabId();
    if (!tabId) { statusEl.textContent = "No active tab"; return; }
    chrome.tabs.sendMessage(tabId, { type: "p6.status" }, (res) => {
      const running = !!(res && res.running);
      statusEl.textContent = running ? "Scanning…" : "Idle";
      toggleEl.textContent = running ? "Stop" : "Start";
    });
    chrome.runtime.sendMessage({ type: "getCfg" }, (cfg) => {
      const p = document.getElementById("cfg");
      p.textContent = `POST: ${cfg?.postURL || "?"} | League: ${cfg?.league || "?"}`;
    });
  }

  toggleEl.addEventListener("click", async () => {
    const tabId = await getActiveTabId();
    if (!tabId) return;
    // read current
    chrome.tabs.sendMessage(tabId, { type: "p6.status" }, (res) => {
      const running = !!(res && res.running);
      chrome.tabs.sendMessage(tabId, { type: "p6.toggle", running: !running }, (out) => {
        updateStatus();
      });
    });
  });

  // init
  updateStatus();
})();

// content.js
(() => {
  const STATE = { running: false };

  // Inject page.js (so it can hook fetch/xhr in the page context)
  function injectPage() {
    const s = document.createElement("script");
    s.src = chrome.runtime.getURL("page.js");
    (document.documentElement || document.head || document.body).appendChild(s);
    s.remove();
  }

  // Bridge: page -> content -> background
  window.addEventListener("message", (ev) => {
    const m = ev.data || {};
    if (m.type === "p6.getConfig") {
      chrome.storage.local.get(["league"]).then(st => {
        window.postMessage({ type: "p6.config", cfg: { league: st.league || "nfl" } }, "*");
      });
    }
    if (m.type === "p6.postRows" && Array.isArray(m.rows) && m.rows.length) {
      chrome.runtime.sendMessage({ type: "postRows", rows: m.rows }, (res) => {
        // no-op; could show badge, etc.
      });
    }
  }, false);

  // Popup control
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg && msg.type === "p6.toggle") {
      STATE.running = !!msg.running;
      if (STATE.running) {
        triggerScan();
      }
      sendResponse({ ok:true, running: STATE.running });
      return true;
    }
    if (msg && msg.type === "p6.status") {
      sendResponse({ running: STATE.running });
      return true;
    }
  });

  // Minimal DOM scan (fallback when network hook misses)
  function delay(ms){ return new Promise(r=>setTimeout(r,ms)); }
  async function triggerScan() {
    if (!STATE.running) return;
    // try click-visible cards to force-load modals/content (selectors are best-effort and safe if not found)
    const cards = Array.from(document.querySelectorAll('[data-testid*="player-card"], [role="button"]'));
    for (const el of cards.slice(0, 80)) {
      if (!STATE.running) break;
      try { el.click(); } catch {}
      await delay(50);
    }
    // schedule next scan to catch lazy loads
    if (STATE.running) setTimeout(triggerScan, 2000);
  }

  // Map label strings to canonical prop/stat_name
  function toStatName(prop) {
    if (/Pass/i.test(prop) && /Y(ards|ds)/i.test(prop)) return "pass_yds";
    if (/Rush/i.test(prop) && /Y(ards|ds)/i.test(prop)) return "rush_yds";
    if (/Rec/i.test(prop)  && /Y(ards|ds)/i.test(prop)) return "rec_yds";
    return null; // skip non-yardage (e.g., Receptions)
  }

  // Modal/DOM parser (secondary source)
  function parseModalsAndEnqueue() {
    const modals = Array.from(document.querySelectorAll('[role="dialog"], [data-testid*="modal"]'));
    const rows = [];
    for (const modal of modals) {
      const player = (modal.querySelector('[data-testid*="player-name"], [class*="PlayerName"]') || {}).textContent || "";
      const lines = Array.from(modal.querySelectorAll('[data-testid*="market-row"], [class*="MarketRow"]'));
      for (const row of lines) {
        const label = (row.querySelector('[data-testid*="label"], [class*="Label"]') || {}).textContent || "";
        const lineTxt = (row.querySelector('[data-testid*="line"], [class*="Line"]') || {}).textContent || "";
        const prop = /\bPass(ing)?\s*Y(ards|ds)\b/i.test(label) ? "Passing Yards"
                  : /\bRush(ing)?\s*Y(ards|ds)\b/i.test(label) ? "Rushing Yards"
                  : /\bRec(eiv(ing)?)?\s*Y(ards|ds)\b/i.test(label) ? "Receiving Yards"
                  : "";
        const stat = toStatName(prop);
        const thr = parseFloat((lineTxt||"").replace(/[^\d.]+/g,""));
        if (!player || !prop || !stat || Number.isNaN(thr)) continue;
        rows.push({ player_name: player, prop, stat_name: stat, threshold: thr, source: "pick6_dom" });
      }
    }
    if (rows.length) {
      chrome.runtime.sendMessage({ type: "postRows", rows });
    }
  }

  injectPage();

  // As a safety, run periodic DOM parse
  setInterval(() => { if (STATE.running) parseModalsAndEnqueue(); }, 3000);

})();

// content.js – Safe clicker (tabs + player names only) + page.js injection
(() => {
  const STATE = { running: false };

  // Inject page.js (hooks fetch/xhr to capture network payloads)
  (function injectPage(){
    const s = document.createElement("script");
    s.src = chrome.runtime.getURL("page.js");
    (document.documentElement || document.head || document.body).appendChild(s);
    s.remove();
  })();

  // Bridge messages between page.js and background
  window.addEventListener("message", async (ev) => {
    const m = ev.data || {};
    if (m.type === "p6.getConfig") {
      const st = await chrome.storage.local.get(["league"]);
      window.postMessage({ type: "p6.config", cfg: { league: st.league || "nfl" } }, "*");
    }
    if (m.type === "p6.postRows" && Array.isArray(m.rows) && m.rows.length) {
      chrome.runtime.sendMessage({ type: "postRows", rows: m.rows });
    }
  }, false);

  // ---- SAFE CLICKER ----
  function delay(ms){ return new Promise(r=>setTimeout(r, ms)); }
  function isVisible(el){
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    const st = window.getComputedStyle(el);
    if (st.visibility === "hidden" || st.display === "none" || st.pointerEvents === "none") return false;
    return rect.width > 6 && rect.height > 6 && rect.bottom > 0 && rect.right > 0 &&
           rect.top < (window.innerHeight||1) && rect.left < (window.innerWidth||1);
  }
  function findClickable(el){
    if (!el) return null;
    if (el.matches('a,button,[role="button"],[tabindex]')) return el;
    return el.closest('a,button,[role="button"],[tabindex]');
  }
  function textMatch(el, rex){
    return el && rex.test((el.textContent || "").trim());
  }

  // Tabs we want
  const TAB_TEXT_PATTERNS = [
    /\bPass(ing)?\s*Y(ards|ds)\b/i,
    /\bRush(ing)?\s*Y(ards|ds)\b/i,
    /\bRec(eiv(ing)?)?\s*Y(ards|ds)\b/i,
  ];
  const TAB_CANDIDATE_SEL = [
    '[role="tab"]',
    'button',
    '[data-testid*="tab"]',
    '[data-testid*="subcategory"]'
  ].join(',');

  async function clickStatTabs() {
    const tabs = Array.from(document.querySelectorAll(TAB_CANDIDATE_SEL));
    for (const rex of TAB_TEXT_PATTERNS) {
      const tab = tabs.find(t => isVisible(t) && textMatch(t, rex));
      if (tab) {
        const clickTarget = findClickable(tab) || tab;
        clickTarget.scrollIntoView({ block: "center" });
        await delay(60);
        try { clickTarget.click(); } catch {}
        await delay(200);
      }
    }
  }

  const PLAYER_NAME_SEL = [
    '[data-testid*="player-name"]',
    '[data-qa*="player-name"]',
    '[class*="PlayerName"]',
    '[aria-label*="player name"]'
  ].join(',');

  const BLOCK_WORDS = /\b(More|Less|Over|Under|Make a Pick|Submit|Add to|Clear)\b/i;

  async function clickPlayerNames(limit=120) {
    const seen = new WeakSet();
    const nodes = Array.from(document.querySelectorAll(PLAYER_NAME_SEL))
      .filter(isVisible)
      .slice(0, limit);

    for (const nameEl of nodes) {
      if (BLOCK_WORDS.test(nameEl.textContent || "")) continue;
      const clickTarget = findClickable(nameEl) || nameEl;
      if (!clickTarget || seen.has(clickTarget)) continue;
      seen.add(clickTarget);
      clickTarget.scrollIntoView({ block: "center" });
      await delay(60);
      try { clickTarget.click(); } catch {}
      await delay(120);
    }
  }

  async function triggerScan() {
    if (!STATE.running) return;
    try {
      await clickStatTabs();
      await clickPlayerNames(120);
    } finally {
      if (STATE.running) setTimeout(triggerScan, 2500);
    }
  }

  // Popup bridge
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "p6.toggle") {
      STATE.running = !!msg.running;
      if (STATE.running) triggerScan();
      sendResponse({ ok:true, running: STATE.running });
      return true;
    }
    if (msg.type === "p6.status") {
      sendResponse({ running: STATE.running });
      return true;
    }
  });
})();

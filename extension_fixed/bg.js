// bg.js (MV3 service worker) – fixed
const DEFAULTS = {
  postURL: "http://127.0.0.1:8787/pick6", // change if you run on another port
  league: "nfl",                          // you can override in Options
  token: ""
};

function chunk(arr, size) {
  const out = [];
  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));
  return out;
}

async function getCfg() {
  const st = await chrome.storage.local.get(["postURL", "league", "token"]);
  return {
    postURL: st.postURL || DEFAULTS.postURL,
    league:  st.league  || DEFAULTS.league,
    token:   st.token   || DEFAULTS.token
  };
}

async function postRows(rows) {
  if (!rows || !rows.length) return { received: 0, written: 0 };

  const cfg = await getCfg();
  const headers = { "Content-Type": "application/json", "X-League": cfg.league };
  if (cfg.token) headers["X-Token"] = cfg.token;

  let totalReceived = 0, totalWritten = 0;
  for (const part of chunk(rows, 100)) {
    totalReceived += part.length;
    try {
      const res = await fetch(cfg.postURL, { method: "POST", headers, body: JSON.stringify(part) });
      const json = await res.json().catch(() => ({}));
      totalWritten += Number(json.written || 0);
    } catch (e) {
      console.warn("[bg] POST failed:", e);
    }
  }
  return { received: totalReceived, written: totalWritten };
}

chrome.runtime.onInstalled.addListener(async () => {
  // seed defaults if not set
  const cur = await chrome.storage.local.get(["postURL", "league", "token"]);
  await chrome.storage.local.set({
    postURL: cur.postURL ?? DEFAULTS.postURL,
    league:  cur.league  ?? DEFAULTS.league,
    token:   typeof cur.token === "string" ? cur.token : DEFAULTS.token
  });
  console.log("[bg] installed; defaults ensured");
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "postRows" && Array.isArray(msg.rows)) {
    postRows(msg.rows).then(sendResponse).catch(err => {
      sendResponse({ error: String(err) });
    });
    return true; // keep sendResponse alive (async)
  }

  if (msg.type === "getCfg") {
    getCfg().then(sendResponse);
    return true;
  }
});

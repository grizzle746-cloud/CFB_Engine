// page.js (injected into page context) – hooks fetch/XHR to capture network payloads
(() => {
  "use strict";
  const CFG = { league: "nfl" };

  function postToContent(type, payload) {
    window.postMessage({ type, ...payload }, "*");
  }

  // Ask content for current league
  window.postMessage({ type: "p6.getConfig" }, "*");
  window.addEventListener("message", (ev) => {
    const m = ev.data || {};
    if (m.type === "p6.config" && m.cfg && m.cfg.league) {
      CFG.league = m.cfg.league;
    }
  }, false);

  function safeParse(jsonStr) {
    try { return JSON.parse(jsonStr); } catch { return null; }
  }

  function guessRowsFromPayload(payload) {
    const rows = [];
    function addRow(player, prop, stat, threshold) {
      if (!player || !stat || threshold==null || isNaN(+threshold)) return;
      rows.push({
        player_name: String(player||""),
        prop: prop || "",
        stat_name: stat,
        threshold: +threshold,
        team: "",
        opponent: "",
        kickoff_et: "",
        source: "pick6_net",
        league: CFG.league
      });
    }

    // Heuristics: DraftKings Pick6 payloads often contain label abbreviations
    const mapLabel = (label) => {
      const s = String(label||"");
      if (/\b(Pass(ing)?\s*Y(ards|ds)|PY)\b/i.test(s)) return ["Passing Yards","pass_yds"];
      if (/\b(Rush(ing)?\s*Y(ards|ds)|RY)\b/i.test(s)) return ["Rushing Yards","rush_yds"];
      if (/\b(Rec(eiv(ing)?)?\s*Y(ards|ds)|RECY?DS?)\b/i.test(s)) return ["Receiving Yards","rec_yds"];
      return [null,null];
    };

    // Look for generic structures
    const walk = (obj) => {
      if (!obj) return;
      if (Array.isArray(obj)) { obj.forEach(walk); return; }
      if (typeof obj === "object") {
        const keys = Object.keys(obj);
        // attempt to pick out a market row
        if ((keys.includes("player") || keys.includes("playerName")) && (keys.includes("label") || keys.includes("market"))) {
          const player = obj.player || obj.playerName || "";
          const label  = obj.label || obj.market || "";
          const [prop, stat] = mapLabel(label);
          const line   = obj.line || obj.threshold || obj.value || obj.projection || null;
          addRow(player, prop, stat, line);
        }
        // recurse
        for (const k of keys) walk(obj[k]);
      }
    };
    walk(payload);

    return rows;
  }

  // Hook fetch
  const _fetch = window.fetch;
  window.fetch = async function(...args) {
    try {
      const res = await _fetch.apply(this, args);
      try {
        const clone = res.clone();
        const txt = await clone.text();
        if (txt && txt.length <= 2_000_000) { // avoid giant bodies
          const json = safeParse(txt);
          if (json) {
            const rows = guessRowsFromPayload(json);
            if (rows.length) postToContent("p6.postRows", { rows });
          }
        }
      } catch {}
      return res;
    } catch (e) {
      return Promise.reject(e);
    }
  };

  // Hook XHR
  const _open = XMLHttpRequest.prototype.open;
  const _send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function(method, url, async, user, pass) {
    this._p6 = { method, url };
    return _open.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function(body) {
    this.addEventListener("load", function() {
      try {
        const txt = this.responseText;
        const json = safeParse(txt);
        if (json) {
          const rows = guessRowsFromPayload(json);
          if (rows.length) postToContent("p6.postRows", { rows });
        }
      } catch {}
    });
    return _send.apply(this, arguments);
  };

  // Also run a light DOM scan in case network misses
  function domScan() {
    const rows = [];
    const cards = Array.from(document.querySelectorAll('[data-testid*="player"], [data-qa*="player"]'));
    const seen = new Set();
    function fmt(n){ return Number(n).toFixed(1); }
    for (const card of cards) {
      const player = (card.querySelector('[data-testid*="name"], [class*="PlayerName"]') || {}).textContent || "";
      const label  = (card.querySelector('[data-testid*="label"], [class*="Label"]') || {}).textContent || "";
      const lineTx = (card.querySelector('[data-testid*="line"], [class*="Line"]') || {}).textContent || "";
      const [prop, stat] = (function(lab){
        if (/\bPass(ing)?\s*Y(ards|ds)\b/i.test(lab)) return ["Passing Yards","pass_yds"];
        if (/\bRush(ing)?\s*Y(ards|ds)\b/i.test(lab)) return ["Rushing Yards","rush_yds"];
        if (/\bRec(eiv(ing)?)?\s*Y(ards|ds)\b/i.test(lab)) return ["Receiving Yards","rec_yds"];
        return [null,null];
      })(label);
      const line = parseFloat((lineTx||"").replace(/[^\d.]+/g,""));
      if (!player || !prop || !stat || Number.isNaN(line)) continue;
      const key = `${player}:${prop}:${fmt(line)}`;
      if (seen.has(key)) continue; seen.add(key);
      rows.push({ player_name: player, prop, stat_name: stat, threshold: +line, source: "pick6_dom", league: CFG.league });
    }
    if (rows.length) postToContent("p6.postRows", { rows });
  }
  if (document.readyState === "loading") addEventListener("DOMContentLoaded", ()=>setTimeout(domScan, 300), {once:true});
  else setTimeout(domScan, 300);
})();

// page.js – hook fetch/XHR + map NFL/CFB yardage labels
(() => {
  "use strict";
  const CFG = { league: "nfl" };
  function postToContent(type, payload){ window.postMessage({ type, ...payload }, "*"); }
  window.postMessage({ type: "p6.getConfig" }, "*");
  window.addEventListener("message", (ev) => {
    const m = ev.data || {};
    if (m.type === "p6.config" && m.cfg && m.cfg.league) CFG.league = m.cfg.league;
  }, false);

  function safeParse(s){ try { return JSON.parse(s); } catch { return null; } }
  function mapLabel(label){
    const s = String(label||"");
    if (/\b(Pass(ing)?\s*Y(ards|ds)|PY)\b/i.test(s)) return ["Passing Yards","pass_yds"];
    if (/\b(Rush(ing)?\s*Y(ards|ds)|RY)\b/i.test(s)) return ["Rushing Yards","rush_yds"];
    if (/\b(Rec(eiv(ing)?)?\s*Y(ards|ds)|RECY?DS?)\b/i.test(s)) return ["Receiving Yards","rec_yds"];
    return [null,null];
  }
  function addRow(rows, player, prop, stat, line){
    if (!player || !stat) return;
    const v = Number(line);
    if (!isFinite(v)) return;
    rows.push({ player_name: String(player||""), prop: prop||"", stat_name: stat, threshold: v, source: "pick6_net", league: CFG.league });
  }
  function fromPayload(payload){
    const rows = [];
    const walk = (o) => {
      if (!o) return;
      if (Array.isArray(o)) { o.forEach(walk); return; }
      if (typeof o === "object") {
        const keys = Object.keys(o);
        if ((keys.includes("player")||keys.includes("playerName")) && (keys.includes("label")||keys.includes("market"))) {
          const player = o.player || o.playerName || "";
          const label  = o.label  || o.market || "";
          const [prop, stat] = mapLabel(label);
          const line   = o.line || o.threshold || o.value || o.projection || null;
          addRow(rows, player, prop, stat, line);
        }
        for (const k of keys) walk(o[k]);
      }
    };
    walk(payload);
    return rows;
  }

  // fetch hook
  const _fetch = window.fetch;
  window.fetch = async function(...args){
    const res = await _fetch.apply(this, args);
    try {
      const clone = res.clone();
      const txt = await clone.text();
      if (txt && txt.length <= 2_000_000) {
        const json = safeParse(txt);
        if (json) {
          const rows = fromPayload(json);
          if (rows.length) postToContent("p6.postRows", { rows });
        }
      }
    } catch {}
    return res;
  };

  // XHR hook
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
          const rows = fromPayload(json);
          if (rows.length) postToContent("p6.postRows", { rows });
        }
      } catch {}
    });
    return _send.apply(this, arguments);
  };
})();

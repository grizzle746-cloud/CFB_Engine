// ==UserScript==
// @name         Pick6 Full Fetch (Deep Hook + Auto‑Click + Multi‑Tab v2.2)
// @namespace    local.pick6
// @version      2.2
// @description  Capture all Pick6 offer JSON with deep hooks, resilient auto‑clicks, and a multi‑tab market walker. Saves file + POSTs to a local receiver.
// @match        https://pick6.draftkings.com/*
// @run-at       document-start
// @grant        GM_download
// @grant        GM_xmlhttpRequest
// @connect      127.0.0.1
// @connect      localhost
// ==/UserScript==

(function () {
  'use strict';

  // ------------------ CONFIG ------------------
  const DEFAULT_LEAGUE = 'cfb';
  const MIN_BYTES = 2000;                // ignore tiny non-offer payloads
  const SCROLL_STEPS = 20;               // viewport scrolls per market
  const SCROLL_PAUSE_MS = 220;           // delay between scroll steps
  const CLICK_PAUSE_MS  = 200;           // delay between card clicks
  const OPEN_WAIT_MS    = 350;           // wait for modal network call after a click
  const MAX_CARDS_PER_MARKET = null;     // null = unlimited; else number

  // Only the three primary stats (your request)
  const MARKET_BUTTONS = [ 'Passing Yards', 'Receiving Yards', 'Rushing Yards' ];

  // Re‑arm periodically so we never miss a payload between markets
  const AUTO_REARM_MS = 1200;

  // ------------------ STATE ------------------
  let armed = false;                     // capture next qualifying payload
  let captures = 0;                      // number of JSON saves this tab
  let league = (localStorage.getItem('p6.league') || DEFAULT_LEAGUE).toLowerCase();
  let postURL = localStorage.getItem('p6.postURL') || 'http://127.0.0.1:8787/pick6';
  let running = false;                   // auto runner on/off
  const TAB_ID = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

  // ------------------ UI ------------------
  const cssBtn = 'padding:4px 8px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer;font:12px system-ui;';
  function pad(n){return String(n).padStart(2,'0')} 
  function ts(){const d=new Date();return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`} 
  function setMsg(t){const el=document.getElementById('p6msg'); if(el) el.textContent=t}

  function buildBar(){
    if (document.getElementById('p6bar')) return;
    const el = document.createElement('div');
    el.id = 'p6bar';
    el.style.cssText = [
      'position:fixed;right:10px;bottom:10px;z-index:999999;display:flex;gap:8px;align-items:center',
      'font:12px system-ui;background:#fff;border:1px solid #ddd;border-radius:10px;padding:8px 10px',
      'box-shadow:0 6px 18px rgba(0,0,0,.15)'
    ].join(';');

    const armBtn = document.createElement('button');
    armBtn.style = cssBtn; armBtn.textContent = 'Arm';
    armBtn.onclick = ()=>{ armed=!armed; armBtn.textContent = armed ? 'Armed' : 'Arm'; };

    const runBtn = document.createElement('button');
    runBtn.style = cssBtn; runBtn.textContent = 'Start Full Fetch';
    runBtn.onclick = ()=> running ? stopRunner() : startRunner();

    const sel = document.createElement('select');
    sel.style = cssBtn + 'padding:4px;';
    ;['cfb','nfl','nba','mlb','nhl','custom'].forEach(v=>{
      const o=document.createElement('option'); o.value=v; o.textContent=v.toUpperCase(); sel.appendChild(o);
    });
    sel.value = league; sel.onchange = ()=>{ league=sel.value; localStorage.setItem('p6.league',league) };

    const post = document.createElement('input');
    post.type='text'; post.placeholder='POST url'; post.size=28; post.value=postURL; post.style.font='12px monospace';
    post.onchange=()=>{ postURL=post.value.trim(); localStorage.setItem('p6.postURL', postURL) };

    const msg = document.createElement('span'); msg.id='p6msg'; msg.style='margin-left:6px;min-width:220px;display:inline-block';

    const openBtn = document.createElement('button');
    openBtn.style = cssBtn; openBtn.textContent='Open Inbox';
    openBtn.onclick = ()=> window.open('/inbox','_blank');

    const cap = document.createElement('span'); cap.id='p6cap'; cap.style='margin-left:6px;color:#444'; cap.textContent='captured=0';

    el.append(armBtn, runBtn, sel, post, openBtn, msg, cap);
    (document.body||document.documentElement).appendChild(el);
  }

  // keyboard shortcuts
  window.addEventListener('keydown', e=>{
    if (e.shiftKey && String(e.key).toLowerCase()==='d'){ armed=true; setMsg('⏳ armed (waiting…)'); }
    if (e.shiftKey && String(e.key).toLowerCase()==='f'){ startRunner(); }
  }, true);

  // ------------------ CAPTURE CORE ------------------
  function looksLikeOffers(js){
    if (!js || typeof js!=='object') return false;
    const s = JSON.stringify(js);
    // heuristics seen in DK Pick6 payloads
    return (
      /pickableId|pickableMarkets|competitionSummary|marketCategory|targetValue/i.test(s) &&
      !/capPercentage|remainingPlayForContestTypes|balance|crown/i.test(s)
    );
  }

  function filename(){ return `pick6_offers_${league}_${ts()}.json` }

  function updateCaptureCount(){ const el=document.getElementById('p6cap'); if (el) el.textContent=`captured=${captures}`; }

  function saveBlob(rawText){
    try {
      if (typeof GM_download==='function') {
        const blob = new Blob([rawText], {type:'application/json'});
        const url = URL.createObjectURL(blob);
        GM_download({url, name: filename(), ontimeout: ()=>{}, saveAs:false});
        setTimeout(()=>URL.revokeObjectURL(url), 2000);
      } else {
        const a=Object.assign(document.createElement('a'),{href:URL.createObjectURL(new Blob([rawText],{type:'application/json'})),download:filename()});
        document.body.appendChild(a); a.click(); a.remove();
      }
    } catch(e) { console.debug('[p6] saveBlob error', e) }
  }

  function postRaw(rawText){
    if (!postURL) return;
    try {
      if (typeof GM_xmlhttpRequest === 'function') {
        GM_xmlhttpRequest({
          method: 'POST', url: postURL,
          headers: {'Content-Type':'application/json','X-League':league},
          data: rawText,
          onload: ()=>setMsg('✅ Saved & POSTed'),
          onerror: ()=>setMsg('⚠️ POST failed (GMX)')
        });
      } else {
        fetch(postURL, {method:'POST', headers:{'Content-Type':'application/json','X-League':league}, body:rawText})
          .then(()=>setMsg('✅ Saved & POSTed'))
          .catch(()=>setMsg('⚠️ POST failed'))
      }
    } catch(e){ setMsg('⚠️ POST exception'); }
  }

  function maybeCaptureFromText(url, text){
    if (!armed) return;
    if (!text || text.length < MIN_BYTES) return;
    try {
      const js = JSON.parse(text);
      if (looksLikeOffers(js)) {
        armed = false; captures++; updateCaptureCount();
        saveBlob(text); postRaw(text);
      }
    } catch { /* not JSON */ }
  }

  // Deep hooks — fetch, XHR, Response
  const _fetch = window.fetch;
  if (typeof _fetch==='function') {
    window.fetch = function(...args){
      return _fetch.apply(this,args).then(res=>{
        try { const c=res.clone(); c.text().then(txt=>maybeCaptureFromText(args[0]?.url||args[0], txt)).catch(()=>{}); } catch{}
        return res;
      });
    }
  }

  const _rText = Response.prototype.text;
  Response.prototype.text = function(){
    return _rText.call(this).then(txt=>{ try{ maybeCaptureFromText('', txt) }catch{} return txt; })
  }
  const _rJson = Response.prototype.json;
  Response.prototype.json = function(){
    return _rJson.call(this).then(obj=>{ try{ if (armed && looksLikeOffers(obj)) { armed=false; captures++; updateCaptureCount(); const raw=JSON.stringify(obj); saveBlob(raw); postRaw(raw); } }catch{} return obj; })
  }
  // XHR (some endpoints still use it)
  const _xhrOpen = XMLHttpRequest.prototype.open;
  const _xhrSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function(method, url){ this._p6url = url; return _xhrOpen.apply(this, arguments); }
  XMLHttpRequest.prototype.send = function(){ this.addEventListener('load', ()=>{ try { maybeCaptureFromText(this._p6url||'', this.responseText||'') } catch{} }); return _xhrSend.apply(this, arguments); }

  // ------------------ CLICKING + SCROLL ------------------
  function qsa(sel, root=document){ return Array.from(root.querySelectorAll(sel)); }
  function byText(tag, text){ text = String(text).toLowerCase(); return qsa(tag).find(el => el.textContent && el.textContent.trim().toLowerCase()===text); }
  function sleep(ms){ return new Promise(r=>setTimeout(r, ms)) }

  function sequenceClick(el){
    // Fire a sequence of pointer/mouse events so React registers the click reliably
    const opts = {bubbles:true, cancelable:true, view:window};
    try {
      el.dispatchEvent(new PointerEvent('pointerdown', opts));
      el.dispatchEvent(new MouseEvent('mouseover',  opts));
      el.dispatchEvent(new MouseEvent('mousedown',  opts));
      el.dispatchEvent(new MouseEvent('mouseup',    opts));
      el.dispatchEvent(new MouseEvent('click',      opts));
    } catch { try { el.click(); } catch {} }
  }

  async function ensureMarketLoaded(){
    // wait until at least a handful of tiles are present
    const deadline = Date.now()+4000;
    while (Date.now()<deadline){
      const tiles = qsa('[data-qa*="card"], [role="button"], article');
      if (tiles.length>5) return; await sleep(120);
    }
  }

  async function scrollGrid(){
    await ensureMarketLoaded();
    for (let i=0; i<SCROLL_STEPS; i++){
      window.scrollBy({top: window.innerHeight*0.9, behavior:'smooth'});
      await sleep(SCROLL_PAUSE_MS);
    }
    window.scrollTo({top:0, behavior:'instant'});
  }

  function cardNodes(){
    // Prefer the tile itself (NOT the More/Less buttons)
    const tiles = qsa('[data-qa*="card"], article, [role="button"][aria-label*="card"]');
    const cards = tiles.filter(el=>/\d+\.\d|Passing Yards|Receiving Yards|Rushing Yards/i.test(el.textContent||''));
    const seen = new Set();
    return cards.filter(el=>{ const k=el.offsetTop+':'+el.offsetLeft; if(seen.has(k)) return false; seen.add(k); return true; });
  }

  async function clickCards(limit){
    const nodes = cardNodes();
    let clicks = 0;
    for (const el of nodes){
      if (limit && clicks>=limit) break;
      sequenceClick(el);
      await sleep(OPEN_WAIT_MS);           // allow any modal/network to fire
      // Close modal if it opened
      const modalClose = document.querySelector('[data-testid*="close" i], [aria-label="Close" i]');
      if (modalClose) sequenceClick(modalClose);
      clicks++;
      await sleep(CLICK_PAUSE_MS);
    }
  }

  // ------------------ MULTI‑TAB QUEUE ------------------
  function getQueue(){ try { return JSON.parse(localStorage.getItem('p6.queue')||'[]') } catch{ return [] } }
  function putQueue(arr){ localStorage.setItem('p6.queue', JSON.stringify(arr)) }
  function claimNext(){ const q = getQueue(); const item = q.shift(); putQueue(q); return item; }

  // ------------------ RUNNER ------------------
  async function startRunner(){
    if (running) return; running=true; setMsg('▶ running');

    // leader builds queue if empty
    if (!getQueue().length){
      const found = MARKET_BUTTONS.map(label=>({label}))
        .filter(x=>byText('button', x.label));
      if (found.length) putQueue(found);
    }

    armed = true; document.querySelector('#p6bar button')?.dispatchEvent(new MouseEvent('click')); armed = true; // ensure state

    const rearmTimer = setInterval(()=>{ if (!armed) armed = true; }, AUTO_REARM_MS);

    while (running){
      const next = claimNext();
      if (!next){ setMsg('✔ markets done'); break; }
      setMsg(`Walking → ${next.label}`);

      const btn = byText('button', next.label);
      if (btn){ sequenceClick(btn); await sleep(800); }

      await scrollGrid();
      await clickCards(MAX_CARDS_PER_MARKET||undefined);
      await sleep(800);
    }

    clearInterval(rearmTimer);
    running=false;
  }
  function stopRunner(){ running=false; setMsg('⏸ stopped'); }

  // ------------------ INIT ------------------
  function init(){ buildBar(); const el=document.getElementById('p6cap'); if (el) el.textContent=`captured=${captures}`; }
  if (document.readyState==='loading') document.addEventListener('DOMContentLoaded', init, {once:true}); else init();
})();

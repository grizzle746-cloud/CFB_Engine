(async function(){
  const $ = (s) => document.querySelector(s);
  const DEF = { postURL: "http://127.0.0.1:8787/pick6", league:"nfl", token:"" };

  async function load(){
    const st = await chrome.storage.local.get(["postURL","league","token"]);
    $("#postURL").value = st.postURL || DEF.postURL;
    $("#league").value  = st.league  || DEF.league;
    $("#token").value   = st.token   || DEF.token;
  }

  async function save(){
    const postURL = $("#postURL").value.trim();
    const league  = $("#league").value;
    const token   = $("#token").value.trim();
    await chrome.storage.local.set({ postURL, league, token });
    const msg = document.getElementById("msg");
    msg.textContent = "Saved.";
    setTimeout(()=> msg.textContent = "", 1200);
  }

  document.getElementById("save").addEventListener("click", save);
  load();
})();

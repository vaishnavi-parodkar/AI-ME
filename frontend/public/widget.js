/* AI Me embeddable widget. Usage: <script src="https://YOUR-FRONTEND/widget.js" defer></script>
   Adds a floating button that opens the chat in an iframe. No cookies, no tracking, no dependencies. */
(function () {
  if (window.__aiMeWidget) return;
  window.__aiMeWidget = true;
  var script = document.currentScript;
  var origin = new URL(script && script.src ? script.src : location.href).origin;
  var label = (script && script.dataset.label) || "Chat with my AI";

  var css = document.createElement("style");
  css.textContent =
    ".aime-btn{position:fixed;right:16px;bottom:16px;z-index:2147483000;padding:12px 18px;border:0;border-radius:999px;background:#4f46e5;color:#fff;font:600 14px system-ui,sans-serif;cursor:pointer;box-shadow:0 4px 14px rgba(0,0,0,.25)}" +
    ".aime-btn:focus-visible{outline:3px solid #fff;outline-offset:2px;box-shadow:0 0 0 5px #4f46e5}" +
    ".aime-frame{position:fixed;right:16px;bottom:68px;z-index:2147483000;width:min(400px,calc(100vw - 32px));height:min(640px,calc(100dvh - 90px));border:1px solid rgba(0,0,0,.2);border-radius:14px;background:#fff;box-shadow:0 10px 40px rgba(0,0,0,.3);display:none}" +
    ".aime-frame.open{display:block}" +
    "@media (max-width:480px){.aime-frame{right:0;bottom:0;width:100vw;height:100dvh;border-radius:0}.aime-btn.open{display:none}}" +
    ".aime-close{position:fixed;right:10px;top:10px;z-index:2147483001;display:none;width:40px;height:40px;border:0;border-radius:50%;background:#111;color:#fff;font-size:20px;cursor:pointer}" +
    "@media (max-width:480px){.aime-close.open{display:block}}";
  document.head.appendChild(css);

  var btn = document.createElement("button");
  btn.className = "aime-btn";
  btn.type = "button";
  btn.textContent = label;
  btn.setAttribute("aria-expanded", "false");
  var close = document.createElement("button");
  close.className = "aime-close";
  close.type = "button";
  close.textContent = "×";
  close.setAttribute("aria-label", "Close chat");
  var frame;

  function toggle(open) {
    if (open && !frame) {
      frame = document.createElement("iframe");
      frame.className = "aime-frame";
      frame.title = label;
      frame.src = origin + "/?embed=1";
      frame.allow = "clipboard-write";
      document.body.appendChild(frame);
    }
    if (!frame) return;
    frame.classList.toggle("open", open);
    btn.classList.toggle("open", open);
    close.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Close" : label;
    if (open) frame.focus();
    else btn.focus();
  }
  btn.addEventListener("click", function () { toggle(!(frame && frame.classList.contains("open"))); });
  close.addEventListener("click", function () { toggle(false); });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && frame && frame.classList.contains("open")) toggle(false);
  });
  document.body.appendChild(btn);
  document.body.appendChild(close);
})();

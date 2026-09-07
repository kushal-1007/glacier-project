/**
 * chat_widget.js - floating chat widget for the glacier dashboard.
 *
 * Drop-in usage: add this one line before </body> in dashboard.html:
 *     <script src="/static/chat_widget.js"></script>
 *
 * That's it. This file builds its own button, chat window, and styling
 * by injecting DOM elements directly, so dashboard.html doesn't need any
 * other changes.
 *
 * IMPORTANT: update CHAT_API_URL below once you deploy the chatbot
 * somewhere other than localhost. Right now it points at the chatbot
 * server running on your machine at port 5001.
 */

(function () {
  const CHAT_API_URL = "http://localhost:5001/chat";
  const SESSION_KEY = "glacier_chat_session_id";

  // Styles
  const style = document.createElement("style");
  style.textContent = `
    #gcw-bubble {
      position: fixed; bottom: 24px; right: 24px; z-index: 9999;
      width: 56px; height: 56px; border-radius: 50%;
      background: #2563eb; color: white; border: none; cursor: pointer;
      box-shadow: 0 4px 14px rgba(0,0,0,0.25);
      font-size: 24px; display: flex; align-items: center; justify-content: center;
      transition: transform 0.15s ease;
    }
    #gcw-bubble:hover { transform: scale(1.06); }

    #gcw-panel {
      position: fixed; bottom: 92px; right: 24px; z-index: 9999;
      width: 340px; max-width: calc(100vw - 48px); height: 460px;
      background: #1e1e24; border-radius: 12px;
      box-shadow: 0 10px 40px rgba(0,0,0,0.4);
      display: none; flex-direction: column; overflow: hidden;
      font-family: -apple-system, Segoe UI, Roboto, sans-serif;
      border: 1px solid #2f2f38;
    }
    #gcw-panel.gcw-open { display: flex; }

    #gcw-header {
      background: #2563eb; color: white; padding: 12px 16px;
      font-weight: 600; font-size: 14px; display: flex;
      justify-content: space-between; align-items: center;
    }
    #gcw-close { cursor: pointer; background: none; border: none; color: white; font-size: 18px; }

    #gcw-messages {
      flex: 1; overflow-y: auto; padding: 12px; display: flex;
      flex-direction: column; gap: 8px;
    }
    .gcw-msg { max-width: 80%; padding: 8px 12px; border-radius: 10px; font-size: 13px; line-height: 1.4; }
    .gcw-msg-user { align-self: flex-end; background: #2563eb; color: white; }
    .gcw-msg-bot { align-self: flex-start; background: #2f2f38; color: #e5e5e5; }
    .gcw-msg-error { align-self: flex-start; background: #4b1f1f; color: #f5b5b5; }
    .gcw-typing { align-self: flex-start; color: #888; font-size: 12px; padding: 4px 12px; }

    #gcw-input-row { display: flex; border-top: 1px solid #2f2f38; padding: 8px; gap: 6px; }
    #gcw-input {
      flex: 1; background: #2f2f38; border: none; border-radius: 6px;
      color: white; padding: 8px 10px; font-size: 13px; outline: none;
    }
    #gcw-send {
      background: #2563eb; color: white; border: none; border-radius: 6px;
      padding: 0 14px; cursor: pointer; font-size: 13px;
    }
    #gcw-send:disabled { opacity: 0.5; cursor: not-allowed; }
  `;
  document.head.appendChild(style);

  // DOM
  const bubble = document.createElement("button");
  bubble.id = "gcw-bubble";
  bubble.innerHTML = "💬";
  bubble.title = "Ask the glacier assistant";

  const panel = document.createElement("div");
  panel.id = "gcw-panel";
  panel.innerHTML = `
    <div id="gcw-header">
      <span>Glacier Assistant</span>
      <button id="gcw-close">&times;</button>
    </div>
    <div id="gcw-messages"></div>
    <div id="gcw-input-row">
      <input id="gcw-input" type="text" placeholder="Ask about the glacier data..." />
      <button id="gcw-send">Send</button>
    </div>
  `;

  document.body.appendChild(bubble);
  document.body.appendChild(panel);

  const messagesEl = panel.querySelector("#gcw-messages");
  const inputEl = panel.querySelector("#gcw-input");
  const sendBtn = panel.querySelector("#gcw-send");
  const closeBtn = panel.querySelector("#gcw-close");

  // Behavior
  bubble.addEventListener("click", () => {
    panel.classList.toggle("gcw-open");
    if (panel.classList.contains("gcw-open")) inputEl.focus();
  });
  closeBtn.addEventListener("click", () => panel.classList.remove("gcw-open"));

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function addMessage(text, cls) {
    const div = document.createElement("div");
    div.className = `gcw-msg ${cls}`;
    // escape first, then turn **bold** into <strong>
    div.innerHTML = escapeHtml(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }
  // function addMessage(text, cls) {
  //   const div = document.createElement("div");
  //   div.className = `gcw-msg ${cls}`;
  //   div.textContent = text;
  //   messagesEl.appendChild(div);
  //   messagesEl.scrollTop = messagesEl.scrollHeight;
  //   return div;
  // }

  function getSessionId() {
    return sessionStorage.getItem(SESSION_KEY);
  }
  function setSessionId(id) {
    sessionStorage.setItem(SESSION_KEY, id);
  }

  async function sendMessage() {
    const text = inputEl.value.trim();
    if (!text) return;

    addMessage(text, "gcw-msg-user");
    inputEl.value = "";
    sendBtn.disabled = true;

    const typingEl = document.createElement("div");
    typingEl.className = "gcw-typing";
    typingEl.textContent = "Thinking...";
    messagesEl.appendChild(typingEl);
    messagesEl.scrollTop = messagesEl.scrollHeight;

    try {
      const resp = await fetch(CHAT_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          session_id: getSessionId(),
        }),
      });

      typingEl.remove();

      if (!resp.ok) {
        addMessage("The assistant is temporarily unavailable. Try again shortly.", "gcw-msg-error");
        return;
      }

      const data = await resp.json();
      setSessionId(data.session_id);
      addMessage(data.reply, "gcw-msg-bot");
    } catch (err) {
      typingEl.remove();
      addMessage("Couldn't reach the assistant — check that the chatbot server is running.", "gcw-msg-error");
    } finally {
      sendBtn.disabled = false;
      inputEl.focus();
    }
  }

  sendBtn.addEventListener("click", sendMessage);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendMessage();
  });

  // Greet on first open only
  let greeted = false;
  bubble.addEventListener("click", () => {
    if (!greeted && panel.classList.contains("gcw-open")) {
      addMessage("Hi! Ask me anything about the glacier dashboard.", "gcw-msg-bot");
      greeted = true;
    }
  });
})();
import { app } from "/scripts/app.js";

const sections = ["Profile", "General", "Chat", "Models", "MCP", "Voice", "Data", "Developer"];
const settingsKey = "comfy.ai-harness.settings";
const chatState = { apiKey: "", model: "", messages: [], pending: false };
const profileState = { avatarUrl: "", voiceUrl: "" };
let brandLabel;

const style = document.createElement("style");
style.textContent = `
.aih-launcher{position:fixed;right:22px;bottom:22px;z-index:10000;border:1px solid #474653;border-radius:12px;padding:11px 16px;background:#201f28;color:#f5f2fb;font:600 13px system-ui;box-shadow:0 8px 30px #0008;cursor:pointer}
.aih-launcher:hover{background:#302d3a;border-color:#8f78ff}
.aih-backdrop{position:fixed;inset:0;z-index:10001;background:#09090dcc;backdrop-filter:blur(8px);display:grid;place-items:center;padding:24px}
.aih-window{width:min(1120px,96vw);height:min(740px,92vh);display:grid;grid-template-columns:230px 1fr;border:1px solid #373640;border-radius:18px;overflow:hidden;background:#15151a;color:#eeeef4;font:14px/1.5 system-ui;box-shadow:0 24px 80px #000a}
.aih-sidebar{display:flex;flex-direction:column;padding:22px 14px;background:#111115;border-right:1px solid #29282f}
.aih-brand{display:flex;align-items:center;gap:11px;padding:2px 9px 24px;font-size:15px;font-weight:700;letter-spacing:.02em}
.aih-mark{display:grid;place-items:center;width:34px;height:34px;border-radius:11px;background:linear-gradient(145deg,#8c68ff,#5540bb);font-size:17px}
.aih-kicker{padding:9px 10px 6px;color:#777681;font-size:10px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.aih-nav{display:grid;gap:4px}
.aih-nav button{display:flex;align-items:center;gap:11px;width:100%;border:0;border-radius:9px;padding:10px;color:#a8a7b0;text-align:left;background:transparent;font:500 13px system-ui;cursor:pointer}
.aih-nav button:hover{background:#222128;color:#f7f5ff}
.aih-nav button[aria-current=true]{color:#fff;background:#2c2937;box-shadow:inset 2px 0 #9c83ff}
.aih-nav-icon{width:18px;color:#a18aff;text-align:center;font-size:15px}
.aih-local{margin-top:auto;border:1px solid #2b2a31;border-radius:10px;padding:11px;color:#898891;font-size:11px}
.aih-main{display:flex;min-width:0;flex-direction:column}
.aih-top{display:flex;align-items:center;justify-content:space-between;padding:18px 24px;border-bottom:1px solid #29282f}
.aih-eyebrow{color:#8d8b98;font-size:11px}
.aih-title{margin:2px 0 0;font-size:19px;font-weight:650}
.aih-close{width:34px;height:34px;border:1px solid #373640;border-radius:9px;background:#1e1d23;color:#c9c7d0;font-size:18px;cursor:pointer}
.aih-close:hover{color:white;border-color:#777}
.aih-content{overflow:auto;padding:28px}
.aih-hero{margin:0 0 22px;border:1px solid #383342;border-radius:14px;padding:23px;background:radial-gradient(ellipse at 82% 10%,#55419a55,transparent 46%),linear-gradient(115deg,#211f2a,#19181e)}
.aih-hero h2{margin:0 0 7px;font-size:21px}
.aih-hero p,.aih-muted{margin:0;color:#a5a3ad}
.aih-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}
.aih-card{min-width:0;border:1px solid #302f37;border-radius:12px;padding:17px;background:#1b1a20}
.aih-card>.aih-control{width:100%;max-width:100%;margin-top:12px}
.aih-card h3{margin:0 0 7px;font-size:13px}
.aih-card p{margin:0;color:#9e9ca7;font-size:12px}
.aih-row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 0;border-bottom:1px solid #302f37}
.aih-row:last-child{border-bottom:0}
.aih-label{font-size:13px}
.aih-control,.aih-select{max-width:48%;border:1px solid #3c3a43;border-radius:8px;padding:8px 10px;background:#222128;color:#e9e7ef;font:12px system-ui}
.aih-window.aih-compact .aih-content{padding:16px}
.aih-window.aih-compact .aih-card{padding:12px}
.aih-window.aih-reduced-motion *, .aih-window.aih-reduced-motion *::before, .aih-window.aih-reduced-motion *::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
.aih-button{border:1px solid #6f5ac1;border-radius:8px;padding:9px 13px;background:#604bb1;color:white;font:600 12px system-ui;cursor:pointer}
.aih-button:hover{background:#7059c9}
.aih-list{display:grid;gap:7px;margin-top:12px}
.aih-list-item{overflow:hidden;border:1px solid #302f37;border-radius:8px;padding:9px 11px;color:#c5c3cc;background:#17161b;font-size:12px;text-overflow:ellipsis;white-space:nowrap}
.aih-status{padding:10px 12px;border-radius:9px;color:#b9b6c1;background:#24232a;font-size:12px}
.aih-status.error{color:#ffb7b7;background:#3a2024}
.aih-chat-controls{display:flex;align-items:center;gap:8px;margin-bottom:12px}
.aih-chat-controls .aih-control,.aih-chat-controls .aih-select{flex:1 1 150px;max-width:none;min-width:0}
.aih-chat-log{display:flex;min-height:220px;max-height:42vh;flex-direction:column;gap:10px;overflow:auto;margin:12px 0;padding:14px;border:1px solid #302f37;border-radius:11px;background:#121216}
.aih-message{max-width:85%;border:1px solid #302f37;border-radius:11px;padding:10px 12px;background:#201f26;color:#e5e3eb;white-space:pre-wrap;overflow-wrap:anywhere}
.aih-message.user{align-self:flex-end;border-color:#514478;background:#2b2638}
.aih-message.assistant{align-self:flex-start}
.aih-empty{display:grid;min-height:180px;place-items:center;text-align:center;color:#8f8d98}
.aih-profile-avatar{display:block;width:112px;height:112px;border:1px solid #474653;border-radius:20px;object-fit:cover;background:#222128}
.aih-profile-input{display:grid;gap:8px;margin-top:12px}
.aih-profile-input label{color:#aaa8b2;font-size:12px}
.aih-profile-input input{max-width:100%}
.aih-chat-form{display:grid;gap:9px}
.aih-chat-prompt{width:100%;min-height:68px;resize:vertical;border:1px solid #3c3a43;border-radius:9px;padding:10px;background:#1a191f;color:#e9e7ef;font:12px/1.5 system-ui}
.aih-chat-input{width:100%;min-height:84px;resize:vertical;border:1px solid #3c3a43;border-radius:9px;padding:12px;background:#1a191f;color:#e9e7ef;font:13px/1.5 system-ui}
.aih-chat-actions{display:flex;align-items:center;justify-content:space-between;gap:10px}
.aih-audio{width:100%;margin-top:14px}
@media(max-width:700px){.aih-backdrop{padding:8px}.aih-window{width:100%;height:100%;grid-template-columns:68px 1fr;border-radius:12px}.aih-sidebar{padding:14px 8px}.aih-brand{justify-content:center;padding:4px 0 18px}.aih-brand-name,.aih-nav-label,.aih-kicker,.aih-local{display:none}.aih-nav button{justify-content:center;padding:11px 4px}.aih-content{padding:17px}.aih-grid{grid-template-columns:1fr}}
`;
document.head.append(style);

function readSettings() {
  try {
    return JSON.parse(localStorage.getItem(settingsKey)) ?? {};
  } catch {
    return {};
  }
}

function saveSettings(settings) {
  localStorage.setItem(settingsKey, JSON.stringify(settings));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function card(title, description) {
  const node = element("section", "aih-card");
  node.append(element("h3", "", title), element("p", "", description));
  return node;
}

async function getJson(path, options = {}) {
  const response = await fetch(path, options);
  const text = await response.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    data = { error: text || "The server returned an invalid response." };
  }
  if (!response.ok) {
    const message = data.error?.message || data.error || `${response.status} ${response.statusText}`;
    throw new Error(message);
  }
  return data;
}

function makeWindow() {
  const backdrop = element("div", "aih-backdrop");
  backdrop.setAttribute("role", "presentation");
  const window = element("div", "aih-window");
  window.setAttribute("role", "dialog");
  window.setAttribute("aria-modal", "true");
  window.setAttribute("aria-label", "Python AI");
  const settings = readSettings();
  window.classList.toggle("aih-compact", Boolean(settings.compact));
  window.classList.toggle("aih-reduced-motion", Boolean(settings.reduceMotion));
  const sidebar = element("aside", "aih-sidebar");
  const brand = element("div", "aih-brand");
  brand.append(element("span", "aih-mark", "✦"));
  brandLabel = element("span", "aih-brand-name", readSettings().profileName || "Python AI");
  brand.append(brandLabel);
  sidebar.append(brand, element("div", "aih-kicker", "Workspace"));

  const nav = element("nav", "aih-nav");
  const iconMap = { Profile: "♡", General: "⚙", Chat: "◌", Models: "⬡", MCP: "⌘", Voice: "♫", Data: "▤", Developer: "</>" };
  const buttons = new Map();
  for (const section of sections) {
    const button = element("button");
    button.type = "button";
    button.append(element("span", "aih-nav-icon", iconMap[section]), element("span", "aih-nav-label", section));
    button.addEventListener("click", () => showSection(section));
    buttons.set(section, button);
    nav.append(button);
  }
  sidebar.append(nav);

  const local = element("div", "aih-local");
  local.append(element("div", "", "●  Local ComfyUI"));
  local.append(element("div", "", "Kali Linux · Windows 11"));
  sidebar.append(local);

  const main = element("main", "aih-main");
  const top = element("header", "aih-top");
  const heading = element("div");
  heading.append(element("div", "aih-eyebrow", "LOCAL AI WORKSPACE"));
  const title = element("h1", "aih-title", "General");
  heading.append(title);
  const close = element("button", "aih-close", "×");
  close.type = "button";
  close.setAttribute("aria-label", "Close Python AI");
  const closeWindow = () => {
    chatState.apiKey = "";
    chatState.messages = [];
    for (const key of ["avatarUrl", "voiceUrl"]) {
      if (profileState[key]) URL.revokeObjectURL(profileState[key]);
      profileState[key] = "";
    }
    backdrop.remove();
  };
  close.addEventListener("click", closeWindow);
  top.append(heading, close);

  const content = element("div", "aih-content");
  main.append(top, content);
  window.append(sidebar, main);
  backdrop.append(window);
  backdrop.addEventListener("click", event => {
    if (event.target === backdrop) closeWindow();
  });
  document.body.append(backdrop);

  function showSection(section) {
    for (const [name, button] of buttons) {
      button.setAttribute("aria-current", String(name === section));
    }
    saveSettings({ ...readSettings(), lastSection: section });
    title.textContent = section;
    content.replaceChildren();
    const render = renderers[section];
    render(content);
  }

  const lastSection = readSettings().lastSection;
  showSection(sections.includes(lastSection) ? lastSection : "General");
  return showSection;
}

const renderers = {
  Profile(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Companion profile"), element("p", "", "Profile photo and voice samples stay in this browser session. They are not uploaded or sent to the model."));
    root.append(hero);

    const grid = element("div", "aih-grid");
    const identity = card("App name", "Shown in the Python AI sidebar.");
    const name = element("input", "aih-control");
    name.type = "text";
    name.value = readSettings().profileName || "";
    name.placeholder = "Choose a name";
    name.setAttribute("aria-label", "App name");
    name.addEventListener("input", () => {
      saveSettings({ ...readSettings(), profileName: name.value });
      brandLabel.textContent = name.value.trim() || "Python AI";
    });
    identity.append(name);

    const photo = card("Photo", "Preview only; the image stays on this device.");
    const avatar = element("img", "aih-profile-avatar");
    avatar.alt = "Companion avatar preview";
    if (profileState.avatarUrl) avatar.src = profileState.avatarUrl;
    const photoInput = element("input", "aih-control");
    photoInput.type = "file";
    photoInput.accept = "image/*";
    photoInput.setAttribute("aria-label", "Choose companion photo");
    photoInput.addEventListener("change", () => {
      if (profileState.avatarUrl) URL.revokeObjectURL(profileState.avatarUrl);
      const file = photoInput.files?.[0];
      profileState.avatarUrl = file ? URL.createObjectURL(file) : "";
      avatar.removeAttribute("src");
      if (profileState.avatarUrl) avatar.src = profileState.avatarUrl;
    });
    photo.append(avatar, photoInput);

    const voice = card("Voice sample", "Preview only. Voice generation needs a local voice engine.");
    const voiceInput = element("input", "aih-control");
    voiceInput.type = "file";
    voiceInput.accept = "audio/*";
    voiceInput.setAttribute("aria-label", "Choose voice sample");
    const voicePlayer = element("audio", "aih-audio");
    voicePlayer.controls = true;
    voicePlayer.hidden = !profileState.voiceUrl;
    if (profileState.voiceUrl) voicePlayer.src = profileState.voiceUrl;
    voiceInput.addEventListener("change", () => {
      if (profileState.voiceUrl) URL.revokeObjectURL(profileState.voiceUrl);
      const file = voiceInput.files?.[0];
      profileState.voiceUrl = file ? URL.createObjectURL(file) : "";
      voicePlayer.hidden = !profileState.voiceUrl;
      voicePlayer.removeAttribute("src");
      if (profileState.voiceUrl) voicePlayer.src = profileState.voiceUrl;
    });
    voice.append(voiceInput, voicePlayer);

    grid.append(identity, photo, voice);
    root.append(grid);
  },
  General(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Your local AI workspace"), element("p", "", "A focused home for chat, models, voice, and tools—running alongside ComfyUI."));
    root.append(hero);
    const grid = element("div", "aih-grid");
    grid.append(card("Private by default", "This interface runs in your ComfyUI browser session. Settings stay in this browser."));
    grid.append(card("Cross-platform", "Use the same local setup on Kali Linux and Windows 11."));
    const options = card("Workspace preferences", "Choose how Python AI opens.");
    const settings = readSettings();
    for (const [label, key, initial] of [["Compact layout", "compact", false], ["Reduce motion", "reduceMotion", false]]) {
      const row = element("label", "aih-row");
      row.append(element("span", "aih-label", label));
      const input = element("input", "aih-control");
      input.type = "checkbox";
      input.checked = settings[key] ?? initial;
      input.addEventListener("change", () => {
        window.classList.toggle(key === "compact" ? "aih-compact" : "aih-reduced-motion", input.checked);
        saveSettings({ ...readSettings(), [key]: input.checked });
      });
      row.append(input);
      options.append(row);
    }
    grid.append(options);
    root.append(grid);
  },
  Chat(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Local LLM chat"), element("p", "", "Chat through your LiteLLM proxy at 127.0.0.1:4000. The proxy key stays in memory and is sent only to this ComfyUI server."));
    root.append(hero);
    root.append(card("Skills and model training", "This calls LiteLLM directly. It does not run Claude Code Skills or fine-tune model weights."));

    const controls = element("div", "aih-chat-controls");
    const apiKey = element("input", "aih-control");
    apiKey.type = "password";
    apiKey.autocomplete = "off";
    apiKey.placeholder = "LiteLLM key (if required)";
    apiKey.setAttribute("aria-label", "LiteLLM proxy key");
    apiKey.value = chatState.apiKey;
    apiKey.addEventListener("input", () => {
      chatState.apiKey = apiKey.value;
    });
    const model = element("select", "aih-select");
    model.setAttribute("aria-label", "LiteLLM model");
    model.append(element("option", "", "Load models"));
    const refresh = element("button", "aih-button", "Load models");
    refresh.type = "button";
    controls.append(apiKey, model, refresh);
    root.append(controls);

    const status = element("div", "aih-status", "Load available models from the local proxy.");
    const log = element("div", "aih-chat-log");
    const systemPrompt = element("textarea", "aih-chat-prompt");
    systemPrompt.setAttribute("aria-label", "Gemma system prompt");
    systemPrompt.placeholder = "Optional Gemma system prompt";
    systemPrompt.value = readSettings().systemPrompt || "";
    systemPrompt.addEventListener("input", () => {
      saveSettings({ ...readSettings(), systemPrompt: systemPrompt.value });
    });
    const input = element("textarea", "aih-chat-input");
    input.setAttribute("aria-label", "Message");
    input.placeholder = "Write a message…";
    const form = element("form", "aih-chat-form");
    const actions = element("div", "aih-chat-actions");
    const clear = element("button", "aih-button", "Clear chat");
    clear.type = "button";
    clear.addEventListener("click", () => {
      chatState.messages = [];
      renderMessages();
    });
    const send = element("button", "aih-button", "Send");
    send.type = "submit";
    actions.append(clear, send);
    form.append(input, actions);
    const promptCard = card("System prompt", "Saved in this browser and sent with each message; it does not train the model.");
    promptCard.append(systemPrompt);

    function renderMessages() {
      log.replaceChildren();
      if (!chatState.messages.length) {
        log.append(element("div", "aih-empty", "Your conversation will stay in this tab."));
        return;
      }
      for (const message of chatState.messages) {
        log.append(element("div", `aih-message ${message.role}`, message.content));
      }
      log.scrollTop = log.scrollHeight;
    }

    async function loadModels() {
      status.className = "aih-status";
      status.textContent = "Connecting to 127.0.0.1:4000…";
      try {
        const result = await getJson("/api/ai_harness/models", {
          headers: chatState.apiKey ? { "X-AI-Harness-Key": chatState.apiKey } : {},
        });
        const models = Array.isArray(result.data) ? result.data.filter(item => typeof item.id === "string") : [];
        if (!models.length) throw new Error("The proxy returned no models.");
        model.replaceChildren(...models.map(item => {
          const option = element("option", "", item.id);
          option.value = item.id;
          return option;
        }));
        if (models.some(item => item.id === chatState.model)) {
          model.value = chatState.model;
        } else {
          chatState.model = model.value;
        }
        status.textContent = `${models.length} model(s) available from the local proxy.`;
      } catch (error) {
        status.className = "aih-status error";
        status.textContent = error.message;
      }
    }

    model.addEventListener("change", () => {
      chatState.model = model.value;
    });
    refresh.addEventListener("click", loadModels);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const content = input.value.trim();
      if (!content || !model.value || chatState.pending) return;

      chatState.messages.push({ role: "user", content });
      input.value = "";
      renderMessages();
      chatState.pending = true;
      send.disabled = true;
      status.className = "aih-status";
      status.textContent = "Waiting for the local model…";
      const messages = [
        ...(systemPrompt.value.trim() ? [{ role: "system", content: systemPrompt.value.trim() }] : []),
        ...chatState.messages,
      ];
      try {
        const result = await getJson("/api/ai_harness/chat/completions", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...(chatState.apiKey ? { "X-AI-Harness-Key": chatState.apiKey } : {}),
          },
          body: JSON.stringify({ model: model.value, messages }),
        });
        const answer = result.choices?.[0]?.message?.content;
        if (typeof answer !== "string") throw new Error("The local model returned no text response.");
        chatState.messages.push({ role: "assistant", content: answer });
        status.textContent = "Connected to the local LiteLLM proxy.";
      } catch (error) {
        status.className = "aih-status error";
        status.textContent = error.message;
      } finally {
        chatState.pending = false;
        send.disabled = false;
        renderMessages();
      }
    });

    root.append(status, log, promptCard, form);
    renderMessages();
    loadModels();
  },
  Models(root) {
    const intro = element("p", "aih-muted", "Browse model folders configured in this ComfyUI instance.");
    const status = element("div", "aih-status", "Loading model folders…");
    const select = element("select", "aih-select");
    select.setAttribute("aria-label", "Model folder");
    const list = element("div", "aih-list");
    root.append(intro, status, select, list);

    async function loadModels() {
      list.replaceChildren();
      status.className = "aih-status";
      status.textContent = "Loading models…";
      try {
        const names = await getJson("/models");
        select.replaceChildren(...names.map(name => {
          const option = element("option", "", name);
          option.value = name;
          return option;
        }));
        const files = await getJson(`/models/${encodeURIComponent(select.value)}`);
        list.replaceChildren(...files.map(file => element("div", "aih-list-item", file)));
        status.textContent = `${files.length} items in ${select.value}`;
      } catch (error) {
        status.className = "aih-status error";
        status.textContent = `Could not load models: ${error.message}`;
      }
    }
    select.addEventListener("change", async () => {
      list.replaceChildren();
      status.className = "aih-status";
      status.textContent = "Loading models…";
      try {
        const files = await getJson(`/models/${encodeURIComponent(select.value)}`);
        list.replaceChildren(...files.map(file => element("div", "aih-list-item", file)));
        status.textContent = `${files.length} items in ${select.value}`;
      } catch (error) {
        status.className = "aih-status error";
        status.textContent = `Could not load models: ${error.message}`;
      }
    });
    loadModels();
  },
  MCP(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "MCP connections"), element("p", "", "MCP is not provided by ComfyUI core. Add your MCP server details when the AI connection is ready, and this section can be wired to it."));
    root.append(hero);
    const status = element("div", "aih-status", "No MCP server is connected.");
    root.append(status);
  },
  Voice(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Voice"), element("p", "", "Choose a local audio sample to preview it in this browser. The file is not uploaded or saved by Python AI."));
    root.append(hero);
    const input = element("input", "aih-control");
    input.type = "file";
    input.accept = "audio/*";
    input.setAttribute("aria-label", "Choose voice sample");
    const status = element("div", "aih-status", "No voice sample selected.");
    const player = element("audio", "aih-audio");
    player.controls = true;
    player.hidden = true;
    let sampleUrl;
    input.addEventListener("change", () => {
      if (sampleUrl) URL.revokeObjectURL(sampleUrl);
      const file = input.files?.[0];
      if (!file) return;
      sampleUrl = URL.createObjectURL(file);
      player.src = sampleUrl;
      player.hidden = false;
      status.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB`;
    });
    root.append(input, status, player);
  },
  Data(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Recent ComfyUI runs"), element("p", "", "History is read from the local ComfyUI server."));
    const status = element("div", "aih-status", "Loading history…");
    const list = element("div", "aih-list");
    root.append(hero, status, list);
    getJson("/history").then(history => {
      const runs = Object.keys(history).reverse().slice(0, 20);
      list.replaceChildren(...runs.map(run => element("div", "aih-list-item", run)));
      status.textContent = `${runs.length} recent runs`;
    }).catch(error => {
      status.className = "aih-status error";
      status.textContent = `Could not load history: ${error.message}`;
    });
  },
  Developer(root) {
    const hero = element("section", "aih-hero");
    hero.append(element("h2", "", "Developer tools"), element("p", "", "Local server diagnostics from this ComfyUI instance."));
    const status = element("div", "aih-status", "Loading system status…");
    const list = element("div", "aih-list");
    const refresh = element("button", "aih-button", "Refresh status");
    refresh.type = "button";
    async function loadStatus() {
      status.className = "aih-status";
      status.textContent = "Loading system status…";
      try {
        const data = await getJson("/system_stats");
        const items = [
          `System: ${data.system?.os || "unknown"} ${data.system?.ram_total ? `· ${(data.system.ram_total / 1024 ** 3).toFixed(1)} GB RAM` : ""}`,
          ...(data.devices || []).map(device => `${device.name}: ${device.type || "device"}`),
        ];
        list.replaceChildren(...items.map(item => element("div", "aih-list-item", item)));
        status.textContent = "Connected to local ComfyUI.";
      } catch (error) {
        status.className = "aih-status error";
        status.textContent = `Could not load diagnostics: ${error.message}`;
      }
    }
    refresh.addEventListener("click", loadStatus);
    root.append(hero, refresh, status, list);
    loadStatus();
  },
};

app.registerExtension({
  name: "comfy.ai-harness-ui",
  async setup() {
    const launcher = element("button", "aih-launcher", "✦  Python AI");
    launcher.type = "button";
    launcher.setAttribute("aria-label", "Open Python AI");
    launcher.addEventListener("click", makeWindow);
    document.body.append(launcher);
  },
});

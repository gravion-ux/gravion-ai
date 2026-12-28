"use strict";

const EXAMPLES = {
  "gravion-chat": ["a brave sailor story", "tell me a cat joke please", "what is a computer"],
  "gravion-support": ["account is locked", "where is my invoice", "my payment is pending what should i do"],
  "gravion-code": ["add two numbers in python", "how do i add numbers in a list", "what is a boolean"],
  "gravion-builder": ["a website for our cafe", "website for a dental clinic with appointments"],
  "gravion-shield": ["account hacked what to do", "what is a vpn"],
  "gravion-agent": ["agent for booking flights", "plan an agent for daily news"],
};

const els = {
  modules: document.getElementById("modules"),
  messages: document.getElementById("messages"),
  prompt: document.getElementById("prompt"),
  run: document.getElementById("run"),
  clear: document.getElementById("clear"),
  status: document.getElementById("status"),
  headModule: document.getElementById("head-module"),
  headModel: document.getElementById("head-model"),
  theme: document.getElementById("theme"),
};

let demo = null;
let models = new Map();
let activeId = null;
let busy = false;

function formatNumber(value) {
  return Number(value).toLocaleString("en-US");
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  els.theme.textContent = theme === "dark" ? "Light" : "Dark";
  try { localStorage.setItem("gravion-theme", theme); } catch (e) { /* private mode */ }
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("gravion-theme"); } catch (e) { /* private mode */ }
  const preferred = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light" : "dark";
  applyTheme(saved === "light" || saved === "dark" ? saved : preferred);
  els.theme.addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

function welcome() {
  const artifact = demo.models.find((m) => m.id === activeId);
  const box = document.createElement("div");
  box.className = "welcome";
  const title = document.createElement("h2");
  title.textContent = "Namaste, main Gravion hoon";
  const sub = document.createElement("p");
  sub.textContent = artifact
    ? artifact.label + " module ready hai. Kuch poochho, ya neeche se ek example chuno — jawab tumhare browser me hi banta hai."
    : "Kuch poochho — jawab tumhare browser me hi banta hai.";
  const chips = document.createElement("div");
  chips.className = "chips";
  for (const example of EXAMPLES[activeId] || []) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = example;
    chip.addEventListener("click", () => send(example));
    chips.appendChild(chip);
  }
  box.append(title, sub, chips);
  els.messages.replaceChildren(box);
}

function addMessage(role, text) {
  const welcomeBox = els.messages.querySelector(".welcome");
  if (welcomeBox) welcomeBox.remove();
  const row = document.createElement("div");
  row.className = "msg " + role;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "You" : "G";
  if (role === "user") avatar.style.fontSize = "10px";
  const body = document.createElement("div");
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  body.appendChild(bubble);
  row.append(avatar, body);
  els.messages.appendChild(row);
  scrollToBottom();
  return { row, body, bubble };
}

function addMeta(body, result, artifact, elapsed) {
  const meta = document.createElement("div");
  meta.className = "meta";
  const pct = Math.round(result.confidence * 100);
  const parts = [
    artifact.label,
    "confidence " + (result.confidence * 100).toFixed(1) + "%",
    result.completion
      ? (result.exact ? "exact trained prompt" : "model match")
      : "below threshold",
    elapsed + " ms in your browser",
  ];
  const label = document.createElement("span");
  label.textContent = parts.join(" · ");
  const bar = document.createElement("span");
  bar.className = "bar";
  bar.setAttribute("aria-hidden", "true");
  const fill = document.createElement("i");
  fill.style.width = pct + "%";
  bar.appendChild(fill);
  meta.append(label, bar);
  if (result.completion) {
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "copy-btn";
    copy.textContent = "Copy";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(result.completion);
        copy.textContent = "Copied";
        setTimeout(() => { copy.textContent = "Copy"; }, 1600);
      } catch (e) {
        copy.textContent = "Copy failed";
      }
    });
    meta.appendChild(copy);
  }
  body.appendChild(meta);
}

function setActive(id) {
  activeId = id;
  for (const button of els.modules.querySelectorAll(".module")) {
    button.setAttribute("aria-pressed", String(button.dataset.id === id));
  }
  const artifact = demo.models.find((m) => m.id === id);
  els.headModule.textContent = "Gravion · " + artifact.label;
  els.headModel.textContent = artifact.id + " · " + formatNumber(artifact.parameter_count) + " params · runs in your browser";
  els.status.textContent = artifact.label + " ready.";
  welcome();
}

function autoGrow() {
  els.prompt.style.height = "auto";
  els.prompt.style.height = Math.min(els.prompt.scrollHeight, 140) + "px";
}

async function send(rawPrompt) {
  const prompt = String(rawPrompt || "").trim();
  if (!prompt || busy || !demo) return;
  busy = true;
  els.run.disabled = true;
  addMessage("user", prompt);
  els.prompt.value = "";
  autoGrow();

  const typing = addMessage("assistant", "");
  typing.bubble.classList.add("typing");
  typing.bubble.setAttribute("aria-label", "Gravion is typing");
  typing.bubble.replaceChildren(
    document.createElement("i"), document.createElement("i"), document.createElement("i")
  );
  els.status.textContent = "Gravion is typing…";

  const artifact = demo.models.find((m) => m.id === activeId);
  const started = performance.now();
  const result = models.get(activeId).predict(prompt, demo.threshold);
  const elapsed = Math.max(1, Math.round(performance.now() - started));
  // Keep the typing indicator visible briefly so the reply does not flash.
  await new Promise((resolve) => setTimeout(resolve, 450));

  typing.bubble.classList.remove("typing");
  typing.bubble.removeAttribute("aria-label");
  if (result.completion) {
    typing.bubble.textContent = result.completion;
  } else {
    typing.bubble.textContent = "Is browser demo model me is sawal ka confident match nahi mila. Example prompts me se ek try karo, ya module ke topic ke saaf shabdo me dobara poochho.";
    typing.bubble.classList.add("fallback");
  }
  addMeta(typing.body, result, artifact, elapsed);
  els.status.textContent = "Answered in your browser in " + elapsed + " ms.";
  busy = false;
  els.run.disabled = false;
  els.prompt.focus();
  scrollToBottom();
}

async function init() {
  initTheme();
  try {
    const response = await fetch("demo-data.json");
    if (!response.ok) throw new Error("demo data failed to load (" + response.status + ")");
    demo = await response.json();
    for (const artifact of demo.models) {
      models.set(artifact.id, new window.GravionInference.GravionBrowserModel(artifact));
      const button = document.createElement("button");
      button.type = "button";
      button.className = "module";
      button.dataset.id = artifact.id;
      button.setAttribute("aria-pressed", "false");
      const title = document.createElement("strong");
      title.textContent = artifact.label;
      const blurb = document.createElement("span");
      blurb.textContent = artifact.blurb;
      button.append(title, blurb);
      button.addEventListener("click", () => setActive(artifact.id));
      els.modules.appendChild(button);
    }
    setActive(demo.models[0].id);
    els.prompt.disabled = false;
    els.run.disabled = false;
    els.run.textContent = "Send";
    els.run.addEventListener("click", () => send(els.prompt.value));
    els.clear.addEventListener("click", () => welcome());
    els.prompt.addEventListener("input", autoGrow);
    els.prompt.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        send(els.prompt.value);
      }
    });
  } catch (error) {
    els.status.textContent = "Demo failed to load: " + error.message;
    els.headModel.textContent = "Demo could not load — please reload the page.";
    const box = document.createElement("div");
    box.className = "welcome";
    const title = document.createElement("h2");
    title.textContent = "Demo load nahi hua";
    const sub = document.createElement("p");
    sub.textContent = "Browser demo apna model data load nahi kar paya. Page reload karke dobara try karo.";
    box.append(title, sub);
    els.messages.replaceChildren(box);
  }
}

init();

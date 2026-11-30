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
  prompt: document.getElementById("prompt"),
  chips: document.getElementById("chips"),
  run: document.getElementById("run"),
  status: document.getElementById("status"),
  answer: document.getElementById("answer"),
  metaModule: document.getElementById("meta-module"),
  metaModel: document.getElementById("meta-model"),
  metaConfidence: document.getElementById("meta-confidence"),
  confidenceBar: document.getElementById("confidence-bar"),
  metaMatch: document.getElementById("meta-match"),
};

let demo = null;
let models = new Map();
let activeId = null;

function formatNumber(value) {
  return Number(value).toLocaleString("en-US");
}

function setActive(id) {
  activeId = id;
  for (const button of els.modules.querySelectorAll(".module")) {
    button.setAttribute("aria-pressed", String(button.dataset.id === id));
  }
  els.chips.replaceChildren();
  for (const example of EXAMPLES[id] || []) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = example;
    chip.addEventListener("click", () => {
      els.prompt.value = example;
      els.prompt.focus();
    });
    els.chips.appendChild(chip);
  }
  const artifact = demo.models.find((m) => m.id === id);
  els.metaModule.textContent = artifact.label;
  els.metaModel.textContent = artifact.id + " · " + formatNumber(artifact.parameter_count) + " params";
  els.status.textContent = artifact.label + " ready.";
}

function runPrompt() {
  const prompt = els.prompt.value.trim();
  if (!prompt) {
    els.status.textContent = "Type a prompt first.";
    els.prompt.focus();
    return;
  }
  const model = models.get(activeId);
  const started = performance.now();
  const result = model.predict(prompt, demo.threshold);
  const elapsed = Math.max(1, Math.round(performance.now() - started));
  if (result.completion) {
    els.answer.textContent = result.completion;
    els.answer.classList.remove("fallback");
    els.metaMatch.textContent = result.exact ? "Exact trained prompt" : "Model match";
  } else {
    els.answer.textContent = "No confident match in this browser demo model. Try one of the example prompts, or rephrase with clearer words from the module's topic.";
    els.answer.classList.add("fallback");
    els.metaMatch.textContent = "Below threshold";
  }
  els.metaConfidence.textContent = (result.confidence * 100).toFixed(1) + "%";
  els.confidenceBar.style.width = Math.round(result.confidence * 100) + "%";
  els.status.textContent = "Answered in your browser in " + elapsed + " ms.";
}

async function init() {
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
    els.prompt.value = EXAMPLES[demo.models[0].id][0];
    els.run.disabled = false;
    els.run.textContent = "Run Gravion";
    els.run.addEventListener("click", runPrompt);
    els.prompt.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") runPrompt();
    });
    runPrompt();
  } catch (error) {
    els.status.textContent = "Demo failed to load: " + error.message;
    els.answer.textContent = "The browser demo could not load its model data. Please reload the page.";
    els.answer.classList.add("fallback");
  }
}

init();

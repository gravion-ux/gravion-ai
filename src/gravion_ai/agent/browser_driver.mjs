// Clean-room computer-use driver: drives a headless Chromium over the
// DevTools protocol. JSON lines in on stdin, JSON lines out on stdout.
// Commands: open{url} elements{} click{selector|text} type{selector,text}
//           screenshot{path} text{} close{}
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, existsSync, readdirSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { join } from "node:path";
import readline from "node:readline";

function findChrome() {
  const cache = join(homedir(), ".cache", "ms-playwright");
  const candidates = [];
  try {
    for (const dir of readdirSync(cache)) candidates.push(dir);
  } catch {}
  // sorted newest first; prefer full chrome over headless shell
  const sorted = candidates.sort().reverse();
  for (const d of sorted) {
    const p = join(cache, d, "chrome-linux64", "chrome");
    if (existsSync(p)) return p;
  }
  for (const d of sorted) {
    const p = join(cache, d, "chrome-headless-shell-linux64", "chrome-headless-shell");
    if (existsSync(p)) return p;
  }
  return "chromium";
}

const userDataDir = mkdtempSync(join(tmpdir(), "gravion-agent-chrome-"));
const chrome = spawn(findChrome(), [
  "--headless=new", "--disable-gpu", "--no-sandbox",
  "--remote-debugging-port=0", `--user-data-dir=${userDataDir}`,
  "--window-size=1280,800", "about:blank",
], { stdio: "ignore" });

async function wsUrl() {
  const portFile = join(userDataDir, "DevToolsActivePort");
  for (let i = 0; i < 100; i++) {
    if (existsSync(portFile)) {
      const port = readFileSync(portFile, "utf8").split("\n")[0].trim();
      const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = targets.find((t) => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error("chrome devtools port nahi mila");
}

let msgId = 0;
const pending = new Map();
const ws = new WebSocket(await wsUrl());
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { res, rej } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
  }
};
const cdp = (method, params = {}) => new Promise((res, rej) => {
  const id = ++msgId;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params }));
});
await cdp("Page.enable");
await cdp("Runtime.enable");

async function evaluate(expression) {
  const r = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text || "page JS error");
  return r.result.value;
}

const ELEMENTS_JS = `(() => {
  const els = [...document.querySelectorAll('a,button,input,textarea,select,[role=button]')];
  return els.slice(0, 60).map((el, i) => {
    const r = el.getBoundingClientRect();
    return { index: i, tag: el.tagName.toLowerCase(), type: el.type || '',
      id: el.id || '', text: (el.innerText || el.value || el.placeholder || '').trim().slice(0, 60),
      x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height / 2),
      visible: r.width > 0 && r.height > 0 };
  });
})()`;

async function handle(cmd, args) {
  if (cmd === "open") {
    await cdp("Page.navigate", { url: args.url });
    for (let i = 0; i < 50; i++) {
      if (await evaluate("document.readyState") === "complete") break;
      await new Promise((r) => setTimeout(r, 200));
    }
    return { title: await evaluate("document.title"), url: await evaluate("location.href") };
  }
  if (cmd === "elements") return evaluate(ELEMENTS_JS);
  if (cmd === "text") return evaluate("document.body ? document.body.innerText.slice(0,4000) : ''");
  if (cmd === "click") {
    const point = await evaluate(`(() => {
      const els = [...document.querySelectorAll('a,button,input,textarea,select,[role=button]')];
      let el = ${JSON.stringify(args.selector || "")} ? document.querySelector(${JSON.stringify(args.selector || "")})
        : els.find(e => (e.innerText || e.value || '').trim().toLowerCase().includes(${JSON.stringify((args.text || "").toLowerCase())}));
      if (!el) return null;
      el.scrollIntoView({block:'center'});
      const r = el.getBoundingClientRect();
      return { x: r.x + r.width/2, y: r.y + r.height/2,
               label: (el.innerText || el.value || el.id || el.tagName).trim().slice(0,60) };
    })()`);
    if (!point) throw new Error("element nahi mila");
    for (const type of ["mousePressed", "mouseReleased"])
      await cdp("Input.dispatchMouseEvent", { type, x: point.x, y: point.y, button: "left", clickCount: 1 });
    await new Promise((r) => setTimeout(r, 400));
    return { clicked: point.label, x: Math.round(point.x), y: Math.round(point.y),
             url: await evaluate("location.href") };
  }
  if (cmd === "type") {
    const ok = await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(args.selector)});
      if (!el) return false; el.focus(); return true; })()`);
    if (!ok) throw new Error("input element nahi mila");
    await cdp("Input.insertText", { text: args.text });
    return { typed: args.text.length, value: await evaluate(
      `document.querySelector(${JSON.stringify(args.selector)}).value`) };
  }
  if (cmd === "screenshot") {
    const shot = await cdp("Page.captureScreenshot", { format: "png" });
    writeFileSync(args.path, Buffer.from(shot.data, "base64"));
    return { path: args.path, bytes: Buffer.from(shot.data, "base64").length };
  }
  if (cmd === "summary") {
    return evaluate(`(() => ({
      title: document.title, url: location.href,
      text: (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 2000),
      links: [...document.querySelectorAll('a[href]')].slice(0, 30).map(a => ({
        text: (a.innerText || '').trim().slice(0, 60), href: a.href })),
    }))()`);
  }
  if (cmd === "follow") {
    const href = await evaluate(`(() => {
      const a = [...document.querySelectorAll('a[href]')].find(e =>
        (e.innerText || '').trim().toLowerCase().includes(${JSON.stringify((args.text || "").toLowerCase())}));
      return a ? a.href : null;
    })()`);
    if (!href) throw new Error("link nahi mila");
    await cdp("Page.navigate", { url: href });
    for (let i = 0; i < 50; i++) {
      if (await evaluate("document.readyState") === "complete") break;
      await new Promise((r) => setTimeout(r, 200));
    }
    return { title: await evaluate("document.title"), url: await evaluate("location.href") };
  }
  if (cmd === "fill") {
    const filled = [];
    for (const [selector, value] of Object.entries(args.fields || {})) {
      const ok = await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(selector)});
        if (!el) return false; el.focus(); el.value = ''; return true; })()`);
      if (!ok) throw new Error(`field nahi mila: ${selector}`);
      await cdp("Input.insertText", { text: String(value) });
      filled.push(selector);
    }
    if (args.submit) {
      const point = await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(args.submit)});
        if (!el) return null; el.scrollIntoView({block:'center'});
        const r = el.getBoundingClientRect();
        return { x: r.x + r.width/2, y: r.y + r.height/2 }; })()`);
      if (!point) throw new Error("submit button nahi mila");
      for (const type of ["mousePressed", "mouseReleased"])
        await cdp("Input.dispatchMouseEvent", { type, x: point.x, y: point.y, button: "left", clickCount: 1 });
      await new Promise((r) => setTimeout(r, 500));
    }
    return { filled, url: await evaluate("location.href") };
  }
  if (cmd === "close") { chrome.kill(); process.exit(0); }
  throw new Error(`unknown command ${cmd}`);
}

const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, cmd, args } = JSON.parse(line);
  try {
    console.log(JSON.stringify({ id, ok: true, result: await handle(cmd, args || {}) }));
  } catch (e) {
    console.log(JSON.stringify({ id, ok: false, error: String(e.message || e) }));
  }
}

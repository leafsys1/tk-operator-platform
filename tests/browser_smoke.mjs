import { spawn } from "node:child_process";
import { mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, base, outputDir, mode] = process.argv.slice(2);
await mkdir(outputDir, {recursive: true});
const profile = await mkdtemp(outputDir + "/profile-");
const browser = spawn(chrome, ["--no-sandbox", "--disable-gpu", "--no-proxy-server",
  "--remote-debugging-port=29220", "--window-size=1280,840", "--user-data-dir=" + profile, "about:blank"],
  {stdio: ["ignore", "ignore", "ignore"]});
let ws;
async function until(check, timeout = 16_000) {
  for (const start = Date.now(); Date.now() < start + timeout;) {
    try { const result = await check(); if (result) return result; } catch {}
    await delay(150);
  }
  throw new Error("浏览器等待条件超时");
}
try {
  const page = await until(async () => (await (await fetch("http://127.0.0.1:29220/json/list")).json())
    .find(target => target.type === "page"));
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, {once: true});
    ws.addEventListener("error", reject, {once: true});
  });
  const active = new Map();
  const failures = [];
  let id = 0;
  ws.addEventListener("message", event => {
    const msg = JSON.parse(event.data);
    if (msg.id) {
      const {resolve, reject} = active.get(msg.id);
      active.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    }
    if (msg.method === "Runtime.exceptionThrown") failures.push(msg.params.exceptionDetails.text);
  });
  function call(method, params = {}) {
    const message = ++id;
    return new Promise((resolve, reject) => {
      active.set(message, {resolve, reject});
      ws.send(JSON.stringify({id: message, method, params}));
    });
  }
  async function evalJS(expression) {
    const result = await call("Runtime.evaluate", {expression, returnByValue: true, awaitPromise: true});
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.text);
    return result.result.value;
  }
  async function screenshot(name) {
    const result = await call("Page.captureScreenshot", {format: "png"});
    await writeFile(outputDir + "/" + name + ".png", Buffer.from(result.data, "base64"));
  }
  await call("Page.enable");
  await call("Runtime.enable");
  await call("Page.navigate", {url: base});
  if (mode === "legacy") {
    await until(() => evalJS("document.querySelector('#panel-model')?.contentDocument?.body?.textContent?.includes('模型')"));
    await evalJS("document.getElementById('tab-operator').click()");
    await until(() => evalJS("document.querySelector('#panel-operator')?.contentDocument?.querySelector('#root')?.children.length"));
    console.log("CHROMIUM_EXISTING_MODEL_AND_OPERATOR_RENDERED");
    await screenshot("https-operator");
  } else {
    await until(() => evalJS("document.querySelector('#login')?.hidden === false"));
    let password = "";
    for await (const chunk of process.stdin) password += chunk;
    await evalJS("document.querySelector('[name=name]').value='admin'; document.querySelector('[name=password]').value="
      + JSON.stringify(password.trim()) + "; document.querySelector('#login-form').requestSubmit(); true");
    await until(() => evalJS("document.querySelector('#view h1')?.textContent === '模型适配'"));
    await screenshot("model");
    await evalJS("document.querySelector('[data-view=operator]').click()");
    await until(() => evalJS("document.querySelector('#view h1')?.textContent === '算子开发调优'"));
    await screenshot("operator");
    await evalJS("document.querySelector('[data-view=license]').click()");
    await until(() => evalJS("document.querySelector('#view h1')?.textContent === 'License'"));
    console.log("CHROMIUM_LOGIN_AND_BOTH_TOOL_PAGES_AND_LICENSE_RENDERED");
  }
  if (failures.length) throw new Error(failures.join(", "));
} finally {
  ws?.close();
  browser.kill();
}

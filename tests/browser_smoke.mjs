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
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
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
  } else if (mode === "legacy-pending") {
    await until(() => evalJS("document.querySelector('#setup')?.hidden === false && document.querySelector('#setup-credential-label')?.textContent === '原初始密码'"));
    await evalJS("document.querySelector('#setup-other-login').click(); true");
    await until(() => evalJS("document.querySelector('#login')?.hidden === false"));
    await evalJS("document.querySelector('#login-back-setup').click(); true");
    await until(() => evalJS("document.querySelector('#setup')?.hidden === false"));
    await screenshot("legacy-setup");
    console.log("CHROMIUM_EXISTING_ADMIN_FIRST_PASSWORD_SETUP_VISIBLE");
  } else {
    let input = "";
    for await (const chunk of process.stdin) input += chunk;
    if (mode === "setup" || mode === "legacy-setup") {
      const {token, password} = JSON.parse(input);
      await until(() => evalJS("document.querySelector('#setup')?.hidden === false"));
      if (mode === "legacy-setup") {
        if (!await evalJS("document.querySelector('#setup-credential-label')?.textContent === '原初始密码'")) {
          throw new Error("旧版初始密码迁移页面未显示");
        }
      }
      await screenshot("setup");
      await evalJS(`
        document.querySelector('#setup-form [name=token]').value = ${JSON.stringify(token)};
        document.querySelector('#setup-form [name=password]').value = ${JSON.stringify(password)};
        document.querySelector('#setup-form [name=confirm]').value = ${JSON.stringify(password)};
        document.querySelector('#setup-form').requestSubmit(); true
      `);
    } else {
      await until(() => evalJS("document.querySelector('#login')?.hidden === false"));
      await evalJS("document.querySelector('#login-form [name=name]').value='admin'; "
        + "document.querySelector('#login-form [name=password]').value="
        + JSON.stringify(input.trim()) + "; document.querySelector('#login-form').requestSubmit(); true");
    }
    const modelDoc = "document.querySelector('[data-module=model]')?.shadowRoot";
    const operatorDoc = "document.querySelector('[data-module=operator]')?.shadowRoot";
    async function chooseWorkspace(tool) {
      await evalJS(`(() => {
        const switcher = document.getElementById('workspace-tool');
        if (switcher.value === "${tool}") return;
        switcher.value = "${tool}";
        switcher.dispatchEvent(new Event('change', { bubbles: true }));
      })()`);
    }
    async function go(tool, section) {
      if (["model","operator"].includes(tool)) await chooseWorkspace(tool);
      await evalJS(`document.querySelector('#nav button[data-view="${tool}"][data-section="${section}"]').click(); true`);
    }
    async function modelPage(route, page) {
      await until(() => evalJS(`(() => {
        const host = document.querySelector('[data-module=model]');
        const panels = host?.shadowRoot.querySelectorAll('main > [data-model-page]');
        return location.hash === '#model/${route}' && !document.querySelector('#product-views').hidden &&
          !host.hidden && panels?.length === 1 && panels[0].dataset.modelPage === '${page}' &&
          panels[0].getBoundingClientRect().height > 0 &&
          document.querySelector('#nav button[aria-current="page"]').dataset.section === '${route}' &&
          document.querySelector('.workspace-content').scrollTop === 0;
      })()`));
    }
    await modelPage("overview","overview");
    if (!await evalJS("document.querySelector('#workspace-tool').value === 'model' && !document.querySelector('#nav [data-view=operator]')")) {
      throw Error("模型工作台导航混入算子入口");
    }
    await until(() => evalJS(`!!${modelDoc}.querySelector('#pipeline-list .pipe-step')`));
    if (await evalJS(`!!${modelDoc}.querySelector('#migration-form,#task-rows,#catalog-search,#deliv-search')`)) throw Error("总览混入其他页面");
    if (!await evalJS(`(() => {
      const cards = ${modelDoc}.querySelector('.cards').getBoundingClientRect();
      const nav = document.querySelector('#nav button:last-child').getBoundingClientRect();
      return cards.top <= 85 && cards.height <= 125 && nav.bottom <= innerHeight &&
        document.querySelector('.topbar').getBoundingClientRect().height <= 52 &&
        !${modelDoc}.querySelector('#overview').getClientRects().length;
    })()`)) throw Error("桌面首屏工作区密度超出预期");
    await screenshot("model");
    await evalJS(`document.querySelector('#page-actions button.primary').click(); true`);
    await until(() => evalJS("location.hash === '#model/create' && !!document.querySelector('#view .task-composer')"));
    await go("model","tasks");
    await modelPage("tasks","tasks");
    await until(() => evalJS(`!!${modelDoc}.querySelector('#task-rows [data-open]')`));
    if (await evalJS(`!!${modelDoc}.querySelector('#log-deliver,#pipeline-list,#catalog-search,#deliv-search')`)) throw Error("迁移看板混入其他页面");
    if (mode === "board-acceptance") {
      await call("Emulation.setDeviceMetricsOverride",{width:1440,height:765,deviceScaleFactor:2,mobile:false});
      const aligned = await evalJS(`(() => {
        const sidebar = document.querySelector('#sidebar').getBoundingClientRect();
        const path = document.querySelector('.topbar').getBoundingClientRect();
        const filters = ${modelDoc}.querySelector('#tasks > .toolbar').getBoundingClientRect();
        const card = ${modelDoc}.querySelector('#tasks > .panel').getBoundingClientRect();
        return sidebar.top === 0 && sidebar.bottom === innerHeight && Math.abs(sidebar.right-path.left)<2 &&
          filters.bottom <= card.top && !!${modelDoc}.querySelector('.board-card-heading h2');
      })()`);
      if (!aligned) throw Error("侧栏边界或筛选区与表格卡片布局异常");
      await evalJS(`const q=${modelDoc}.getElementById('task-query');q.value='a12ba12b';q.dispatchEvent(new Event('input'));true`);
      await until(()=>evalJS(`${modelDoc}.querySelectorAll('#task-rows [data-job]').length===1`));
      await evalJS("q.value='';q.dispatchEvent(new Event('input'));true");
      const row = `${modelDoc}.querySelector('[data-job="dsh-${"a12b".repeat(8)}"]')`;
      await until(()=>evalJS(`!!${row}`));
      const compact = await evalJS(`(() => {
        const r = ${row}, title = r.querySelector('.board-name'), header = r.closest('table').querySelector('th');
        const titleLeft = title.getBoundingClientRect().left, labelLeft = header.getBoundingClientRect().left + parseFloat(getComputedStyle(header).paddingLeft);
        return title.textContent === '未登记模型' && !r.textContent.includes('表格验收长指令') &&
          r.textContent.includes('执行记录不完整') && r.getBoundingClientRect().height < 72 && Math.abs(titleLeft-labelLeft) < 2;
      })()`);
      if (!compact) throw Error("迁移看板长指令、行高或列对齐回归");
      await screenshot("model-board");
      await evalJS(`${row}.querySelector('.board-name').click();true`);
      await until(()=>evalJS("document.querySelector('dialog[open] .event-text')?.textContent === '表格验收长指令。'+'在分配的设备运行验证脚本并记录结果。'.repeat(35)"));
      await evalJS("document.querySelector('dialog[open]').close();true");
      await go("model","tasks");
      await modelPage("tasks","tasks");
    } else await screenshot("model-board");
    await evalJS(`${modelDoc}.querySelector('#task-tabs [data-filter=success]').click();true`);
    await go("model","corpus");
    await modelPage("corpus","corpus");
    await until(() => evalJS(`!!${modelDoc}.querySelector('#catalog-rows tr')`));
    await until(() => evalJS(`!!${modelDoc}.querySelector('#catalog-rows .model-cell strong')`));
    const readable = await evalJS(`(() => {
      const r = ${modelDoc};
      const size = el => parseFloat(getComputedStyle(el).fontSize);
      return size(r.querySelector('.model-cell strong')) >= 16 &&
        size(r.querySelector('.model-cell small')) >= 13 &&
        size(r.querySelector('.category-badge')) >= 13 &&
        size(r.querySelector('.catalog-search input')) >= 15 &&
        size(document.querySelector('#nav button')) >= 16;
    })()`);
    if (!readable) throw Error("语料库或导航出现小字号回归");
    await screenshot("model-corpus");
    await evalJS("document.querySelector('.workspace-content').scrollTop=10000");
    await go("model","deliveries");
    await modelPage("deliveries","deliverables");
    await until(() => evalJS(`!!${modelDoc}.querySelector('#deliv-rows tr')`));
    await screenshot("deliverables");
    await evalJS("history.back(); true");
    await modelPage("corpus","corpus");
    await evalJS("history.forward(); true");
    await modelPage("deliveries","deliverables");
    await call("Page.reload",{ignoreCache:true});
    await modelPage("deliveries","deliverables");
    await go("model","tasks");
    await modelPage("tasks","tasks");
    await evalJS(`${modelDoc}.querySelector('#task-tabs [data-filter=success]').click();true`);
    await go("model","corpus");
    await go("model","tasks");
    await modelPage("tasks","tasks");
    if (!await evalJS(`!!${modelDoc}.querySelector('[data-filter=success].active')`)) throw Error("返回迁移看板时筛选状态丢失");
    await go("model","records");
    await until(() => evalJS("document.querySelector('#product-views').hidden && document.querySelector('#path-page').textContent==='执行记录' && !!document.querySelector('#view input[type=search]')"));
    for (const [route, heading] of [["tests","测试管理"],["cases","案例库"],["stages","阶段看板"]]) {
      await go("operator",route);
      await until(() => evalJS(`${operatorDoc}?.querySelector('main h1')?.textContent.trim()==='${heading}' && document.querySelector('[data-module=model]').hidden`));
    }
    await go("operator","stages");
    await until(() => evalJS(`${operatorDoc}?.querySelector('main h1')?.textContent.includes('阶段看板')`));
    await until(() => evalJS(`!!${operatorDoc}?.querySelector('main section h2')`));
    if (!await evalJS(`getComputedStyle(${operatorDoc}.host).getPropertyValue('--accent').trim() === '#6557d2'`)) {
      throw Error("算子工作台强调色不一致");
    }
    if (await evalJS(`!!${operatorDoc}.querySelector('main > header').getClientRects().length`)) throw Error("算子工作台重复显示页标题");
    await screenshot("operator");
    await go("hosts","overview");
    await until(() => evalJS("document.querySelector('#path-page').textContent === '算力资源池' && !!document.querySelector('#view .resource-summary')"));
    if (!await evalJS("getComputedStyle(document.querySelector('#page-actions button.primary')).backgroundColor === 'rgb(101, 87, 210)'")) {
      throw Error("资源池主操作未使用品牌色");
    }
    await screenshot("hosts");
    await evalJS("[...document.querySelectorAll('#page-actions button')].find(b=>b.textContent==='登记算力').click();true");
    await until(() => evalJS("!!document.querySelector('dialog[open] [name=host-name]')"));
    if (await evalJS("document.querySelector('dialog[open]').textContent.includes('目标机 Docker 镜像')")) throw Error("登记表仍要求填镜像");
    await evalJS("document.querySelector('dialog[open]').close();true");
    for (const tool of ["model","operator"]) {
      await go(tool,"create");
      await until(() => evalJS("document.querySelector('#view .compute-section > p')?.textContent.includes('共享授权')"));
      if (!await evalJS("document.querySelector('#view .task-composer button[type=submit]').disabled")) throw Error("空任务可提交");
      if (mode === "composer-zero" && !await evalJS("document.querySelector('#view .device-chip input:disabled') && !document.querySelector('#view .device-chip input:enabled')")) throw Error("零授权选卡状态不正确");
      if (mode === "composer-acceptance") {
        const selected = await evalJS(`(function(){
          const form = document.querySelector('#view .task-composer');
          form.elements.subject.value = "compose-smoke-${tool}";
          form.elements.task.value = "验证所选机器和卡号正确传递";
          form.elements.task.dispatchEvent(new Event("input",{bubbles:true}));
          for (const host of form.querySelectorAll(".device-group")) host.querySelector("input:enabled")?.click();
          return !form.querySelector("[type=submit]").disabled && form.querySelectorAll(":checked").length === 2;
        })()`);
        if (!selected) throw Error("双机选卡失败 " + tool);
        await screenshot("create-" + tool);
        await evalJS("document.querySelector('#view .task-composer').requestSubmit();true");
        await until(() => evalJS("location.hash.endsWith('/records') && !!document.querySelector('#view dialog[open] pre')"));
        const correct = await evalJS(`fetch('/control/api/jobs?tool=${tool}').then(r=>r.json()).then(j=>j.some(x=>x.task.startsWith('compose-smoke-${tool}') && x.nodes.length===2 && x.nodes.every(n=>n.cards.length===1)))`);
        if (!correct) throw Error("下发记录与选择不一致");
        await evalJS("document.querySelector('#view dialog[open]').close();true");
      } else await screenshot("create-" + tool);
    }
    await go("operator","overview");
    await until(() => evalJS(`${operatorDoc}?.querySelector('main h1')?.textContent.trim() === '算子任务'`));
    if (!await evalJS("document.querySelector('#workspace-tool').value === 'operator' && !document.querySelector('#nav [data-view=model]')")) {
      throw Error("算子工作台导航混入模型入口");
    }
    await screenshot("operator-list");
    await evalJS(`${operatorDoc}.querySelector('.operator-filters .btn-primary').click();true`);
    await until(() => evalJS("location.hash === '#operator/create' && !!document.querySelector('#view .device-list')"));
    await go("usage","overview");
    await until(() => evalJS("document.querySelector('#view')?.textContent.includes('历史任务调用') && document.querySelector('#view')?.textContent.includes('历史交付报告')"));
    await screenshot("usage");
    await evalJS("document.querySelector('#page-actions button').click();true");
    await until(() => evalJS("!!document.querySelector('#view .resource-summary')"));
    await go("users","overview");
    await until(() => evalJS("document.querySelector('#view').textContent.includes('创建账号')"));
    await chooseWorkspace("model");
    await modelPage("overview","overview");
    await evalJS("history.back(); true");
    await until(() => evalJS("location.hash === '#users' && document.querySelector('#workspace-tool')?.value === 'operator' && !document.querySelector('#nav [data-view=model]')"));
    await call("Page.reload", {ignoreCache:true});
    await until(() => evalJS("document.querySelector('#view').textContent.includes('创建账号') && document.querySelector('#workspace-tool')?.value === 'operator'"));
    await go("providers","overview");
    await until(() => evalJS("document.querySelector('#path-page').textContent === '模型供应商' && !!document.querySelector('#view [name=url]')"));
    await go("license","overview");
    await until(() => evalJS("document.querySelector('#path-page').textContent === 'License 授权' && !!document.querySelector('#view input[type=file]')"));
    if (await evalJS("document.querySelectorAll('iframe').length")) throw Error("页面存在嵌套前端");
    await call("Emulation.setDeviceMetricsOverride",{width:390,height:844,deviceScaleFactor:1,mobile:false});
    await until(() => evalJS("document.querySelector('#nav-toggle').getBoundingClientRect().height >= 44"));
    await go("model","create");
    await until(() => evalJS("!!document.querySelector('#view .task-composer')"));
    await go("model","tasks");
    await modelPage("tasks","tasks");
    for (const [route, page] of [["corpus","corpus"],["deliveries","deliverables"],["tasks","tasks"]]) {
      await evalJS("document.querySelector('#nav-toggle').click();true");
      await go("model",route);
      await modelPage(route,page);
      if (!await evalJS("document.documentElement.scrollWidth<=innerWidth && document.querySelector('.workspace-content').scrollWidth <= document.querySelector('.workspace-content').clientWidth+1")) throw Error("小屏页面溢出 " + route);
    }
    await screenshot("narrow");
    await evalJS("document.querySelector('#nav-toggle').click();true");
    await go("hosts","overview");
    await until(() => evalJS("!document.querySelector('#workspace').hasAttribute('data-nav-open') && document.querySelector('#path-page').textContent === '算力资源池' && !!document.querySelector('#view .resource-summary')"));
    for (const width of [375, 768, 1024, 1440]) {
      await call("Emulation.setDeviceMetricsOverride",{width,height:850,deviceScaleFactor:1,mobile:false});
      if (!await evalJS("document.documentElement.scrollWidth <= window.innerWidth")) throw Error("页面横向溢出 " + width);
    }
    await evalJS("document.querySelector('#logout').click(); true");
    await until(() => evalJS("document.querySelector('#login')?.hidden === false"));
    console.log(mode === "legacy-setup" ? "CHROMIUM_LEGACY_PASSWORD_REPLACED_AND_WORKSPACES_OK" :
      mode === "setup" ? "CHROMIUM_SETUP_RESTORED_WORKSPACES_AND_DSH_BRIDGE_OK" :
      "CHROMIUM_LOGIN_RESTORED_WORKSPACES_AND_DSH_BRIDGE_OK");
  }
  if (failures.length) throw new Error(failures.join(", "));
} finally {
  ws?.close();
  browser.kill();
}

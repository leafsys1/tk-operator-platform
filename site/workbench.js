"use strict";

const byId = id => document.getElementById(id);
const view = byId("view");
const tools = {model: "模型适配", operator: "算子开发调优"};
const labels = {
  queued: "排队中", running: "执行中", cancelling: "正在取消", cancelled: "已取消",
  succeeded: "执行结束", failed: "失败", incomplete: "部分节点缺少执行记录", "cleanup-required": "待清理",
};
let account;
let screen = "model";
let cycle = 0;
let monitor;
let focusedJob;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function button(text, handler, className) {
  const element = node("button", text, className);
  element.type = "button";
  element.addEventListener("click", handler);
  return element;
}

function field(label, name, options = {}) {
  const wrapper = node("label", label);
  const input = node(options.multiline ? "textarea" : options.choices ? "select" : "input");
  input.name = name;
  if (options.type) input.type = options.type;
  if (options.placeholder) input.placeholder = options.placeholder;
  if (options.required) input.required = true;
  if (options.multiline) input.rows = options.multiline;
  if (options.choices) for (const [key, text] of Object.entries(options.choices)) {
    const option = node("option", text);
    option.value = key;
    input.append(option);
  }
  if (options.value !== undefined) input.value = options.value;
  wrapper.append(input);
  return wrapper;
}

function panel(title) {
  const element = node("section", undefined, "panel");
  element.append(node("h2", title));
  return element;
}

function status(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle("error", error);
}

function fields(...elements) {
  const grid = node("div", undefined, "fields");
  grid.append(...elements);
  return grid;
}

function formSubmit(form, title, operation) {
  const submit = node("button", title, "primary");
  const feedback = node("p", "", "status");
  feedback.setAttribute("role", "status");
  form.append(submit, feedback);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    submit.disabled = true;
    status(feedback, "处理中…");
    try {
      await operation(Object.fromEntries(new FormData(form)), feedback);
    } catch (error) {
      status(feedback, error.message, true);
    } finally {
      submit.disabled = false;
    }
  });
  return feedback;
}

async function api(path, method = "GET", body) {
  const result = await fetch("/control/api/" + path, {
    method,
    headers: body === undefined ? {} : {"Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  if (result.status === 204) return null;
  let payload;
  try { payload = await result.json(); }
  catch { throw new Error("服务返回 HTTP " + result.status); }
  if (!result.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "操作失败");
  return payload;
}

function loginView() {
  clearInterval(monitor);
  byId("login").hidden = false;
  byId("workspace").hidden = true;
  byId("account").hidden = true;
  view.replaceChildren();
}

function workspace(who) {
  account = who;
  byId("login").hidden = true;
  byId("workspace").hidden = false;
  byId("account").hidden = false;
  byId("account-name").textContent = who.name + (who.role === "admin" ? " · 管理员" : "");
  for (const item of byId("nav").querySelectorAll("[data-admin]")) item.hidden = who.role !== "admin";
  openView("model");
}

byId("login-form").addEventListener("submit", async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const feedback = form.querySelector(".status");
  const submit = form.querySelector("button");
  submit.disabled = true;
  try {
    const who = await api("login", "POST", Object.fromEntries(new FormData(form)));
    form.reset();
    status(feedback, "");
    workspace(who);
  } catch (error) {
    status(feedback, error.message, true);
  } finally {
    submit.disabled = false;
  }
});
byId("logout").addEventListener("click", async () => {
  try { await api("logout", "POST"); }
  catch (error) { window.alert(error.message); return; }
  loginView();
});
byId("nav").addEventListener("click", event => {
  const next = event.target.closest("button")?.dataset.view;
  if (next) openView(next);
});

async function openView(next) {
  clearInterval(monitor);
  const version = ++cycle;
  screen = next;
  focusedJob = undefined;
  for (const tab of byId("nav").querySelectorAll("button")) {
    if (tab.dataset.view === next) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  view.replaceChildren(node("p", "加载中…", "muted"));
  try {
    const page = next in tools ? await toolPage(next, version) : await adminPages[next]();
    if (version === cycle) view.replaceChildren(page);
  } catch (error) {
    if (version === cycle) view.replaceChildren(node("p", error.message, "status error"));
  }
}

async function toolPage(tool, version) {
  const allocation = await api("resources?tool=" + tool);
  const hosts = allocation.hosts;
  const page = node("div");
  const heading = node("div", undefined, "toolbar tool-title");
  heading.append(node("h1", tools[tool]));
  if (account.role === "admin") {
    const archive = node("a", "打开历史工作台");
    archive.href = "/" + tool + "/";
    archive.target = "_blank";
    archive.rel = "noopener";
    heading.append(archive);
  }
  page.append(heading);
  const content = node("div", undefined, "split");
  const launch = panel("提交 dsh 任务");
  const form = node("form");
  form.append(field("任务要求", "task", {
    required: true, multiline: 6, placeholder: tool === "model" ?
      "填写模型、目标框架、源码目录及需要验证的内容" : "填写算子、输入形状、正确性标准及性能目标",
  }));
  const picks = [];
  const list = node("div", undefined, "list");
  for (const host of hosts) {
    const row = node("div", undefined, "row");
    const check = node("input");
    check.type = "checkbox";
    const label = node("label", undefined, "check");
    label.append(check, node("span", host.name));
    const holder = field("卡范围", "", {value: host.cards.join(","), placeholder: "0-3,6"});
    holder.classList.add("interval");
    const cards = holder.querySelector("input");
    cards.disabled = true;
    check.addEventListener("change", () => { cards.disabled = !check.checked; });
    row.append(label, holder);
    list.append(row);
    picks.push({host, check, cards});
  }
  form.append(node("h3", "执行算力"),
    node("p", "共享授权 " + allocation.npu_limit + " 张 · 当前剩余 " + allocation.available + " 张", "muted"), list);
  if (!hosts.length) {
    const message = allocation.state === "licensed" ? "此工具暂无空闲算力。" : "请联系管理员导入有效 License。";
    form.append(node("p", message, "muted"));
  }
  formSubmit(form, "提交任务", async (data, feedback) => {
    const nodes = picks.filter(p => p.check.checked).map(p => ({host_id: p.host.id, cards: p.cards.value}));
    if (!nodes.length) throw new Error("请至少选择一台算力");
    const count = nodes.map(n => n.cards.split(",").reduce((total, part) => {
      const [first, last = first] = part.split("-").map(Number);
      return total + Math.max(0, last - first + 1);
    }, 0)).reduce((total, n) => total + n, 0);
    if (count > allocation.available) throw new Error("所选卡数超过页面显示的共享授权余额，请调整卡范围或刷新");
    const job = await api("jobs", "POST", {tool, task: data.task, nodes});
    focusedJob = job.id;
    status(feedback, "任务已提交");
    await refresh();
  });
  form.querySelector("button[type=submit],button:last-of-type").disabled = !hosts.length;
  launch.append(form);
  const history = panel("任务记录");
  const historyList = node("div", undefined, "list");
  history.append(historyList);
  const detail = panel("执行日志");
  detail.hidden = true;
  const note = node("p", "", "muted");
  const actions = node("div", undefined, "actions");
  const output = node("pre");
  const logStatus = node("p", "", "status");
  detail.append(note, actions, logStatus, output);
  content.append(launch, history);
  page.append(content, detail);

  let inFlight = false;
  let logActions = "";
  async function refresh() {
    if (inFlight || version !== cycle) return;
    inFlight = true;
    try {
      const rows = await api("jobs?tool=" + tool);
      historyList.replaceChildren();
      if (!rows.length) historyList.append(node("p", "暂无任务", "muted"));
      for (const item of rows) {
        const row = node("div", undefined, "row");
        const location = item.nodes.map(n => n.name + (n.cards.length ? " / 卡 " + n.cards.join(",") : "")).join(" · ");
        const text = node("div");
        text.append(node("strong", item.task.slice(0, 80)), node("div", location, "muted"));
        const controls = node("div", undefined, "actions");
        controls.append(node("span", labels[item.status] || item.status, "status-pill"),
          button("查看", () => { focusedJob = item.id; refresh().catch(console.error); }));
        row.append(text, controls);
        historyList.append(row);
      }
      if (!focusedJob) return;
      const id = focusedJob;
      const job = await api("jobs/" + id);
      if (focusedJob !== id || version !== cycle) return;
      detail.hidden = false;
      note.textContent = (labels[job.status] || job.status) + " · " + job.id + (job.message ? " · " + job.message : "");
      if (output.textContent !== job.log) output.textContent = job.log || "等待执行输出";
      if (logActions !== id + job.status) {
        logActions = id + job.status;
        actions.replaceChildren();
        for (const [show, text, verb] of [
          [["queued", "running"].includes(job.status), "取消任务", "cancel"],
          [job.status === "cleanup-required" && account.role === "admin", "重试远程清理", "cleanup"],
        ]) {
          if (show) actions.append(button(text, async () => {
            try { await api("jobs/" + id + "/" + verb, "POST"); status(logStatus, "请求已提交"); await refresh(); }
            catch (error) { status(logStatus, error.message, true); }
          }));
        }
      }
    } finally { inFlight = false; }
  }
  await refresh();
  if (version === cycle) monitor = setInterval(() => {
    if (!document.hidden) refresh().catch(error => status(logStatus, error.message, true));
  }, 3500);
  return page;
}

function hopEditor(initial = {}, title = "目标机") {
  const section = node("fieldset");
  section.append(node("legend", title));
  section.append(fields(
    field("主机地址", "hop-host", {value: initial.host, required: true}),
    field("SSH 端口", "hop-port", {value: initial.port || 22, type: "number", required: true}),
    field("SSH 用户", "hop-user", {value: initial.user, required: true}),
    field("SSH 主机指纹", "hop-fp", {value: initial.host_key, placeholder: "SHA256:…", required: true}),
    field("SSH 密码", "hop-password", {type: "password", placeholder: initial.host ? "留空保留原凭据" : ""}),
    field("SSH 私钥", "hop-key", {multiline: 2, placeholder: initial.host ? "留空保留原凭据" : "与密码二选一"}),
  ));
  function values() {
    const value = name => section.querySelector("[name=hop-" + name + "]").value.trim();
    const password = section.querySelector("[name=hop-password]").value;
    return {
      host: value("host"), port: Number(value("port")), user: value("user"), host_key: value("fp"),
      ...(password && {password}), ...(value("key") && {private_key: value("key") + "\n"}),
    };
  }
  return {section, values};
}

function hostEditor(initial = {}) {
  const section = node("fieldset");
  section.append(node("legend", initial.name || "算力配置"));
  const name = field("算力名称", "host-name", {value: initial.name, required: true});
  const machine = field("机器标识", "machine", {value: initial.machine_id, required: true, placeholder: "/etc/machine-id"});
  const cards = field("可分配 NPU 卡", "cards", {value: initial.cards?.join(","), required: true, placeholder: "0-3,6"});
  const accelerator = field("加速设备", "accelerator", {value: initial.accelerator || "ascend",
    choices: {ascend: "昇腾 NPU", metax: "沐曦 GPU"}});
  section.append(fields(name, machine, accelerator, cards));
  const chain = node("div");
  const jumps = [];
  function addJump(details = {}) {
    if (jumps.length >= 4) return;
    const editor = hopEditor(details, "跳板机");
    jumps.push(editor);
    editor.section.append(button("移除此跳", () => {
      jumps.splice(jumps.indexOf(editor), 1);
      editor.section.remove();
    }));
    chain.append(editor.section);
  }
  for (const hop of initial.jumps || []) addJump(hop);
  const target = hopEditor(initial.target);
  section.append(chain, button("添加一跳", () => addJump()), target.section);
  const runtimes = {};
  for (const [tool, title] of Object.entries(tools)) {
    const cfg = initial.runtimes?.[tool] || {};
    const runtime = node("fieldset");
    runtime.append(node("legend", title));
    const image = field("目标机 Docker 镜像", "image", {value: cfg.image, placeholder: "留空时不给该工具分配此机"});
    const source = field("只读源目录", "source", {value: cfg.source, placeholder: "可选，挂载到 /input"});
    const network = field("容器网络", "network", {value: cfg.network || "bridge", choices: {
      bridge: "桥接", host: "宿主机（跨机通信）", none: "禁用",
    }});
    runtime.append(fields(image, source, network));
    section.append(runtime);
    runtimes[tool] = {image, source, network};
  }
  function input(wrapper) { return wrapper.querySelector("input,select").value.trim(); }
  function values() {
    return {
      ...(initial.id && {id: initial.id}), name: input(name), machine_id: input(machine), cards: input(cards),
      accelerator: input(accelerator), target: target.values(), jumps: jumps.map(jump => jump.values()),
      runtimes: Object.fromEntries(Object.entries(runtimes).filter(([, item]) => input(item.image))
        .map(([tool, item]) => [tool, {image: input(item.image), source: input(item.source), network: input(item.network)}])),
    };
  }
  return {section, values};
}

const adminPages = {
  async hosts() {
    const hosts = await api("hosts");
    const page = node("div");
    page.append(node("h1", "算力资源池"));
    const current = panel("已登记算力");
    const notice = node("p", "", "status");
    const list = node("div", undefined, "list");
    const selected = new Map();
    const edit = panel("配置算力");
    const form = node("form", undefined, "host-editor");
    const editors = node("div");
    let entries = [];
    const add = initial => {
      const editor = hostEditor(initial);
      entries.push(editor);
      editor.section.append(button("移除此表单", () => {
        entries = entries.filter(entry => entry !== editor);
        editor.section.remove();
      }));
      editors.append(editor.section);
    };
    for (const host of hosts) {
      const row = node("div", undefined, "row");
      const check = node("input");
      check.type = "checkbox";
      selected.set(host.id, check);
      const label = node("label", undefined, "check");
      label.append(check, node("strong", host.name), node("span", "卡 " + host.cards.join(",") +
        " · " + (host.jumps.length + 1) + " 段 SSH · " + host.tools.map(tool => tools[tool]).join("、"), "muted"));
      row.append(label, button("编辑", () => { add(host); edit.scrollIntoView({behavior: "smooth"}); }),
        button("删除", async () => {
          if (!window.confirm("删除算力 " + host.name + "？")) return;
          try { await api("hosts/" + host.id, "DELETE"); openView("hosts"); }
          catch (error) { status(notice, error.message, true); }
        }));
      list.append(row);
    }
    if (!hosts.length) list.append(node("p", "暂无登记算力", "muted"));
    current.append(list, button("批量检查 SSH", async () => {
      const ids = [...selected.entries()].filter(([, check]) => check.checked).map(([id]) => id);
      if (!ids.length) return status(notice, "请先选中算力", true);
      try {
        const job = await api("probe", "POST", {hosts: ids});
        await openView("model");
        focusedJob = job.id;
      } catch (error) { status(notice, error.message, true); }
    }), notice);
    form.append(editors, button("添加一台算力", () => add({})));
    formSubmit(form, "保存这一批算力", async () => {
      if (!entries.length) throw new Error("请先添加或编辑算力");
      await api("hosts", "PUT", entries.map(editor => editor.values()));
      await openView("hosts");
    });
    edit.append(form);
    if (!hosts.length) add({});
    page.append(current, edit);
    return page;
  },

  async providers() {
    const data = await api("providers");
    const page = node("div");
    page.append(node("h1", "模型供应商"));
    const split = node("div", undefined, "split");
    for (const [tool, title] of Object.entries(tools)) {
      const config = data[tool] || {};
      const section = panel(title);
      const form = node("form");
      form.append(
        field("供应商名称", "name", {value: config.name, required: true}),
        field("API 域名或根地址", "url", {value: config.url, required: true, type: "url", placeholder: "https://api.example.com/v1"}),
        field("协议", "protocol", {value: config.protocol || "openai-completions", choices: {
          "openai-completions": "OpenAI Chat Completions", "anthropic-messages": "Anthropic Messages",
        }}),
        field("模型 ID", "model", {value: config.model, required: true}),
        field("API Key", "key", {type: "password", placeholder: config.name ? "留空保留原 Key" : ""}),
      );
      formSubmit(form, "保存", async (input, feedback) => {
        if (!input.key) delete input.key;
        await api("providers/" + tool, "PUT", input);
        form.elements.key.value = "";
        status(feedback, "已保存");
      });
      section.append(form);
      split.append(section);
    }
    page.append(split);
    return page;
  },

  async users() {
    const users = await api("users");
    const page = node("div");
    page.append(node("h1", "账号管理"));
    const list = panel("用户");
    const notice = node("p", "", "status");
    for (const user of users) {
      const row = node("div", undefined, "row");
      const actions = node("div", undefined, "actions");
      const reset = node("form", undefined, "actions");
      reset.append(field("新密码", "password", {type: "password", required: true}));
      formSubmit(reset, "更新密码", async (payload, result) => {
        await api("users/" + encodeURIComponent(user.name), "PATCH", payload);
        if (user.name === account.name) return loginView();
        reset.reset();
        reset.hidden = true;
        status(notice, "密码已更新");
      });
      reset.hidden = true;
      if (user.name !== account.name) actions.append(button(user.enabled ? "停用" : "启用", async () => {
        try { await api("users/" + encodeURIComponent(user.name), "PATCH", {enabled: !user.enabled}); openView("users"); }
        catch (error) { status(notice, error.message, true); }
      }));
      actions.append(button("修改密码", () => { reset.hidden = !reset.hidden; }));
      row.append(node("span", user.name + " · " + (user.role === "admin" ? "管理员" : "普通用户") +
        (user.enabled ? "" : " · 已停用")), actions, reset);
      list.append(row);
    }
    list.append(notice);
    const create = panel("创建账号");
    const form = node("form");
    form.append(fields(
      field("账号", "name", {required: true}),
      field("初始密码", "password", {type: "password", required: true, placeholder: "至少 12 个字符"}),
      field("权限", "role", {choices: {user: "普通用户", admin: "管理员"}}),
    ));
    formSubmit(form, "创建账号", async data => { await api("users", "POST", data); openView("users"); });
    create.append(form);
    page.append(list, create);
    return page;
  },

  async license() {
    const data = await api("license");
    const page = node("div");
    page.append(node("h1", "License"));
    const current = panel("授权与用量");
    current.append(
      node("p", "授权 " + data.npu_limit + " 张 · 已登记 " + data.registered + " 张 · 在用 " + data.in_use + " 张"),
      node("p", "安装标识 " + data.installation, "mono"),
      node("p", data.expires ? "到期时间 " + new Date(data.expires * 1000).toLocaleString() :
        data.state === "invalid" ? "上传的 License 无效或已过期，可用 NPU 为 0" : "未加载 License，可用 NPU 为 0", "muted"),
    );
    const form = node("form");
    const file = field("签名后的 License 文件", "license", {type: "file", required: true});
    file.querySelector("input").accept = ".json,application/json";
    form.append(file);
    formSubmit(form, "导入 License", async (data, feedback) => {
      if (data.license.size > 32768) throw new Error("License 文件过大");
      let json;
      try { json = JSON.parse(await data.license.text()); }
      catch { throw new Error("License 文件不是有效 JSON"); }
      await api("license", "PUT", json);
      await openView("license");
    });
    current.append(form);
    page.append(current);
    return page;
  },
};

api("session").then(workspace).catch(loginView);

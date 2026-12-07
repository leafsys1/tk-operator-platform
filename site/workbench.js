import {workbenchSummary} from "./workbench-summary.js";
import {migrationBoard} from "./migration-board.js";
import {executionLog, executionTiming} from "./execution-log.js";
import {taskComposer} from "./task-composer.js";
import {badge, button, collection, dateText, drawer, node, panel, statusLabel, table} from "./workspace-ui.js";

const byId = id => document.getElementById(id);
const view = byId("view");
const tools = {model: "模型适配", operator: "算子任务"};
const workspaceTool = byId("workspace-tool");
for (const [value, label] of Object.entries(tools)) {
  const option = node("option", label);
  option.value = value;
  workspaceTool.append(option);
}
workspaceTool.addEventListener("change", () => {
  const mobileNavWasOpen = byId("workspace").hasAttribute("data-nav-open");
  void openView(workspaceTool.value);
  if (mobileNavWasOpen) byId("nav-toggle").focus();
});
const management = new Set(["hosts", "providers", "usage", "users", "license"]);
const modules = new Map();
let activeModule;
const embeddedHost = byId("product-views");
const destinations = {
  model: {overview: "overview", create: "create", records:"records", migrate: "migrate", tasks: "tasks", corpus: "corpus", deliveries: "deliverables"},
  operator: {create:"create", records:"records", overview: "tasks", tasks: "tasks", stages: "stages", tests: "tests", cases: "library", usage: "usage"},
};
let account;
let pendingSetup;
let cycle = 0;
let monitor;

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
  if (!result.ok) {
    const error = new Error(typeof payload.detail === "string" ? payload.detail : "操作失败");
    error.status = result.status;
    throw error;
  }
  return payload;
}

function loginView(setup, other = false) {
  account = null;
  pendingSetup = setup;
  cycle++;
  clearInterval(monitor);
  byId("entry-status").hidden = true;
  byId("setup").hidden = other || !setup?.required;
  byId("login").hidden = !other && Boolean(setup?.required);
  byId("workspace").hidden = true;
  byId("page-context").hidden = true;
  byId("page-actions").replaceChildren();
  byId("account").hidden = true;
  byId("login-back-setup").hidden = !setup?.legacy;
  if (setup?.required) {
    byId("setup-admin").textContent = setup.name;
    byId("setup-credential-label").textContent = setup.legacy ? "原初始密码" : "一次性初始化码";
    const token = byId("setup-form").elements.token;
    token.type = setup.legacy ? "password" : "text";
    token.autocomplete = setup.legacy ? "current-password" : "one-time-code";
    byId("setup-token-help").hidden = Boolean(setup.legacy);
    byId("setup-other-login").hidden = !setup.legacy;
  }
  view.replaceChildren();
  closeWorkspaceDialog();
  embeddedHost.replaceChildren();
  for (const entry of modules.values()) entry.controller?.dispose();
  modules.clear();
}

byId("setup-other-login").addEventListener("click", () => loginView(pendingSetup, true));
byId("login-back-setup").addEventListener("click", () => loginView(pendingSetup));


function requestedRoute() {
  const [name, tab = "overview"] = location.hash.slice(1).split("/");
  if (name === "operator" && tab === "usage") return account.role === "admin" ? ["usage","overview"] : ["operator","overview"];
  if (name === "model" && tab === "migrate") return ["model","create"];
  if (Object.hasOwn(tools, name)) {
    const allowed = account.role === "admin" || ["overview","create","records"].includes(tab) ||
      (name === "model" && tab === "tasks");
    return [name, allowed && Object.hasOwn(destinations[name], tab) ? tab : "overview"];
  }
  if (account.role === "admin" && management.has(name)) return [name, "overview"];
  return ["model", "overview"];
}

function workspace(who) {
  account = who;
  byId("entry-status").hidden = true;
  byId("setup").hidden = true;
  byId("login").hidden = true;
  byId("workspace").hidden = false;
  byId("account").hidden = false;
  byId("avatar").textContent = Array.from(who.name)[0].toUpperCase();
  byId("account-name").replaceChildren(node("strong", who.name), node("small", who.role === "admin" ? "管理员" : "用户"));
  workspaceTool.value = "model";
  byId("nav").replaceChildren();
  openView(...requestedRoute());
}

for (const mode of ["login", "setup"]) {
  byId(mode + "-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const feedback = form.querySelector(".status");
    const submit = form.querySelector("button");
    submit.disabled = true;
    try {
      const data = Object.fromEntries(new FormData(form));
      if (mode === "setup") {
        if (data.password !== data.confirm) throw new Error("两次输入的密码不一致");
        delete data.confirm;
      }
      const who = await api(mode, "POST", data);
      form.reset();
      status(feedback, "");
      workspace(who);
    } catch (error) {
      if (mode === "setup" && error.status === 409) loginView();
      else status(feedback, error.message, true);
    } finally {
      submit.disabled = false;
    }
  });
}

byId("logout").addEventListener("click", async () => {
  try { await api("logout", "POST"); }
  catch (error) {
    if (error.status !== 401) { window.alert(error.message); return; }
  }
  void begin();
});
byId("nav").addEventListener("click", event => {
  const next = event.target.closest("button")?.dataset.view;
  if (next) openView(next, event.target.closest("button").dataset.section || "overview");
});
window.addEventListener("hashchange", () => {
  if (account) openView(...requestedRoute());
});

const updateHeaderHeight = () => {
  const top = document.querySelector(".topbar");
  document.documentElement.style.setProperty("--toolchain-header-height", top.offsetHeight + "px");
};
new ResizeObserver(updateHeaderHeight).observe(document.querySelector(".topbar"));

function closeWorkspaceDialog() {
  const current = byId("workspace").querySelector(":scope > .workspace-flyout");
  if (current) current.close();
}

function workspaceDialog(title) {
  closeWorkspaceDialog();
  const overlay = drawer(byId("workspace"), title);
  overlay.dialog.classList.add("workspace-flyout");
  overlay.dialog.addEventListener("close", () => overlay.dialog.remove(), {once: true});
  overlay.dialog.showModal();
  return overlay;
}

const sections = {
  model: {overview:"任务总览", create:"新建任务", records:"执行记录", tasks:"进度看板", corpus:"模型语料库", deliveries:"交付产物"},
  operator: {overview:"任务总览", create:"新建任务", records:"执行记录", stages:"阶段看板", tests:"测试管理", cases:"案例库"},
  management: {hosts:"算力资源池", providers:"模型供应商", usage:"调用消耗", users:"账号管理", license:"License 授权"},
};
byId("nav-toggle").addEventListener("click", () => {
  const open = byId("workspace").toggleAttribute("data-nav-open");
  if (open) byId("nav").querySelector('[aria-current="page"]')?.focus();
  byId("nav-toggle").setAttribute("aria-expanded", String(open));
});
byId("sidebar").addEventListener("keydown", event => {
  if (event.key === "Escape" && byId("workspace").hasAttribute("data-nav-open")) {
    byId("nav-toggle").click();
    byId("nav-toggle").focus();
  }
});
document.addEventListener("focusin", event => {
  const workspace = byId("workspace");
  if (workspace.hasAttribute("data-nav-open") && !byId("sidebar").contains(event.target) && event.target !== byId("nav-toggle")) {
    workspace.removeAttribute("data-nav-open");
    byId("nav-toggle").setAttribute("aria-expanded", "false");
  }
});
function buildNavigation() {
  const nav = byId("nav");
  nav.replaceChildren();
  const groups = account.role === "admin" ? [workspaceTool.value, "management"] : [workspaceTool.value];
  for (const group of groups) {
    if (group === "management") nav.append(node("div", "平台管理", "nav-group"));
    for (const [key, label] of Object.entries(sections[group])) {
      if (group !== "management" && account.role !== "admin" && !["overview","create","records"].includes(key) && !(group === "model" && key === "tasks")) continue;
      const item = node("button");
      const icons = {
        overview: group === "model" ? "grid" : "code", create:"plus", records:"activity", tasks:"activity", corpus:"layers",
        deliveries:"box", stages:"grid", tests:"check", cases:"layers", usage:"activity", hosts:"layers",
        providers:"zap", users:"grid", license:"check",
      };
      const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      icon.setAttribute("aria-hidden", "true");
      icon.setAttribute("viewBox", "0 0 24 24");
      const use = document.createElementNS(icon.namespaceURI, "use");
      use.setAttribute("href", "#shell-i-" + icons[key]);
      icon.append(use);
      item.append(icon, node("span", label));
      item.type = "button";
      item.dataset.view = group === "management" ? key : group;
      item.dataset.section = group === "management" ? "overview" : key;
      nav.append(item);
    }
  }
}

async function mountModelModule(host) {
  const [html, css, module] = await Promise.all([
    fetch("/model/ui-template").then(r => {if (!r.ok) throw Error("模型资料读取失败"); return r.text();}),
    fetch("/model/static/app.css").then(r => r.text()), import("/model/static/workspace.js"),
  ]);
  const root = host.attachShadow({mode:"open"});
  const template = new DOMParser().parseFromString(html, "text/html");
  template.body.querySelectorAll("script").forEach(script => script.remove());
  const style = node("style");
  style.textContent = css.replace(/:root/g, ":host") + `
    :host{--sans:var(--ui-font);--brand:var(--lavender);--brand-dark:var(--lavender-strong);--brand-faint:var(--lavender-wash);
      --ink:var(--type-ink);--page:var(--canvas);--line:var(--hairline);--line2:#dcd6e9;
      --surface2:#fbfaff;--surface3:#f1eef9;--nav:#ece7fa;--blue:var(--lavender);font:var(--text-body)/1.45 var(--ui-font);color:var(--ink)}
    .sidebar,.topbar,.footer,.overlay,.skip-link,.eyebrow{display:none!important}
    .layout{display:block;min-height:0}.main-wrap{display:block;margin:0;width:100%}.content{padding:0;max-width:none;margin:0}
    .page-heading,.section-heading{display:none}
    .catalog-filters #model-category-count{color:var(--muted);font-size:var(--text-label)}
    #tasks>.toolbar{padding:0;margin-bottom:10px;border:0;gap:8px;justify-content:flex-start}
    #task-refresh{margin-left:auto}
    #tasks>.panel{padding:12px;border-radius:12px}
    .board-card-heading{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:8px}
    .board-card-heading h2{margin:0;font:650 17px/1.4 var(--ui-font)}
    .board-card-heading .toolbar-meta{font-weight:400;color:var(--type-muted)}
    #tasks .tbl-scroll{max-height:calc(100dvh - 225px);min-height:120px;scrollbar-gutter:stable}
    .task-table th{position:sticky;top:0;z-index:1}
    #tasks .catalog-summary{padding:8px 4px 0}
    #tasks .td-action{border:1px solid var(--hairline);border-radius:7px;padding:4px 8px;color:var(--type-ink);background:white;line-height:1.35}
    #task-tabs{background:white;border:1px solid var(--hairline);border-radius:7px;gap:2px;padding:2px}
    #task-tabs .tab{font-size:14px;padding:4px 10px;border-radius:5px}
    #task-query{max-width:330px;min-width:170px;flex:1;border:1px solid #d9d5e9;border-radius:7px;background:white;padding:6px 10px;font:inherit}
    @media(max-width:850px){#task-query{max-width:none}#tasks .tbl-scroll{max-height:65dvh}}
    #migrate{grid-template-columns:minmax(0,1fr) minmax(0,1.3fr)}
    #exec .job-panel{height:100%}
    @media(max-width:1080px){#migrate{grid-template-columns:minmax(0,1fr)}}
    .tbl-scroll,.panel,#exec{min-width:0}
    :host{--muted:var(--type-muted);--ink-soft:#534c65}.subtext,.mono{font-variant-numeric:tabular-nums}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition:none!important}}.panel,.stat{border:1px solid var(--hairline);border-radius:14px;box-shadow:var(--card-shadow)}
    .cards{gap:10px;margin-bottom:12px}.stat{padding:12px 15px}.stat:first-child{background:linear-gradient(130deg,#f1ecff,#fff 88%)}
    .stat strong{margin:3px 0;font-size:26px;letter-spacing:-.025em;color:var(--type-ink)}
    .stat-icon,.step-number,.pipe-step.done .step-number{background:var(--lavender-wash);color:var(--lavender-strong)}
    .stat-icon{width:24px;height:24px;border-radius:7px}.stat .mini-line{margin-top:7px;height:3px;background:#ede9f6}.stat .mini-line span{background:var(--lavender)}
    .model-input-wrap,.pipe-step{background:#fcfbff;border-color:var(--hairline)}
    .btn.primary,.pipe-step.active .step-number{background:var(--lavender);color:white}.live-tag{background:#f2eefb;color:var(--lavender-strong);border-color:var(--hairline)}
    .task-table th,.catalog-table th,.deliv-table th{background:#f8f6fc;color:var(--type-muted);font-size:var(--text-control);padding:9px 12px}
    .task-table td,.catalog-table td,.deliv-table td{font-size:var(--text-body);padding:6px 12px}
    .model-cell strong,.taxonomy-top strong{font-size:var(--text-body);font-weight:600;line-height:1.35}
    .model-cell small{display:block;font-size:var(--text-meta);line-height:1.35;margin-top:1px}
    .mono,.taxonomy-top,.stat-top,.pipe-step b,.dl-btn,.dl-btn.ghost,.td-action{font-size:var(--text-label)}
    td.mono,.taxonomy-top{color:var(--ink-soft)}
    .task-table{table-layout:fixed;min-width:800px}
    .task-table th,.task-table td{text-align:left;padding-inline:14px}
    .task-table th{font-weight:600;background:#f3f1f8;color:var(--type-muted)}
    .task-table th:nth-child(2){width:16%}.task-table th:nth-child(3){width:18%}
    .task-table th:nth-child(4){width:17%}.task-table td{line-height:1.35;padding-block:9px}
    .board-identity{display:grid;gap:3px;min-width:0}
    .board-name,.board-id{display:block;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .board-name{justify-self:start;background:none;border:0;padding:0;color:var(--lavender-strong);
      font:600 var(--text-control)/1.45 var(--ui-font);text-align:left}
    .board-name:hover{text-decoration:underline}.board-name:focus-visible{outline:2px solid var(--lavender);outline-offset:1px}
    .board-id{font:400 var(--text-meta)/1.45 var(--ui-font);color:var(--type-muted);font-variant-numeric:tabular-nums}
    .board-phase{display:grid;justify-items:start;gap:2px;font-size:var(--text-label)}
    .task-table .status-pill{font-weight:550;padding:3px 8px}.task-table .progress-track{width:min(55%,95px)}
    .task-table .td-action{font-weight:550}.task-table tr.current{background:#f8f6fd}
    .task-table td:last-child{white-space:nowrap}
    .catalog-table td.mono{font-size:var(--text-control)}
    .catalog-table td:nth-child(4){white-space:nowrap}
    .catalog-table td:last-child{overflow-wrap:anywhere}
    .category-badge,.split-badge,.status-pill,.taxonomy-note,.catalog-summary,.toolbar-meta,
    .stat small,.pipe-step span,.pipe-bottom,.logbar,.logbox,.job-meta,.subtext,.pager,.pager button,
    .verdict,.deliv-docs,.deliver-row .dl-info span{font-size:var(--text-meta)}
    .category-badge{color:#435f53}.status-pill.success{color:#196843}
    .catalog-search input,.toolbar-select,.tab,.btn{font-size:var(--text-control)}
    .taxonomy{margin-bottom:12px}.taxonomy-item{padding:9px 12px}
    .taxonomy-note{margin-top:3px}.taxonomy-item .bar{margin-top:8px}
    .panel-pad{padding:15px 17px}.panel-head{margin-bottom:8px}
    .section-grid{gap:12px;align-items:start}
    .pipe-list{margin:6px 0 12px;gap:6px}.pipe-step{padding:6px 8px}
    .pipeline-panel .pipe-list{flex:0 0 auto}.pipe-bottom{padding:8px 10px}
    .toolbar,.catalog-topbar{padding:8px 12px}.toolbar .btn{padding:4px 10px;min-height:30px}
    @media(max-width:720px){.stat{padding:10px}.cards{gap:7px}.stat strong{font-size:23px}
      .btn,.tab,.pager button,.td-action{min-height:44px}.toolbar .btn{min-height:44px}}
  `;
  root.append(style, ...Array.from(template.body.childNodes));
  // Move working controls into their own data toolbars before the model pages are mounted.
  const board = root.getElementById("tasks");
  const filters = board.querySelector(".toolbar");
  const card = board.querySelector(".panel");
  card.before(filters);
  const cardHeading = node("header", undefined, "board-card-heading");
  cardHeading.append(node("h2", "迁移任务"), board.querySelector(".toolbar-meta"));
  card.prepend(cardHeading);
  filters.append(root.getElementById("task-refresh"), button("＋ 新建任务", () => openView("model","create"), "btn primary"));
  root.querySelector("#corpus .catalog-filters").prepend(root.getElementById("model-category-count"));
  const controller = module.mountModel(root, handleAction);
  root.addEventListener("click", event => {
    const link = event.target.closest("a");
    if (!link) return;
    const href = link.getAttribute("href") || "";
    if (href.startsWith("#")) {
      event.preventDefault();
      const section = {overview:"overview", migrate:"create", tasks:"tasks", corpus:"corpus", deliverables:"deliveries"}[href.slice(1)];
      if (section) void openView("model", section);
    } else if (link.target === "_blank" && new URL(link.href).pathname === "/model/api/artifact") {
      event.preventDefault();
      void showReport(link.href);
    }
  });
  return controller;
}

async function showProduct(tool, tab, version) {
  let entry = modules.get(tool);
  if (!entry) {
    const host = node("section", undefined, "module-surface");
    host.dataset.module = tool;
    embeddedHost.append(host);
    entry = {host};
    modules.set(tool, entry);
    entry.ready = (tool === "model" ? mountModelModule(host) :
      import("/operator/assets/workspace.js").then(m => m.mountOperator(host))).then(controller => {
      if (!host.isConnected) controller.dispose();
      entry.controller = controller;
      return controller;
    }).catch(error => { modules.delete(tool); host.remove(); throw error; });
  }
  for (const [key, item] of modules) item.host.hidden = key !== tool;
  const controller = await entry.ready;
  if (version === cycle) controller.navigate(destinations[tool][tab]);
}

async function openView(next, tab = "overview", job = null, draft = {}) {
  closeWorkspaceDialog();
  byId("workspace").removeAttribute("data-nav-open");
  byId("nav-toggle").setAttribute("aria-expanded", "false");
  clearInterval(monitor);
  modules.get("model")?.controller?.leave();
  const version = ++cycle;
  const product = Object.hasOwn(tools, next);
  const progress = next === "model" && tab === "tasks";
  const summary = product && tab === "overview";
  const operatorEvidence = next === "operator" && ["stages","tests"].includes(tab);
  const embedded = !progress && !summary && product && account.role === "admin" && !["create","records"].includes(tab);
  const hash = "#" + next + (product ? "/" + tab : "");
  const sameRoute = location.hash === hash;
  const savedTool = sameRoute && history.state?.workspaceTool;
  const selected = product ? next : Object.hasOwn(tools, savedTool) ? savedTool : workspaceTool.value;
  const state = {workspaceTool: selected};
  if (!sameRoute) history.pushState(state, "", hash);
  else if (savedTool !== selected) history.replaceState(state, "", hash);
  const nav = byId("nav");
  workspaceTool.value = selected;
  if (nav.firstElementChild?.dataset.view !== selected) buildNavigation();
  for (const button of nav.querySelectorAll("button")) {
    const active = button.dataset.view === next && (!product || button.dataset.section === tab);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  activeModule = product ? next : null;
  document.querySelector(".workspace-content").scrollTop = 0;
  byId("workspace").dataset.mode = "unified";
  byId("page-context").hidden = false;
  byId("path-group").textContent = product ? tools[next] : "平台管理";
  byId("path-page").textContent = product ? sections[next][tab] || "历史算子任务" : sections.management[next];
  const actions = byId("page-actions");
  actions.replaceChildren();
  if (progress || operatorEvidence || (embedded && next === "operator" && tab === "tasks")) {
    actions.append(button("执行记录", () => openView(next, "records")));
  } else if (product && ["overview","records","tasks"].includes(tab)) {
    actions.append(button("新建任务", () => openView(next, "create"), "primary"));
  }
  embeddedHost.hidden = !embedded;
  view.hidden = embedded;
  if (embedded) {
    view.replaceChildren();
    if (operatorEvidence) {
      view.hidden = false;
      view.replaceChildren(showSummary(next,tab,version));
    }
    try { await showProduct(next, tab, version); }
    catch (error) {
      if (version === cycle) { view.hidden = false; view.replaceChildren(node("p", error.message, "status error")); }
    }
    return;
  }
  view.replaceChildren(node("p", "加载中…", "muted"));
  try {
    const adminActions = document.createDocumentFragment();
    let page;
    if (summary) {
      page = showSummary(next,tab,version);
    } else if (product && tab === "create") {
      page = node("div");
      page.append(createForm(next, draft));
    } else if (progress) {
      const board = migrationBoard({openJob: id => openView("model", "records", id)});
      page = board.section;
      let pending = false;
      async function updateBoard() {
        if (pending) return;
        pending = true;
        try { board.update(await api("model-progress")); }
        catch (error) { board.error(error.message); }
        finally { pending = false; }
      }
      await updateBoard();
      if (version === cycle) {
        monitor = setInterval(() => { if (!document.hidden) void updateBoard(); }, 4000);
      }
    } else {
      page = product ? await toolPage(next, version, job) : await adminPages[next](adminActions);
    }
    if (version === cycle) {
      actions.append(adminActions);
      view.replaceChildren(page);
    }
  } catch (error) {
    if (version === cycle) view.replaceChildren(node("p", error.message, "status error"));
  }
}

function showSummary(tool, mode, version) {
  const widget = workbenchSummary({mode,
    navigate: tab => openView(tool,tab),
    openJob: id => openView(tool,"records",id),
    archive: tool === "operator" && account.role === "admin" ? () => openView(tool,"tasks") : null});
  let pending = false;
  async function refresh() {
    if (pending || version !== cycle) return;
    pending = true;
    try { widget.update(await api("workbench?tool=" + tool)); }
    catch (error) { widget.error(error); }
    finally { pending = false; }
  }
  void refresh();
  monitor = setInterval(() => { if (!document.hidden) void refresh(); }, 4500);
  return widget.section;
}

function createForm(tool, draft = {}) {
  return taskComposer(tool, {...draft, api,
    manage: account.role === "admin" ? next => openView(next) : null,
    submitted: job => openView(tool, "records", job.id)});
}

async function showReport(href) {
  const url = new URL(href, location.origin);
  if (url.origin !== location.origin || url.pathname !== "/model/api/artifact") return;
  const packageName = url.searchParams.get("package");
  const file = url.searchParams.get("name");
  if (!packageName || !file || !/\.(md|txt|json|csv|log)$/i.test(file)) return;
  const overlay = workspaceDialog(file);
  overlay.body.append(node("p", "正在读取报告…", "muted"));
  try {
    const response = await fetch(url, {cache: "no-store"});
    if (!response.ok) throw new Error("读取报告失败（HTTP " + response.status + "）");
    overlay.body.replaceChildren(node("pre", (await response.text()).slice(0, 256_000)));
  } catch (error) {
    overlay.body.replaceChildren(node("p", error.message, "status error"));
  }
}

window.addEventListener("workbench-action", event => handleAction(event.detail));
function handleAction(data) {
  if (!account || !activeModule || data?.tool !== activeModule) return;
  if (data.action === "navigate" && Object.hasOwn(sections[data.tool], data.section)) {
    void openView(data.tool, data.section);
  } else if (data.action === "new") {
    const seed = typeof data.seed === "string" ? data.seed.slice(0, 600) :
      Array.isArray(data.models) ? data.models.filter(model => typeof model === "string").slice(0, 50).join("、").slice(0, 3000) : "";
    void openView(data.tool, "create", null, {seed, instruction: String(data.instruction || "").slice(0, 8000)});
  } else if (data.action === "job" && /^[0-9a-f]{32}$/.test(data.id)) {
    void openView(data.tool, "records", data.id);
  } else if (data.action === "jobs") {
    void openView(data.tool, "records");
  } else if (data.action === "settings" && management.has(data.view)) {
    void openView(data.view);
  } else if (data.action === "preview" && typeof data.href === "string") {
    void showReport(data.href);
  }
}

async function toolPage(tool, version, initialJob) {
  const page = node("div", undefined, "tool-page");
  const details = drawer(page, "任务详情");
  let selectedJob = null;
  let detailSeq = 0;
  let detailView;
  let refresh = async () => {};
  details.dialog.addEventListener("close", () => { selectedJob = null; detailSeq++; });

  function showDetail(title) {
    details.title(title);
    const overview = panel("执行概况");
    const timing = node("p", "", "timing");
    const incident = node("div", undefined, "job-incident");
    incident.hidden = true;
    const meta = node("div", undefined, "job-detail-meta");
    const request = node("details", undefined, "job-request");
    request.append(node("summary", "任务要求"), node("p", undefined, "event-text"));
    overview.append(meta, timing, incident, request);
    const logs = executionLog();
    const actions = node("div", undefined, "actions");
    const notice = node("p", "正在读取执行记录…", "status");
    detailView = {timing, meta, incident, request, logs, actions, notice, statusKey:null};
    details.body.replaceChildren(overview, logs.card, actions, notice);
    if (!details.dialog.open) details.dialog.showModal();
    return details.body;
  }

  async function renderJob(id, title, initial = false) {
    const seq = ++detailSeq;
    if (initial) showDetail(title || "任务详情");
    const parts = detailView;
    try {
      const job = await api("jobs/" + encodeURIComponent(id));
      if (seq !== detailSeq || selectedJob !== id || !details.dialog.open) return;
      status(parts.notice, "");
      const entries = [...job.timeline.entries];
      if (!["queued","running","cancelling"].includes(job.status)) {
        entries.push({id:"finish", time:job.finished_at, label:"任务结束", text:job.message || statusLabel(job.status)});
      }
      parts.logs.update(entries, job.timeline.older_omitted);
      parts.timing.textContent = executionTiming(job);
      const key = JSON.stringify([job.status, job.message, job.has_package, job.failure, job.agent_report, job.cleanup]);
      if (parts.statusKey === key) return;
      parts.statusKey = key;
      parts.meta.replaceChildren(badge(job.status), node("span", dateText(job.created) + " · " + job.id, "muted"));
      parts.incident.replaceChildren();
      parts.incident.hidden = !(job.failure || job.cleanup);
      if (job.failure) {
        parts.incident.append(node("strong", job.failure_phase ? "失败阶段 · " + job.failure_phase : "失败原因"),
          node("p", job.failure));
        if (job.agent_report) parts.incident.append(node("p", "Agent 回报 · " + job.agent_report));
      }
      if (job.cleanup) parts.incident.append(node("p", "清理结果 · " + job.cleanup));
      parts.request.querySelector("p").textContent = job.task;
      const actions = parts.actions;
      actions.replaceChildren();
      for (const [eligible, text, verb] of [
        [["queued", "running"].includes(job.status), "取消任务", "cancel"],
        [job.status === "cleanup-required" && account.role === "admin", "重试远程清理", "cleanup"],
      ]) if (eligible) {
        actions.append(button(text, async () => {
          try { await api("jobs/" + id + "/" + verb, "POST"); await refresh(); }
          catch (error) { actions.append(node("p", error.message, "status error")); }
        }));
      }
      if (job.has_package) {
        const link = node("a", "下载已验证复现包", "download");
        link.href = "/control/api/jobs/" + encodeURIComponent(id) + "/package";
        link.download = "";
        actions.append(link);
      }
    } catch (error) {
      if (seq === detailSeq && details.dialog.open) status(parts.notice, error.message, true);
    }
  }

  function showJob(row) {
    selectedJob = row.id;
    return renderJob(row.id, row.title, true);
  }

  const records = collection(["任务", "状态", "创建时间", "操作"], {
    searchLabel: "搜索任务名称、编号或算力",
    searchText: item => [item.title, item.id, item.context, item.task, statusLabel(item.status)].join(" "),
    empty: "暂无 dsh 任务",
    cells: item => {
      const task = node("div", undefined, "task-cell");
      const title = node("strong", item.title);
      title.title = item.title;
      task.append(title, node("small", item.context || String(item.id), "muted"));
      if (item.message && ["failed","incomplete","cleanup-required"].includes(item.status)) {
        const reason = node("small", item.message, "task-failure");
        reason.title = item.message;
        task.append(reason);
      }
      return [task, badge(item.status), dateText(item.created), button("查看", () => showJob(item))];
    },
  });
  page.insertBefore(records.element, details.dialog);
  let jobs = [];
  let previous = "";
  let running = false;
  refresh = async () => {
    if (running || version !== cycle) return;
    running = true;
    try {
      const rows = await api("jobs?tool=" + tool);
      if (version !== cycle) return;
      const snapshot = JSON.stringify(rows);
      if (snapshot !== previous) {
        previous = snapshot;
        jobs = rows.map(item => {
          const title = item.subject || (item.kind === "probe" ? "SSH 连通性检查" :
            tool === "model" ? "未登记模型" : "未登记算子");
          return {...item, title,
            context: item.nodes.map(n => n.name + (n.cards.length ? " · 卡 " + n.cards.join(",") : "")).join(" · ")};
        });
        records.update(jobs);
      }
      if (selectedJob && details.dialog.open) await renderJob(selectedJob);
    } finally { running = false; }
  };
  await refresh();
  if (version === cycle) {
    monitor = setInterval(() => {
      if (!document.hidden && page.isConnected) refresh().catch(() => {});
    }, 4500);
    if (initialJob) requestAnimationFrame(() => {
      if (version === cycle && page.isConnected) showJob(jobs.find(item => item.id === initialJob) || {id: initialJob});
    });
  }
  return page;
}

function hopEditor(initial = {}, title = "目标机") {
  const section = node("fieldset");
  section.append(node("legend", title));
  const privateKey = field("粘贴 SSH 私钥", "hop-key", {
    multiline: 2, placeholder: initial.host ? "留空保留原凭据" : "粘贴包含 BEGIN 和 END 的全文",
  });
  const pastedKey = privateKey.querySelector("textarea");
  pastedKey.spellcheck = false;
  pastedKey.setAttribute("autocomplete", "off");
  const keyFile = field("SSH 私钥文件", "", {type: "file"});
  const fileInput = keyFile.querySelector("input");
  fileInput.removeAttribute("name");
  const fileControls = node("div", undefined, "hop-key-file");
  const clear = button("清除文件", () => {
    fileInput.value = "";
    clear.hidden = true;
    fileInput.focus();
  });
  clear.hidden = true;
  fileInput.addEventListener("change", () => { clear.hidden = !fileInput.files.length; });
  fileControls.append(keyFile, clear);
  const keyFields = node("div", undefined, "hop-key-fields");
  keyFields.append(fileControls, privateKey, node("p", "选择文件、粘贴未加密私钥或填写 SSH 密码，三选一。", "field-help"));
  section.append(fields(
    field("主机地址", "hop-host", {value: initial.host, required: true}),
    field("SSH 端口", "hop-port", {value: initial.port || 22, type: "number", required: true}),
    field("SSH 用户", "hop-user", {value: initial.user, required: true}),
    field("SSH 密码", "hop-password", {type: "password", placeholder: initial.host ? "留空保留原凭据" : ""}),
    keyFields,
  ));
  const advanced = node("details");
  advanced.append(node("summary", "SSH 主机指纹（可选）"),
    field("指定 SHA256 指纹", "hop-fp", {placeholder: initial.host_key || "首次连接时自动记录"}));
  section.append(advanced);
  async function values() {
    const value = name => section.querySelector("[name=hop-" + name + "]").value.trim();
    const host = value("host");
    const fingerprint = value("fp");
    const address = {host, port: Number(value("port")), user: value("user"),
      ...(fingerprint && {host_key: fingerprint})};
    const password = section.querySelector("[name=hop-password]").value;
    const file = fileInput.files[0];
    let key = pastedKey.value.trim();
    const context = title + " " + host + "：";
    if ([password, file, key].filter(Boolean).length > 1) {
      throw new Error(context + "SSH 密码、私钥文件和粘贴的私钥只能使用一种。");
    }
    if (file) {
      if (file.size > 32768) throw new Error(context + "私钥文件不能超过 32 KiB。");
      try { key = (await file.text()).trim(); }
      catch { throw new Error(context + "无法读取私钥文件，请重新选择。"); }
      const header = key.match(/^-----BEGIN ((?:OPENSSH |RSA |EC )?PRIVATE KEY)-----\r?\n/);
      if (!header || !key.endsWith("\n-----END " + header[1] + "-----")) {
        throw new Error(context + "请选择 OpenSSH 或 PEM 格式的 SSH 私钥文件。");
      }
    }
    key = key.replace(/\r\n/g, "\n");
    if (key.length >= 32768) throw new Error(context + "私钥内容不能超过 32767 个字符。");
    return {
      ...address, ...(password && {password}), ...(key && {private_key: key + "\n"}),
    };
  }
  return {section, values};
}

function hostEditor(initial = {}) {
  const section = node("fieldset");
  section.append(node("legend", initial.name || "算力配置"));
  const name = field("算力名称", "host-name", {value: initial.name, required: true});
  const cards = field("授权设备范围", "cards", {value: initial.cards?.join(","), required: true, placeholder: "0-3,6"});
  section.append(fields(name, cards));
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
  const permissions = new Map();
  const permitted = node("fieldset");
  permitted.append(node("legend", "可用模块"));
  for (const [tool, title] of Object.entries(tools)) {
    const check = node("input");
    check.type = "checkbox";
    check.checked = initial.id ? initial.tools.includes(tool) : true;
    const label = node("label", undefined, "check");
    label.append(check, node("span", title));
    permitted.append(label);
    permissions.set(tool, check);
  }
  section.append(permitted);
  function input(wrapper) { return wrapper.querySelector("input,select").value.trim(); }
  async function values() {
    const config = {
      ...(initial.id && {id: initial.id}), name: input(name), cards: input(cards),
      ...(initial.id && {machine_id: initial.machine_id, accelerator: initial.accelerator}),
      tools: [...permissions].filter(([, check]) => check.checked).map(([tool]) => tool),
    };
    const [targetConfig, ...jumpConfigs] = await Promise.all([target, ...jumps].map(hop => hop.values()));
    return {...config, target: targetConfig, jumps: jumpConfigs};
  }
  return {section, values};
}

const adminPages = {
  async usage(actions) {
    const page = node("div");
    actions.append(button("刷新统计", () => openView("usage")));
    const [managed, history] = await Promise.allSettled([api("usage"),
      fetch("/operator/api/usage", {cache:"no-store"}).then(r => {
        if (!r.ok) throw Error("HTTP " + r.status);
        return r.json();
      })]);
    const rows = [];
    if (managed.status === "fulfilled") {
      const {groups,archive} = managed.value;
      for (const tool of ["model","operator"]) {
        const g = groups[tool];
        rows.push([tools[tool], "dsh 执行记录", g.calls, g.tokens_in, g.tokens_out,
          [g.historical_steps && (g.historical_steps + " 次按历史完成步骤计"),
            g.missing_jobs && (g.missing_jobs + " 个任务无计量记录"),
            g.calls > g.reported && ((g.calls - g.reported) + " 次用量未完整回传")].filter(Boolean).join(" · ") || "已记录"]);
      }
      rows.push([tools.model,"历史交付报告",archive.calls,archive.tokens_in,archive.tokens_out,
        archive.reports + " 份有用量的报告" + (archive.unmetered ? " · " + archive.unmetered + " 份无用量" : "")]);
    } else page.append(node("p","dsh 与迁移交付统计读取失败，可刷新重试。","status error"));
    if (history.status === "fulfilled") {
      const t = history.value.totals;
      rows.push([tools.operator,"历史任务调用",t.jobs,t.tokens_in,t.tokens_out,
        t.priced_jobs ? "已定价部分 ¥" + Number(t.cost).toFixed(4) : "暂无已定价调用"]);
    } else page.append(node("p","历史算子调用统计读取失败，可刷新重试。","status error"));
    const summary = node("div",undefined,"resource-summary");
    for (const [col,label] of [[2,"调用次数"],[3,"输入 Token"],[4,"输出 Token"]]) {
      const card = panel();
      card.append(node("span", label, "muted"),node("strong", rows.length ?
        rows.reduce((n,row)=>n+row[col],0).toLocaleString("zh-CN") : "—"));
      summary.append(card);
    }
    page.append(summary);
    const detail = panel("按模块与来源");
    detail.append(table(["模块","数据来源","调用次数","输入 Token","输出 Token","计量说明"],rows),
      node("p","汇总仅包含有记录的用量。历史迁移取现存交付报告，历史算子按真实调用归集，已排除示例数据。","muted"));
    page.append(detail);
    if (history.status === "fulfilled") {
      const data = history.value;
      for (const [key, title, dimension] of [["by_task","历史算子按任务","title"],["by_kind","历史算子按调用类型","kind"],["by_day","历史算子按日期","day"]]) {
        const block = node("details", undefined, "panel");
        block.append(node("summary",title), table(["分组","调用次数","输入 Token","输出 Token","已定价费用"],
          data[key].map(row=>[row[dimension],row.jobs,row.tokens_in,row.tokens_out,row.priced_jobs ? "¥"+row.cost.toFixed(4) : "—"])));
        page.append(block);
      }
    }
    return page;
  },

  async hosts(pageActions) {
    const hosts = await api("hosts");
    const page = node("div");
    const current = panel("已登记算力");
    const notice = node("p", "", "status");
    const rows = [];
    const selected = new Map();
    const edit = drawer(page, "登记算力");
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
      const check = node("input");
      check.type = "checkbox";
      selected.set(host.id, check);
      const label = node("label", undefined, "check");
      label.append(check, node("strong", host.name));
      const identity = node("div", undefined, "node-identity");
      identity.append(label, node("small", (host.accelerator === "metax" ? "沐曦 GPU" : "昇腾 NPU") +
        " · " + (host.jumps.length + 1) + " 段 SSH", "muted"));
      const actions = node("div", undefined, "actions");
      actions.append(button("编辑", () => {
        entries = []; editors.replaceChildren(); add(host); edit.title("编辑算力"); edit.dialog.showModal();
      }), button("删除", async () => {
        if (!window.confirm("删除算力 " + host.name + "？")) return;
        try { await api("hosts/" + host.id, "DELETE"); openView("hosts"); }
        catch (error) { status(notice, error.message, true); }
      }, "text-action"));
      const permissions = node("div", undefined, "capabilities");
      for (const tool of host.tools) permissions.append(node("span", tools[tool]));
      rows.push([identity, host.cards.join(", "), permissions, actions]);
    }
    const list = table(["算力节点", "设备编号", "可用模块", "操作"], rows, "暂无登记算力");
    const hostActions = node("div", undefined, "host-actions");
    current.append(list, hostActions);
    hostActions.append(button("检查连接与设备", async () => {
      const ids = [...selected.entries()].filter(([, check]) => check.checked).map(([id]) => id);
      if (!ids.length) return status(notice, "请先选中算力", true);
      try {
        const job = await api("probe", "POST", {hosts: ids});
        await openView("model", "records", job.id);
      } catch (error) { status(notice, error.message, true); }
    }), notice);
    form.append(editors, button("添加一台算力", () => add({})));
    formSubmit(form, "保存这一批算力", async () => {
      if (!entries.length) throw new Error("请先添加或编辑算力");
      const hosts = await Promise.all(entries.map(editor => editor.values()));
      await api("hosts", "PUT", hosts);
      await openView("hosts");
    });
    edit.body.append(form);
    pageActions.append(button("登记算力", () => {
      entries = []; editors.replaceChildren(); add({}); edit.title("登记算力"); edit.dialog.showModal();
    }, "primary"));
    const summary = node("div", undefined, "resource-summary");
    for (const [title, count] of [["登记节点", hosts.length], ["可分配设备", hosts.reduce((sum,h)=>sum+h.cards.length,0)],
      ["多跳连接", hosts.filter(h=>h.jumps.length).length]]) {
      const metric = panel();
      metric.append(node("span",title,"muted"),node("strong",String(count)));
      summary.append(metric);
    }
    page.append(summary, current);
    return page;
  },

  async providers() {
    const data = await api("providers");
    const page = node("div");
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

async function begin() {
  try {
    const setup = await api("setup");
    if (setup.required && !setup.legacy) return loginView(setup);
    try { workspace(await api("session")); }
    catch (error) {
      if (error.status !== 401) throw error;
      loginView(setup);
    }
  } catch (error) {
    status(byId("entry-status"), error.message, true);
  }
}
void begin();

import {badge, button, node, panel, statusLabel} from "./workspace-ui.js";

const active = status => ["queued", "running", "cancelling"].includes(status);

function duration(seconds) {
  const minutes = Math.ceil(Math.max(0,seconds) / 60);
  if (minutes < 1) return "不到 1 分钟";
  if (minutes < 60) return minutes + " 分钟";
  return Math.floor(minutes / 60) + " 小时 " + minutes % 60 + " 分钟";
}

export function migrationBoard({openJob}) {
  const section = node("section", undefined, "migration-board");
  const search = node("input");
  search.type = "search";
  search.placeholder = "搜索模型或任务编号";
  search.setAttribute("aria-label", search.placeholder);
  const filter = node("select");
  filter.setAttribute("aria-label", "按状态筛选");
  for (const [value,label] of [["active","进行中"],["all","全部任务"],["closed","已结束"]]) {
    const option = node("option",label);
    option.value = value;
    filter.append(option);
  }
  filter.value = "all";
  const count = node("span", "等待加载", "muted");
  const toolbar = node("header", undefined, "migration-filters");
  toolbar.append(search, filter, count);
  const stack = node("div", undefined, "migration-stack");
  const info = node("p", "", "status");
  info.setAttribute("role","status");
  const more = button("显示更多", () => { limit += 10; draw(); });
  section.append(toolbar, stack, info, more);
  let rows = [], snapshot, limit = 10;
  const cards = new Map();

  function draw() {
    const query = search.value.trim().toLowerCase();
    count.textContent = `进行中 ${rows.filter(r => active(r.status)).length} · 已结束 ${rows.filter(r => !active(r.status)).length}`;
    const matches = rows.filter(r => [r.id,r.subject].some(s => s.toLowerCase().includes(query)) &&
      (filter.value === "all" || (filter.value === "active" ? active(r.status) : !active(r.status))));
    let cursor = stack.firstChild;
    const visible = new Set(matches.slice(0,limit).map(job => job.id));
    for (const [id, entry] of cards) {
      if (!visible.has(id)) { entry.card.remove(); cards.delete(id); }
    }
    for (const job of matches.slice(0,limit)) {
      let entry = cards.get(job.id);
      if (!entry) {
        entry = {card: panel(), data: ""};
        entry.card.classList.add("migration-card");
        cards.set(job.id, entry);
      }
      const key = JSON.stringify(job);
      if (key !== entry.data) {
        entry.data = key;
        updateCard(entry.card,job);
      }
      if (cursor && cursor.parentNode !== stack) cursor = stack.firstChild;
      if (entry.card !== cursor) stack.insertBefore(entry.card,cursor);
      cursor = entry.card.nextSibling;
    }
    more.hidden = matches.length <= limit;
    info.textContent = matches.length ? "" : "所选条件下暂无迁移任务";
  }

  function updateCard(card, job) {
    const top = node("header", undefined, "migration-card-head");
    const name = node("div");
    name.append(node("h2", job.subject || "未登记模型"), node("small",job.id,"muted"));
    const actions = node("div",undefined,"actions");
    actions.append(badge(job.status),button("查看执行日志", () => openJob(job.id)));
    top.append(name,actions);
    const detail = node("div", undefined, "migration-card-meta");
    const stage = job.phase && active(job.status) ? "当前阶段 " + job.phase :
      job.phase ? "最后记录 " + job.phase : statusLabel(job.status);
    detail.append(node("strong",stage));
    if (job.route) detail.append(node("span",job.route === "replay" ? "历史方案复现" : "Agent 适配","muted"));
    if (job.status === "running") {
      if (job.eta?.seconds !== undefined && job.eta.seconds !== null) {
        const estimate = node("span",`预计剩余约 ${duration(job.eta.seconds)}（${job.eta.samples} 次同类成功任务）`);
        estimate.title = "同模型、任务要求、运行环境和阶段的历史剩余耗时中位数";
        detail.append(estimate);
      } else detail.append(node("span",job.eta ? "已超过历史耗时参考" : "历史样本不足，暂无法估算剩余时间","muted"));
      if (job.deadline) {
        const seconds = job.deadline - Date.now()/1000;
        detail.append(node("span",seconds <= 0 ? "已到任务时限" : "距超时 " + duration(seconds),"muted"));
      }
    }
    const steps = node("ol", undefined, "migration-steps");
    for (const phase of job.phases) {
      const step = node("li", phase.label, phase.state);
      if (phase.state === "active") step.setAttribute("aria-current","step");
      if (phase.entered_at) step.title = "已进入 · " + new Date(phase.entered_at*1000).toLocaleString("zh-CN");
      steps.append(step);
    }
    card.replaceChildren(top,detail);
    if (steps.children.length) card.append(steps);
    if (job.note || job.message) {
      card.append(node("p",job.message || job.note,"migration-note"));
    }
  }

  for (const [control,event] of [[search,"input"],[filter,"change"]]) {
    control.addEventListener(event,() => { limit = 10; draw(); });
  }
  return {section, update(data) {
    const key = JSON.stringify(data);
    if (key === snapshot) return;
    snapshot = key;
    rows = [...data].sort((a,b) => Number(active(b.status))-Number(active(a.status)) || b.created-a.created);
    draw();
  }, error(message) {
    info.textContent = message;
    snapshot = null;
  }};
}

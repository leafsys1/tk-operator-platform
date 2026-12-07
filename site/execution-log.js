import {button, node, panel} from "./workspace-ui.js";

const clock = new Intl.DateTimeFormat("zh-CN", {hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"});

export function executionLog() {
  const card = panel();
  card.classList.add("execution-log");
  const toolbar = node("header", undefined, "log-toolbar");
  const follow = button("跳到最新", () => {
    following = true;
    scroll.scrollTop = scroll.scrollHeight;
    refreshFollow();
  });
  const activity = node("span", undefined, "muted");
  const controls = node("div", undefined, "actions");
  controls.append(activity, follow);
  toolbar.append(node("h2", "执行日志"), controls);
  const labels = node("div", undefined, "log-grid log-labels");
  labels.setAttribute("aria-hidden", "true");
  labels.append(node("span", "时间"), node("span", "阶段 / 事件"), node("span", "内容"));
  const scroll = node("div", undefined, "log-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("aria-label", "执行日志，可滚动阅读");
  card.append(toolbar, labels, scroll);
  let following = true;
  let rows = new Map();
  function refreshFollow() {
    activity.textContent = following ? "跟踪最新" : "已暂停跟踪";
  }
  scroll.addEventListener("scroll", () => {
    following = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop <= 8;
    refreshFollow();
  }, {passive:true});
  refreshFollow();

  function line(entry) {
    const row = node("div", undefined, "log-grid log-entry");
    const t = node("time", entry.time ? clock.format(entry.time) : "—");
    if (entry.time) {
      t.dateTime = new Date(entry.time).toISOString();
      t.title = new Date(entry.time).toLocaleString("zh-CN", {hour12:false});
    } else t.title = "旧日志未记录时间";
    const category = node("span", entry.label, "log-category");
    if (["Agent 介入","复现历史方案","独立复验","归档交付物","任务结束","失败原因","Agent 异常","Agent 回报"].includes(entry.label)) {
      category.classList.add("log-milestone");
    }
    let content = node("span", entry.text);
    if (entry.detail) {
      content = node("details", undefined, "log-extra");
      content.append(node("summary", entry.text), node("pre", entry.detail));
    }
    row.append(t, category, content);
    return row;
  }

  let previous;
  return {card, update(entries, olderOmitted) {
    const snapshot = JSON.stringify([entries, olderOmitted]);
    if (snapshot === previous) return;
    previous = snapshot;
    const anchor = following ? null : Array.from(rows.values()).find(
      row => row.offsetTop + row.offsetHeight > scroll.scrollTop);
    const delta = anchor ? scroll.scrollTop - anchor.offsetTop : scroll.scrollTop;
    const next = new Map();
    for (const entry of entries) {
      // An incomplete last line can acquire more text at the same offset.
      const key = JSON.stringify(entry);
      next.set(key, rows.get(key) || line(entry));
    }
    for (const [key, row] of rows) if (!next.has(key)) row.remove();
    scroll.querySelector(".log-placeholder")?.remove();
    if (olderOmitted) scroll.prepend(node("p", "仅显示最近 1000 条事件", "log-placeholder muted"));
    if (!entries.length) scroll.append(node("p", "等待执行输出", "log-placeholder muted"));
    let cursor = scroll.querySelector(".log-placeholder")?.nextSibling ?? scroll.firstChild;
    if (cursor?.classList.contains("log-placeholder")) cursor = null;
    for (const row of next.values()) {
      if (row !== cursor) scroll.insertBefore(row, cursor);
      cursor = row.nextSibling;
    }
    rows = next;
    if (following) scroll.scrollTop = scroll.scrollHeight;
    else scroll.scrollTop = anchor?.isConnected ? anchor.offsetTop + delta : delta;
  }};
}

export function executionTiming(job) {
  const live = ["queued","running","cancelling"].includes(job.status);
  const now = Date.now();
  const duration = milliseconds => {
    const seconds = Math.max(0, Math.floor(milliseconds / 1000));
    return (seconds >= 3600 ? Math.floor(seconds / 3600) + " 小时 " : "") +
      Math.floor(seconds / 60) % 60 + " 分 " + seconds % 60 + " 秒";
  };
  const stage = live ? job.status === "queued" ? "排队等待" : job.timeline.stage || "等待阶段事件" : null;
  const labels = [];
  if (stage) labels.push("当前阶段 " + stage);
  const end = live ? now : job.finished_at;
  if (end && job.created) {
    labels.push((job.timeline.started_at ? "执行耗时 " : "自提交起 ") +
      duration(end - (job.timeline.started_at || job.created * 1000)));
  }
  if (live && job.deadline) {
    labels.push("距任务超时 " + duration(job.deadline * 1000 - now));
    labels.push("预计完成时间暂无");
  }
  return labels.join(" · ");
}

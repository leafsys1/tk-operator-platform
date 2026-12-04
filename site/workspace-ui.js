export function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

export function button(text, handler, className) {
  const element = node("button", text, className);
  element.type = "button";
  element.addEventListener("click", handler);
  return element;
}

export function panel(title) {
  const element = node("section", undefined, "panel");
  if (title) element.append(node("h2", title));
  return element;
}

export const stateNames = {
  queued: "排队中", running: "执行中", cancelling: "正在取消", cancelled: "已取消",
  succeeded: "已完成", ok: "已通过", failed: "失败", interrupted: "已中断",
  incomplete: "部分节点缺少执行记录", "cleanup-required": "待清理", draft: "草稿",
  archived: "已归档", migrated: "已迁移",
};
export function statusLabel(state) {
  return stateNames[state] || state || "—";
}

export function badge(state) {
  const kind = ({succeeded: "positive", ok: "positive", migrated: "positive", running: "active",
    queued: "active", failed: "negative", incomplete: "negative", "cleanup-required": "negative"})[state] || "neutral";
  return node("span", statusLabel(state), "status-pill " + kind);
}

export function dateText(value) {
  if (!value) return "—";
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return Number.isNaN(date.valueOf()) ? "—" : date.toLocaleString("zh-CN", {hour12: false});
}

export function table(columns, rows, empty = "暂无记录") {
  const wrap = node("div", undefined, "table-scroll");
  const grid = node("table", undefined, "data-table");
  const header = grid.createTHead().insertRow();
  for (const title of columns) {
    const field = node("th", title);
    field.scope = "col";
    header.append(field);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const value of row) {
      const cell = line.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value ?? "—";
    }
  }
  if (!rows.length) {
    const placeholder = body.insertRow().insertCell();
    placeholder.colSpan = columns.length;
    placeholder.className = "empty-row";
    placeholder.textContent = empty;
  }
  wrap.append(grid);
  return wrap;
}

export function collection(columns, {searchLabel, searchText, cells, empty, filters = []}) {
  const element = node("section");
  const card = panel("任务列表");
  const toolbar = node("div", undefined, "record-toolbar");
  const search = node("input");
  search.type = "search";
  search.placeholder = searchLabel;
  search.setAttribute("aria-label", searchLabel);
  toolbar.append(search);
  for (const filter of filters) toolbar.append(filter.input);
  const content = node("div");
  const pages = node("div", undefined, "record-pages");
  const summary = node("span", undefined, "muted");
  summary.setAttribute("aria-live", "polite");
  const before = button("上一页", () => { page--; draw(); });
  const after = button("下一页", () => { page++; draw(); });
  const actions = node("div", undefined, "actions");
  actions.append(before, after);
  pages.append(summary, actions);
  card.append(content, pages);
  element.append(toolbar, card);
  let items = [];
  let page = 1;
  const size = 15;
  function draw() {
    const query = search.value.trim().toLocaleLowerCase();
    const matches = items.filter(item =>
      searchText(item).toLocaleLowerCase().includes(query) &&
      filters.every(filter => filter.match(item, filter.input.value))
    );
    const last = Math.max(1, Math.ceil(matches.length / size));
    page = Math.max(1, Math.min(page, last));
    const start = (page - 1) * size;
    content.replaceChildren(table(columns, matches.slice(start, start + size).map(cells),
      query ? "没有匹配的记录" : empty));
    summary.textContent = matches.length ? `共 ${matches.length} 条 · 第 ${page} / ${last} 页` : "共 0 条";
    before.disabled = page <= 1;
    after.disabled = page >= last;
  }
  function reset() { page = 1; draw(); }
  search.addEventListener("input", reset);
  for (const filter of filters) filter.input.addEventListener("change", reset);
  return {element, update(rows) { items = rows; draw(); }};
}

let dialogCount = 0;
export function drawer(owner, title) {
  const dialog = node("dialog", undefined, "workspace-drawer");
  const heading = node("h2", title);
  heading.id = "drawer-title-" + ++dialogCount;
  dialog.setAttribute("aria-labelledby", heading.id);
  const header = node("div", undefined, "drawer-header");
  header.append(heading, button("关闭", () => dialog.close()));
  const body = node("div", undefined, "drawer-body");
  dialog.append(header, body);
  owner.append(dialog);
  return {dialog, body, title(value) { heading.textContent = value; }};
}

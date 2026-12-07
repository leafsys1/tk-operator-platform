import {badge, button, dateText, node, panel, statusLabel, table} from "./workspace-ui.js";

export function workbenchSummary({mode, navigate, openJob, archive}) {
  const section = node("section", undefined, "workbench-summary");
  const content = node("div");
  const notice = node("p", "正在读取任务数据…", "status");
  notice.setAttribute("role", "status");
  section.append(notice, content);
  let previous;
  const actions = (...buttons) => {
    const group = node("div", undefined, "actions");
    group.append(...buttons);
    return group;
  };
  function jobRows(rows) {
    return rows.map(job => [job.subject || "未登记名称", badge(job.status),
      job.phase || (job.status === "queued" ? "等待调度" : "—"),
      dateText(job.created), button("查看日志", () => openJob(job.id))]);
  }
  function packages(rows) {
    return rows.map(item => {
      const link = node("a", "下载复现包");
      link.href = "/control/api/jobs/" + encodeURIComponent(item.job_id) + "/package";
      link.download = "";
      return [item.subject, "通过独立复验", dateText(item.created),
        actions(link, button("执行证据", () => openJob(item.job_id)))];
    });
  }
  return {section, update(data) {
    notice.textContent = "";
    notice.classList.remove("error");
    const key = JSON.stringify(data);
    if (key === previous) return;
    previous = key;
    const parts = [];
    if (mode === "overview") {
      const total = Object.values(data.counts).reduce((sum,n) => sum+n,0);
      const counters = node("div", undefined, "workbench-counters");
      for (const [label, count, hint] of [
        ["任务总数",total,"正式任务 · 不含 SSH 检查"],
        ["等待运行",data.counts.queued || 0,"等待调度"],
        ["正在执行",(data.counts.running || 0) + (data.counts.cancelling || 0),"含正在取消"],
        ["执行完成",data.counts.succeeded || 0,`${data.packages.length} 个可下载复现包`],
      ]) {
        const card = panel();
        card.append(node("span",label,"muted"),node("strong",String(count)),node("small",hint,"muted"));
        counters.append(card);
      }
      parts.push(counters);
      const operations = actions(button("新建任务", () => navigate("create"), "primary"),
        button("执行记录", () => navigate("records")));
      if (archive) operations.append(button("历史算子任务", archive));
      if (total) {
        const results = Object.entries(data.counts).map(([status,count]) => `${statusLabel(status)} ${count}`);
        operations.prepend(node("span",results.join(" · "),"muted"));
      }
      parts.push(operations);
    }
    if (mode === "tests") {
      const card = panel("dsh 独立复验与交付");
      card.append(table(["算子","验证结论","创建时间","证据"],packages(data.packages.slice(0,10)),
        "暂无可下载的 dsh 已验证交付包"));
      if (data.packages.length > 10) card.append(button("查看其余执行记录", () => navigate("records")));
      parts.push(card);
    } else {
      const card = panel(mode === "stages" ? "dsh 执行阶段" : "近期任务");
      card.append(table(["任务","状态","最近阶段","创建时间","操作"],jobRows(data.recent),
        "还没有提交过此模块的正式任务"));
      if (mode === "stages") card.append(button("查看全部执行记录", () => navigate("records")));
      parts.push(card);
    }
    content.replaceChildren(...parts);
  }, error(error) {
    notice.classList.add("error");
    notice.textContent = previous ? "刷新失败，暂时显示上一次的数据 · " + error.message :
      "任务数据加载失败 · " + error.message;
  }};
}

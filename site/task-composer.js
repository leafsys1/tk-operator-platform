import {button, node} from "./workspace-ui.js";

export function taskComposer(tool, {seed = "", instruction = "", api, submitted, manage}) {
  const model = tool === "model";
  const form = node("form", undefined, "task-composer panel");
  const identity = node("section", undefined, "compose-section");
  identity.append(node("h2", "任务定义"));
  function text(label, value, placeholder, rows, maxLength) {
    const wrap = node("label", label);
    const input = node("textarea");
    Object.assign(input, {value, placeholder, rows, maxLength, required:true});
    wrap.append(input);
    identity.append(wrap);
    return input;
  }
  const subject = text(model ? "模型名称 / 仓库 ID" : "算子名称", seed,
    model ? "输入模型仓库 ID，多个模型可分行填写" : "例如 RMSNorm", 2, 512);
  subject.name = "subject";
  if (model) {
    const examples = node("div", undefined, "compose-examples");
    for (const [label, id] of [["Qwen2.5", "Qwen/Qwen2.5-0.5B-Instruct"], ["bge-small-zh", "BAAI/bge-small-zh-v1.5"],
      ["wavlm-base", "microsoft/wavlm-base-plus"], ["YOLO11", "AI-ModelScope/YOLO11"]]) {
      examples.append(button(label + " +", () => {
        const items = new Set(subject.value.split(/[\n,，、]/).map(s=>s.trim()).filter(Boolean));
        items.add(id);
        subject.value = [...items].join("\n");
        sync();
      }));
    }
    identity.append(examples);
  }
  const task = text("任务要求", instruction, model ? "填写目标框架、适配要求和验收条件" : "填写输入形状、精度要求和性能目标", 3, 15000);
  task.name = "task";
  const resources = node("section", undefined, "compose-section compute-section");
  const head = node("div", undefined, "compose-heading");
  const reload = button("刷新算力", load);
  head.append(node("h2", "执行算力"), reload);
  const quota = node("p", "正在读取算力…", "muted");
  const options = node("div", undefined, "device-list");
  const notice = node("div", undefined, "compute-notice");
  resources.append(head, quota, options, notice);
  const footer = node("footer", undefined, "compose-footer");
  const summary = node("span", "", "selection-total");
  summary.setAttribute("aria-live", "polite");
  const submit = node("button", "提交任务", "primary");
  submit.type = "submit";
  footer.append(summary, submit);
  const feedback = node("p", "", "status");
  feedback.setAttribute("role", "status");
  form.append(identity, resources, footer, feedback);

  let allocation, busy = false, loading = false;
  let picks = [];
  function selected() {
    return picks.filter(p => p.input.checked);
  }
  function sync() {
    const chosen = selected();
    const machines = new Set(chosen.map(p => p.id)).size;
    summary.textContent = '已选 ' + machines + ' 台机器 · ' + chosen.length + ' 张卡';
    for (const p of picks) p.input.disabled = busy || loading || !p.free ||
      (!p.input.checked && chosen.length >= (allocation?.available || 0));
    submit.disabled = busy || loading || !allocation || !chosen.length || chosen.length > allocation.available ||
      !task.value.trim() || !subject.value.trim() || subject.value.length > 512;
    reload.disabled = busy || loading;
  }
  function draw(keep) {
    picks = [];
    options.replaceChildren();
    notice.replaceChildren();
    const {inventory, available, npu_limit, in_use, state} = allocation;
    quota.textContent = '共享授权 ' + npu_limit + ' 张 · 在用 ' + in_use + ' 张 · 可选 ' + available + ' 张';
    for (const host of inventory) {
      const group = node("fieldset", undefined, "device-group");
      group.append(node("legend", host.name));
      const chips = node("div", undefined, "device-chips");
      for (const card of host.cards) {
        const label = node("label", undefined, "device-chip");
        const input = node("input");
        input.type = "checkbox";
        const free = state === "licensed" && available > 0 && host.free.includes(card);
        input.checked = free && keep.has(host.id + "/" + card) && selected().length < available;
        input.setAttribute("aria-label", host.name + " · 卡 " + card);
        label.append(input, node("span", "卡 " + card + (!host.free.includes(card) ? " · 占用" : "")));
        chips.append(label);
        picks.push({input, id:host.id, card, free});
      }
      group.append(chips);
      options.append(group);
    }
    let message = "";
    if (state !== "licensed") message = "当前授权卡数为 0，导入有效 License 后可选择设备。";
    else if (!inventory.length) message = "此模块尚未分配算力节点。";
    else if (!available || !picks.some(p=>p.free)) message = "当前没有可分配的卡。任务释放资源后可刷新。";
    if (message) {
      notice.append(node("span", message));
      if (manage && (state !== "licensed" || !inventory.length)) notice.append(button(
        state !== "licensed" ? "查看授权" : "查看资源池", () => manage(state !== "licensed" ? "license" : "hosts")));
    }
  }
  async function load() {
    loading = true;
    sync();
    const keep = new Set(selected().map(p=>p.id + "/" + p.card));
    try {
      allocation = await api("resources?tool=" + tool);
      draw(keep);
    } catch (e) {
      allocation = null;
      quota.textContent = "算力读取失败，请刷新重试";
      notice.textContent = e.message;
      options.replaceChildren();
      picks = [];
    } finally { loading = false; sync(); }
  }
  form.addEventListener("input", sync);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const grouped = new Map();
    for (const {id,card} of selected()) {
      if (!grouped.has(id)) grouped.set(id, []);
      grouped.get(id).push(card);
    }
    busy = true;
    sync();
    try {
      const title = subject.value.trim();
      const job = await api("jobs", "POST", {tool, subject:title, task:title + "\n\n" + task.value.trim(),
        nodes:[...grouped].map(([host_id,cards])=>({host_id,cards:cards.join(",")}))});
      feedback.classList.remove("error");
      feedback.textContent = "任务已提交";
      await submitted(job);
      subject.value = task.value = "";
      for (const p of picks) p.input.checked = false;
      await load();
    } catch(e) {
      feedback.classList.add("error");
      feedback.textContent = e.message;
      if (e.status === 409) await load();
    } finally { busy = false; sync(); }
  });
  void load();
  return form;
}

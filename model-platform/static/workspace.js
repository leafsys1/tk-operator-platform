export function mountModel(root, actions) {
  const managed = Boolean(actions);
  const parked = document.createDocumentFragment();
  const $ = id => root.getElementById(id) || parked.getElementById(id);
  const pages = new Map(Array.from(root.querySelectorAll("[data-model-page]"),
    page => [page.dataset.modelPage, page]));
  let activePage;
  let detailRequest = 0;
  const scope = root;
  const body = managed ? root.host : document.body;
  const timers = [];
  function workbench(action, models) { actions?.({action, models, tool: "model"}); }
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const ico = (name, cls = 'sm') =>
    `<svg class="icon ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const pad = n => String(n).padStart(2, '0');
  const shortName = n => String(n || '').split('/').pop();
  const glyph = n => (shortName(n).charAt(0) || 'M').toUpperCase();
  const isLive = s => s === 'running' || s === 'queued' || s === 'pending';
  const isTerminal = s => s === 'succeeded' || s === 'failed' || s === 'cancelled';
  const CAT_CN = {
    nlp: '自然语言处理', 'multi-modal': '多模态', audio: '语音',
    cv: '计算机视觉', 'scientific-computing': '科学计算'
  };
  const CAT_ORDER = ['nlp', 'multi-modal', 'audio', 'cv', 'scientific-computing'];
  const CAT_COLOR = {
    nlp: '#2f8f68', 'multi-modal': '#6889d8', audio: '#24a1a2',
    cv: '#b48b55', 'scientific-computing': '#8e76ba'
  };
  const STATUS_META = {
    succeeded: { cls: 'success', text: '已完成', cn: '已完成' },
    failed:    { cls: 'failed',  text: '未通过', cn: '未通过' },
    running:   { cls: 'running', text: '运行中', cn: '运行中' },
    queued:    { cls: 'pending', text: '排队中', cn: '排队中' },
    pending:   { cls: 'pending', text: '待开始', cn: '待开始' },
    incomplete: { cls: 'pending', text: '执行记录不完整', cn: '执行记录不完整' },
    interrupted: { cls: 'failed', text: '已中断', cn: '已中断' },
    cancelling: { cls: 'pending', text: '正在取消', cn: '正在取消' },
    'cleanup-required': { cls: 'pending', text: '待清理', cn: '待清理' },
    cancelled: { cls: 'pending', text: '已取消', cn: '已取消' }
  };
  const statusMeta = s => STATUS_META[s] || { cls: 'pending', text: s || '待命', cn: s || '待命' };
  const pill = s => {
    const m = statusMeta(s);
    return `<span class="status-pill ${m.cls}"><span class="bullet"></span>${esc(m.text)}</span>`;
  };

  async function getJSON(url) {
    const r = await fetch(url, { cache: 'no-store' });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    return d;
  }

  let toastTimer = null;
  function toast(msg) {
    $('toast-text').textContent = msg;
    $('toast').classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $('toast').classList.remove('show'), 2800);
  }
  function legacyCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.top = '-1000px';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  }
  function copyText(text) {
    if (!text) return;
    const ok = () => toast('已复制');
    const fail = () => toast('浏览器不允许复制，请手动选择');
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(ok, () => (legacyCopy(text) ? ok() : fail()));
    } else if (legacyCopy(text)) {
      ok();
    } else {
      fail();
    }
  }

  /* ========== 阶段定义（由 /api/phases 校正） ========== */
  let PHASES = [
    ['resolve', '解析模型'], ['match_recipe', '匹配配方'], ['prepare_env', '准备环境'],
    ['adapt', '执行适配'], ['validate_infer', '验证推理'], ['quality', '冒烟测试'],
    ['deliver', '归档交付']
  ];
  let PHASE_CN = {};
  function setPhases(list) {
    PHASES = list;
    PHASE_CN = {};
    list.forEach(([k, cn]) => { PHASE_CN[k] = cn; });
  }
  setPhases(PHASES);

  async function loadPhases() {
    try {
      const d = await getJSON('/api/phases');
      if (d && Array.isArray(d.phases) && d.phases.length === 7) {
        setPhases(d.phases.map(p => [p.key, p.cn]));
        renderPipeline();
        renderTasks();
        if (modalJobId) {
          const j = JOBS.find(x => x.job_id === modalJobId);
          if (j) fillModal(j, DETAILS[j.job_id] || []);
        }
      }
    } catch (e) { /* 用内置名称兜底 */ }
  }

  /* ========== 状态 ========== */
  let CUR = null;            // 当前关注的任务（日志面板跟随）
  let CUR_SEQ = 0;
  let DETAILS = {};          // job_id -> events
  let JOBS = [];
  let CORPUS = null;
  let DELIV = [];
  let CAP = null;
  let taskFilter = 'all', taskPage = 1, taskBusy = false;
  let covCat = 'all', covQ = '', covSort = 'default', covPage = 1;
  let delivQ = '', delivPage = 1;
  let modalJobId = null;
  let pollTimer = null;
  let autoFocused = false;
  const TASK_PAGE = 8, COV_PAGE = 10, DELIV_PAGE = 10;

  /* ========== 阶段与进度 ========== */
  function stageStates(events) {
    // 阶段状态按严重度累积：failed > warn > ok > running。
    // 例：quality 先 failed 再补 warn（错误分桶），阶段仍应显示为失败。
    const st = {}, RANK = { running: 0, ok: 1, warn: 2, failed: 3 };
    (events || []).forEach(e => {
      const p = e.phase;
      if (!p || RANK[e.status] === undefined) return;
      if (st[p] === undefined || RANK[e.status] > RANK[st[p]]) st[p] = e.status;
    });
    return st;
  }

  function pctOf(job, events) {
    if (!job) return 0;
    if (job.status === 'succeeded') return 100;
    const st = stageStates(events);
    const done = PHASES.filter(([k]) => st[k] === 'ok' || st[k] === 'warn').length;
    return Math.round(done * 100 / PHASES.length);
  }

  function routeText(route) {
    return route === 'replay' ? '① 复现包回放 · 命中历史配方，按原样重跑（不调用 Agent）'
         : route === 'agent'  ? '② Agent 适配 · 无复现包或回放失败，由 Agent 诊断并修复'
         : route === 'fast'   ? '① 完整匹配 · 复用已验证方案'
         : route === 'family' ? '② 同家族经验 · 参考已有方案'
         : route === 'slow'   ? '③ 首次迁移 · 画像 + NPU 探路'
         : '路径判定中';
  }

  function routeShort(route) {
    return route === 'replay' ? '① 复现包回放'
         : route === 'agent'  ? '② Agent 适配'
         : route === 'fast'   ? '① 复用已验证方案'
         : route === 'family' ? '② 同家族经验'
         : route === 'slow'   ? '③ 首次迁移探路'
         : '路径判定中';
  }

  /* 任务列表里的路线小标签：让人一眼看出这条到底调没调 Agent。
     注意：route 只是「跑之前的判定」，回放失败后升级到 Agent 的任务
     route 仍写着 replay —— 所以以结果里的 agent_used 为准。 */
  function actualPath(j) {
    try {
      const r = JSON.parse((j && j.result_json) || '{}') || {};
      if (r.agent_used) return 'agent';
    } catch (e) { /* ignore */ }
    return (j && j.route) || '';
  }

  function routeChip(j) {
    const route = actualPath(j);
    const base = 'display:inline-block;margin-top:3px;padding:1px 7px;border-radius:999px;'
      + 'font-size:11px;line-height:16px;font-weight:400;white-space:nowrap;';
    if (route === 'agent') {
      return `<span style="${base}color:#4b3fb0;background:rgba(101,87,210,.12);`
        + 'border:1px solid rgba(101,87,210,.28)">Agent 适配</span>';
    }
    if (route === 'replay') {
      return `<span style="${base}color:#2f6b57;background:rgba(47,143,104,.10);`
        + 'border:1px solid rgba(47,143,104,.25)">复现包回放</span>';
    }
    return '';
  }

  function phaseText(job) {
    if (!job) return '—';
    if (job.status === 'succeeded') return '全部阶段完成';
    if (job.status === 'queued') return '等待空闲卡';
    const cn = PHASE_CN[job.phase] || job.phase || '—';
    return job.status === 'failed' ? cn + ' · 未通过' : cn;
  }

  function pkgOf(job) {
    try {
      const r = JSON.parse(job.result_json || '{}') || {};
      if (r.package) return r.package;
    } catch (e) { /* ignore */ }
    return String(job.model || '').replace(/\//g, '-').toLowerCase();
  }

  function deliverRowHTML(job) {
    const pkg = pkgOf(job);
    if (!pkg) return '';
    // 与「交付产物」表保持一致：tar / 性能 / 镜像 三入口。
    // 性能与镜像是否有货，按交付目录里实际存在的文件判断（DELIV 由 /api/deliveries 提供）。
    const meta = (DELIV || []).find(x => x.package === pkg) || {};
    const hasPerf = !!meta['PERF_REPORT.md'];
    const hasImg = !!meta['weights_image.json'];
    return `<div class="deliver-row">
      <div class="dl-info"><b>交付包已生成</b><span class="mono">${esc(pkg)}.tar.gz</span></div>
      <div class="dl-cell">
        <a class="dl-btn" href="/api/download?package=${encodeURIComponent(pkg)}" download>
          ${ico('download')} 下载 tar</a>
        ${hasPerf ? `<a class="dl-btn ghost" target="_blank"
          href="/api/artifact?package=${encodeURIComponent(pkg)}&name=PERF_REPORT.md">性能</a>` : ''}
        ${hasImg ? `<button class="dl-btn ghost" type="button"
          data-img="${esc(pkg)}">镜像</button>` : ''}
      </div>
    </div>`;
  }

  /* ========== 镜像信息弹窗（全局事件委托，覆盖任务详情行与交付表） ========== */
  scope.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-img]');
    if (!btn) return;
    const pkg = btn.getAttribute('data-img');
    if (!pkg) return;
    try {
      const r = await fetch('/api/artifact?package=' + encodeURIComponent(pkg)
                            + '&name=weights_image.json');
      if (!r.ok) { toast('该包没有镜像清单'); return; }
      const d = await r.json();
      const lines = [];
      if (d.skipped || d.ok === false) {
        lines.push('本模型未生成权重镜像');
        lines.push('原因: ' + (d.reason || '未知'));
      } else {
        lines.push('模型镜像 · ' + d.size_mb + ' MB');
        lines.push('');
        lines.push('OBS 路径:');
        lines.push('  ' + d.obs);
        lines.push('');
        lines.push('镜像 tag:');
        lines.push('  ' + d.tag);
        lines.push('');
        lines.push('# 1) 从 OBS 下载');
        lines.push('obsutil cp ' + d.obs + ' .');
        lines.push('# 2) 加载镜像');
        lines.push(d.load_cmd);
        lines.push('# 3) 取出权重');
        lines.push(d.extract_cmd);
      }
      const txt = lines.join('\n');
      if (navigator.clipboard) {
        try { await navigator.clipboard.writeText(txt); } catch (err) {}
      }
      alert(txt + '\n\n（内容已尝试复制到剪贴板）');
    } catch (err) {
      toast('读取失败: ' + err.message);
    }
  });

  /* ========== 指标卡 / 导航计数 ========== */
  function renderStats() {
    const items = (CORPUS && CORPUS.items) || [];
    const migratedItems = items.filter(x => x.status === 'migrated');
    const migrated = (CORPUS && CORPUS.status_count &&
      typeof CORPUS.status_count.migrated === 'number')
      ? CORPUS.status_count.migrated
      : migratedItems.length;
    // 统计口径：只算已迁移成功的样本，失败样本不进入分子/分母
    const counted = migrated;
    const catCount = new Set(migratedItems.map(x => x.category)).size;

    $('stat-migrated').textContent = CORPUS ? migrated : '—';
    $('stat-migrated-note').innerHTML = CORPUS
      ? `<em>已记录</em> · 覆盖 ${catCount} 个模型分类`
      : '等待语料数据';
    $('stat-migrated-bar').style.width = counted ? '100%' : '0%';

    $('stat-coverage').innerHTML = counted
      ? '100<em>%</em>'
      : '—';
    $('stat-coverage-note').innerHTML = counted
      ? `<em>${counted} / ${counted}</em> · 仅统计已迁移样本`
      : '等待语料数据';
    $('stat-coverage-bar').style.width = counted ? '100%' : '0%';

    const live = JOBS.filter(j => isLive(j.status));
    const running = live.filter(j => j.status === 'running').length;
    const queued = live.filter(j => j.status === 'queued').length;
    $('stat-running').textContent = (JOBS.length || CORPUS) ? live.length : '—';
    $('stat-running-note').textContent = `运行中 ${running} · 排队 ${queued}`;
    $('stat-running-bar').style.width = Math.min(100, live.length * 12.5) + '%';

    const done = JOBS.filter(j => j.status === 'succeeded').length;
    $('stat-done').textContent = JOBS.length ? done : '—';
    $('stat-done-note').textContent = JOBS.length
      ? `最近 ${JOBS.length} 条任务中`
      : '最近 50 条任务中';
    $('stat-done-bar').style.width = JOBS.length
      ? Math.round(done * 100 / JOBS.length) + '%' : '0%';

    $('nav-task-count').textContent = JOBS.length || '—';
    $('nav-corpus-count').textContent = CORPUS ? migrated : '—';
    $('nav-deliv-count').textContent = DELIV.length || '—';
  }

  /* ========== 七步流程 ========== */
  function renderPipeline() {
    const job = CUR;
    const evs = job ? (DETAILS[job.job_id] || []) : [];
    const st = stageStates(evs);
    const firstPending = PHASES.findIndex(([k]) => !st[k]);
    const doneIdx = PHASES.map(([k], i) => (st[k] === 'ok' || st[k] === 'warn') ? i : -1)
      .filter(i => i >= 0);
    const lastDone = doneIdx.length ? Math.max.apply(null, doneIdx) : -1;

    $('pipeline-list').innerHTML = PHASES.map(([k, label], i) => {
      const s = st[k];
      let cls = '', sub = '等待执行';
      if (s === 'ok') { cls = 'done'; sub = '已完成'; }
      else if (s === 'warn') { cls = 'done'; sub = '已完成 · 有告警'; }
      else if (s === 'failed') { cls = 'failed'; sub = '未通过'; }
      else if (s === 'running') { cls = 'active'; sub = '正在执行'; }
      else if (i <= lastDone) { cls = 'done'; sub = '已完成'; }
      else if (job && job.status === 'succeeded') { cls = 'done'; sub = '已完成'; }
      else if (job && job.status === 'running' && i === firstPending) {
        cls = 'active nudge'; sub = '正在执行';
      }
      const sym = cls.indexOf('done') === 0 ? '✓'
                : cls.indexOf('failed') === 0 ? '!'
                : String(i + 1).padStart(2, '0');
      return `<div class="pipe-step ${cls}" title="${esc(label)}">
        <div class="step-number">${sym}</div>
        <div><b>${esc(label)}</b><span>${sub}</span></div>
      </div>`;
    }).join('');

    const pct = job ? pctOf(job, evs) : 0;
    $('pipeline-summary').textContent = job
      ? '当前任务：' + shortName(job.model)
      : '等待提交任务后展示各阶段进度。';
    $('pipe-route').textContent = job ? routeShort(job.route) : '未提交';
    $('pipe-progress-text').textContent = job
      ? (job.status === 'succeeded' ? '100% · 已完成' : pct + '% · ' + phaseText(job))
      : '0%';
    $('pipe-progress').style.width = pct + '%';

    const state = $('pipeline-state');
    if (!job) {
      state.className = 'status-pill pending';
      state.textContent = '待命';
    } else {
      const m = statusMeta(job.status);
      state.className = 'status-pill ' + m.cls;
      state.textContent = job.status === 'running' ? '执行中' : m.text;
    }
  }

  /* ========== 日志渲染 ========== */
  function logLineHTML(e) {
    const d = new Date((e.ts || 0) * 1000);
    const hh = pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
    const lv = e.status === 'failed' ? 'ERROR' : e.status === 'warn' ? 'WARN' : 'INFO';
    const cls = e.status === 'failed' ? 'error' : e.status === 'warn' ? 'warn' : '';
    return `<div class="log-line ${cls}"><time>${hh}</time>`
      + `<span class="lv ${cls}">${lv}</span>`
      + `<span class="msg">${esc(e.message || '')}</span></div>`;
  }

  function logText(events) {
    return (events || []).map(e => {
      const d = new Date((e.ts || 0) * 1000);
      const hh = pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
      const lv = e.status === 'failed' ? 'ERROR' : e.status === 'warn' ? 'WARN' : 'INFO';
      return `[${hh}] ${lv} ${e.message || ''}`;
    }).join('\n');
  }

  function appendLog(events) {
    const box = $('log-lines');
    if (!box) return;
    const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 24;
    (events || []).forEach(e => box.insertAdjacentHTML('beforeend', logLineHTML(e)));
    while (box.children.length > 500) box.removeChild(box.firstChild);
    if (atBottom) box.scrollTop = box.scrollHeight;
  }

  function renderLogPanel() {
    const job = CUR;
    if (!job) {
      $('log-model').textContent = '尚未提交任务';
      $('log-id').textContent = '—';
      $('log-route').textContent = '—';
      $('log-badge').className = 'status-pill pending';
      $('log-badge').innerHTML = '<span class="bullet"></span>待命';
      $('log-pct').textContent = '0%';
      $('log-bar').style.width = '0%';
      $('log-bar-wrap').classList.remove('failed');
      $('log-bar-wrap').setAttribute('aria-valuenow', '0');
      $('log-deliver').innerHTML = '';
      $('log-count').textContent = '';
      $('log-hint').textContent = '点日志行可复制该行';
      $('log-detail').disabled = true;
      return;
    }
    const evs = DETAILS[job.job_id] || [];
    const pct = pctOf(job, evs);
    const m = statusMeta(job.status);
    $('log-model').textContent = job.model || '—';
    $('log-id').textContent = job.job_id || '—';
    $('log-route').textContent = routeText(job.route);
    $('log-badge').className = 'status-pill ' + m.cls;
    $('log-badge').innerHTML = '<span class="bullet"></span>' + esc(m.text);
    $('log-pct').textContent = pct + '%';
    $('log-bar').style.width = pct + '%';
    $('log-bar-wrap').classList.toggle('failed', job.status === 'failed');
    $('log-bar-wrap').setAttribute('aria-valuenow', String(pct));
    $('log-deliver').innerHTML = job.status === 'succeeded' ? deliverRowHTML(job) : '';
    $('log-count').textContent = evs.length ? evs.length + ' 条日志' : '';
    $('log-hint').textContent = job.status === 'running'
      ? 'LIVE · 每 2.5 秒刷新，点日志行可复制'
      : job.status === 'queued' ? '排队等待空闲算力卡'
      : '点日志行可复制该行';
    $('log-detail').disabled = false;
  }

  /* ========== 任务列表 ========== */
  function pagerHTML(page, pages) {
    if (pages <= 1) return '';
    const nums = [];
    let last = 0;
    for (let p = 1; p <= pages; p++) {
      if (p === 1 || p === pages || Math.abs(p - page) <= 1) {
        if (last && p - last > 1) nums.push('…');
        nums.push(p);
        last = p;
      }
    }
    return '<div class="pager">'
      + `<button type="button" data-page="${page - 1}" ${page <= 1 ? 'disabled' : ''} aria-label="上一页">上一页</button>`
      + nums.map(n => n === '…'
          ? '<span class="dots">…</span>'
          : `<button type="button" data-page="${n}" class="${n === page ? 'on' : ''}"${n === page ? ' aria-current="page"' : ''}>${n}</button>`).join('')
      + `<button type="button" data-page="${page + 1}" ${page >= pages ? 'disabled' : ''} aria-label="下一页">下一页</button>`
      + '</div>';
  }

  function bindPager(el, go) {
    el.querySelectorAll('[data-page]').forEach(b => {
      b.addEventListener('click', () => {
        const p = parseInt(b.dataset.page, 10);
        if (!isNaN(p)) go(p);
      });
    });
  }

  function taskList() {
    const query = $('task-query').value.trim().toLocaleLowerCase();
    return JOBS.filter(j => {
      if (query && ![j.model, j.job_id].some(value => String(value || '').toLocaleLowerCase().includes(query))) return false;
      if (taskFilter === 'running') return isLive(j.status);
      if (taskFilter === 'success') return j.status === 'succeeded';
      if (taskFilter === 'failed') return j.status === 'failed';
      return true;
    });
  }

  function renderTasks() {
    const list = taskList();
    const pages = Math.max(1, Math.ceil(list.length / TASK_PAGE));
    taskPage = Math.min(Math.max(1, taskPage), pages);
    const rows = list.slice((taskPage - 1) * TASK_PAGE, taskPage * TASK_PAGE);

    $('task-rows').innerHTML = rows.length ? rows.map(j => {
      const evs = DETAILS[j.job_id] || [];
      const pct = pctOf(j, evs);
      const cur = CUR && CUR.job_id === j.job_id ? ' current' : '';
      return `<tr class="clickable${cur}" data-job="${esc(j.job_id)}">
        <td><div class="board-identity">
          <button class="board-name" type="button" data-open="${esc(j.job_id)}" title="${esc(j.model)}">${esc(j.model)}</button>
          <small class="board-id" title="${esc(j.recordId || j.job_id)}">${esc(j.recordId || j.job_id)}</small>
        </div></td>
        <td>${pill(j.status)}</td>
        <td><div class="board-phase">${esc(phaseText(j))}${routeChip(j)}</div></td>
        <td><div class="progress-cell">
          <div class="progress-track ${j.status === 'failed' ? 'failed' : ''}"><span style="width:${pct}%"></span></div>
          <span class="mono">${pct}%</span>
        </div></td>
        <td><button class="td-action" type="button" data-open="${esc(j.job_id)}">查看详情</button></td>
      </tr>`;
    }).join('') : `<tr><td colspan="5"><div class="empty">当前筛选条件下暂无任务</div></td></tr>`;

    const from = list.length ? (taskPage - 1) * TASK_PAGE + 1 : 0;
    const to = Math.min(taskPage * TASK_PAGE, list.length);
    $('task-foot').textContent = `显示 ${from}–${to} / ${list.length} 条任务`
      + (JOBS.length >= 50 ? ' · 仅展示最近 50 条' : '');
    $('task-pager').innerHTML = pagerHTML(taskPage, pages);
    bindPager($('task-pager'), p => { taskPage = p; renderTasks(); });

    const counts = { running: 0, queued: 0, succeeded: 0, failed: 0 };
    JOBS.forEach(j => { if (j.status in counts) counts[j.status]++; });
    $('task-summary').textContent =
      `运行中 ${counts.running} · 排队 ${counts.queued} · 已完成 ${counts.succeeded} · 未通过 ${counts.failed}`;

    $('task-rows').querySelectorAll('tr[data-job]').forEach(tr => {
      tr.addEventListener('click', ev => {
        const btn = ev.target.closest('[data-open]');
        openDetail(btn ? btn.dataset.open : tr.dataset.job);
      });
    });
  }

  async function loadJobs() {
    if (taskBusy) return;
    taskBusy = true;
    try {
      const rows = await getJSON('/api/jobs');
      const archived = Array.isArray(rows) ? rows : [];
      JOBS = archived;
      if (managed) {
        const current = await getJSON('/control/api/jobs?tool=model');
        JOBS = [...current.filter(j => j.kind === 'run').map(j => ({
          job_id: 'dsh-' + j.id, recordId: j.id, model: j.subject || '未登记模型', status: j.status, route: 'dsh',
          phase: '', created_at: j.created
        })), ...archived].sort((a,b) => b.created_at - a.created_at);
      }
      // 只为运行中的任务拉取阶段事件；排队任务没有进度，展示 0% 即可
      const live = archived.filter(j => j.status === 'running');
      await Promise.all(live.map(async j => {
        try {
          const d = await getJSON('/api/jobs/' + j.job_id);
          DETAILS[j.job_id] = d.events || [];
        } catch (e) { /* ignore */ }
      }));
      const need = archived.filter(j => j.status === 'failed' && !DETAILS[j.job_id])
        .map(j => j.job_id).slice(0, 20);
      await Promise.all(need.map(async id => {
        try {
          const d = await getJSON('/api/jobs/' + id);
          DETAILS[id] = d.events || [];
        } catch (e) { DETAILS[id] = []; }
      }));
      if (!autoFocused && archived.length) {
        autoFocused = true;
        const pick = archived.find(j => j.status === 'running')
          || archived.find(j => j.status === 'queued') || archived[0];
        focusJob(pick.job_id);
      }
      renderTasks();
      renderStats();
    } catch (e) { /* 保留旧数据 */ }
    finally { taskBusy = false; }
  }

  /* ========== 关注某个任务（日志面板跟随） ========== */
  async function focusJob(id) {
    if (!id) return;
    try {
      const d = await getJSON('/api/jobs/' + id);
      const j = d.job || {};
      const evs = d.events || [];
      DETAILS[id] = evs;
      CUR = Object.assign({}, j);
      CUR_SEQ = evs.length ? Math.max.apply(null, evs.map(e => e.seq || 0)) : 0;
      $('log-lines').innerHTML = '';
      if (evs.length) {
        appendLog(evs);
        $('log-lines').scrollTop = $('log-lines').scrollHeight;
      }
      renderPipeline();
      renderLogPanel();
      renderTasks();
      if (isTerminal(j.status)) stopPolling(); else startPolling();
    } catch (e) {
      toast('任务详情加载失败：' + e.message);
    }
  }

  /* ========== 轮询当前任务 ========== */
  function startPolling() {
    if (pollTimer) return;
    pollTimer = setInterval(tick, 2500);
  }
  function stopPolling() {
    clearInterval(pollTimer);
    pollTimer = null;
  }

  async function tick() {
    if (!CUR) return;
    try {
      const d = await getJSON('/api/jobs/' + CUR.job_id);
      const j = d.job || {};
      const evs = d.events || [];
      const prev = CUR.status;
      DETAILS[j.job_id] = evs;
      CUR = Object.assign({}, CUR, j);
      const fresh = evs.filter(e => (e.seq || 0) > CUR_SEQ);
      if (fresh.length) {
        CUR_SEQ = Math.max.apply(null, fresh.map(e => e.seq || 0));
        appendLog(fresh);
      }
      renderPipeline();
      renderLogPanel();
      renderTasks();
      if ($('detail-modal').classList.contains('show') && modalJobId === CUR.job_id) {
        fillModal(CUR, evs);
      }
      if (isTerminal(CUR.status) && prev !== CUR.status) {
        stopPolling();
        toast(CUR.status === 'succeeded' ? '迁移完成，可下载交付包' : '迁移未通过，详见执行日志');
        loadJobs();
        loadCorpus();
        loadDeliverables();
      }
    } catch (e) { /* 网络抖动时等下一轮 */ }
  }

  /* ========== 详情弹窗 ========== */
  function fillModal(job, evs) {
    if (!job) return;
    modalJobId = job.job_id;
    const st = stageStates(evs);
    const doneIdx = PHASES.map(([k], i) => (st[k] === 'ok' || st[k] === 'warn') ? i : -1)
      .filter(i => i >= 0);
    const lastDone = doneIdx.length ? Math.max.apply(null, doneIdx) : -1;
    const pct = pctOf(job, evs);
    $('modal-title').textContent = job.model || '迁移任务';
    $('modal-id').textContent = (job.job_id || '') +
      (job.created_at ? ' · 创建于 ' + fmtTime(job.created_at) : '');
    $('modal-status').textContent = statusMeta(job.status).cn;
    $('modal-phase').textContent = phaseText(job);
    $('modal-progress').textContent = pct + '%';
    // 判定是 replay、实际走了 agent 的任务，这里必须说清楚，否则文案会骗人
    $('modal-route').textContent = routeText(job.route)
      + (actualPath(job) === 'agent' && job.route !== 'agent' ? ' → 回放失败，已由 Agent 介入' : '');

    $('modal-steps').innerHTML = PHASES.map(([k, label], i) => {
      const s = st[k];
      let cls = '';
      if (s === 'ok' || s === 'warn') cls = 'done';
      else if (s === 'failed') cls = 'failed';
      else if (s === 'running') cls = 'active';
      else if (i <= lastDone) cls = 'done';
      else if (job.status === 'succeeded') cls = 'done';
      return `<div class="modal-step ${cls}" title="${esc(label)}"></div>`;
    }).join('');

    const err = $('modal-error');
    if (job.error) {
      err.hidden = false;
      err.innerHTML = `<b>失败原因</b>${esc(job.error)}`;
    } else {
      err.hidden = true;
      err.textContent = '';
    }

    $('modal-logs').innerHTML = evs.length
      ? evs.map(logLineHTML).join('')
      : '<div class="log-empty">暂无日志</div>';
    $('modal-logs').scrollTop = $('modal-logs').scrollHeight;
    fillAgent(job);
    $('modal-deliver').innerHTML = job.status === 'succeeded' ? deliverRowHTML(job) : '';
  }

  /* Agent 介入记录：只在「Agent 适配」这条路线下展示。
     复现包回放的任务没有 agent 动作，这里直接留空，避免让人误以为每次都调了模型。 */
  async function fillAgent(job) {
    const box = $('modal-agent');
    if (!box) return;
    box.innerHTML = '';
    // 不按 route 判断：回放失败后升级到 Agent 的任务，route 仍记着 replay，
    // 真正的证据是 transcript 里有没有动作。
    let d = null;
    try { d = await getJSON('/api/jobs/' + job.job_id + '/agent'); } catch (e) { return; }
    const rows = (d.transcript || []).filter(x =>
      x.kind === 'action' || x.kind === 'finish' || x.kind === 'parse_error');
    if (!rows.length) {
      box.innerHTML = '<div class="tiny-label" style="margin-top:12px"><span>Agent 介入记录</span>'
        + '<span class="hint">尚未产生动作</span></div>';
      return;
    }
    const tr = rows.map(r => {
      if (r.kind === 'finish') {
        return `<tr><td>${esc(r.turn)}</td><td class="mono">finish</td><td>${
          r.ok ? '判定已跑通（仍需平台复验）' : '放弃'}</td></tr>`;
      }
      if (r.kind === 'parse_error') {
        return `<tr><td>${esc(r.turn)}</td><td>解析失败</td><td>输出不是合法 JSON，已回灌纠正</td></tr>`;
      }
      const obs = String(r.observation || '').replace(/\s+/g, ' ').slice(0, 130);
      return `<tr><td>${esc(r.turn)}</td><td class="mono">${esc(r.action)}</td>`
        + `<td>${esc(obs)}</td></tr>`;
    }).join('');
    // 不能复用 .logbox：它带 pre/等宽/不折行样式，长文本会把列挤成一字一行。
    // 这里自带样式 + table-layout:fixed + break-word，长报错也能正常折行。
    const th = 'padding:6px 8px;text-align:left;font-weight:600;color:#4a4a5a;'
      + 'background:rgb(247,246,251);border-bottom:1px solid rgba(20,26,46,.10);'
      + 'white-space:nowrap;font-size:12px';
    // !important 是必须的：网关注入的统一视觉里有「表格短列 nowrap」规则，
    // 不加优先级这里的长报错会被截成一行（实测第一次就是被它压住的）。
    const td = 'padding:6px 8px;vertical-align:top;white-space:normal !important;'
      + 'word-break:break-word !important;overflow-wrap:anywhere !important;'
      + 'color:#333;font-size:12px;border-bottom:1px solid rgba(20,26,46,.06)';
    // 关键：回放任务没有调 agent，这里列出的是"这条复现包当初怎么被救通"的记录。
    // 不加来源说明就会和「不调用 Agent」的路线文案自相矛盾（实测评审会当成 bug）。
    let used = false;
    try { used = !!(JSON.parse(job.result_json || '{}') || {}).agent_used; } catch (e) { /* ignore */ }
    const head = used
      ? 'Agent 介入记录 · 本次任务'
      : 'Agent 介入记录 · 复现包生成过程（本次回放未调用 Agent）';
    box.innerHTML = '<div class="tiny-label" style="margin-top:14px">'
      + `<span>${head}</span><span class="hint">共 ${d.turns} 轮动作</span></div>`
      + '<div style="max-height:230px;overflow:auto;margin-top:6px;'
      + 'border:1px solid rgba(20,26,46,.10);border-radius:9px;background:#fff">'
      + '<table style="width:100%;border-collapse:collapse;table-layout:fixed">'
      + '<colgroup><col style="width:46px"><col style="width:118px"><col></colgroup>'
      + '<thead><tr>'
      + `<th style="${th}">轮</th>`
      + `<th style="${th}">动作</th>`
      + `<th style="${th}">观察 / 结论</th>`
      + '</tr></thead><tbody>'
      + rows.map(r => {
          let act, obs;
          if (r.kind === 'finish') {
            act = 'finish';
            obs = r.ok ? '判定已跑通（仍需平台复验）' : '放弃';
          } else if (r.kind === 'parse_error') {
            act = '解析失败';
            obs = '输出不是合法 JSON，已回灌纠正';
          } else {
            act = r.action;
            const raw = String(r.observation || '').replace(/\s+/g, ' ');
            obs = raw.length > 200 ? raw.slice(0, 200) + ' …' : raw;
          }
          return `<tr><td style="${td}">${esc(r.turn)}</td>`
            + `<td style="${td}font-family:ui-monospace,Menlo,Consolas,monospace">${esc(act)}</td>`
            + `<td style="${td}">${esc(obs)}</td></tr>`;
        }).join('')
      + '</tbody></table></div>';
  }

  async function openDetail(id) {
    if (managed && String(id).startsWith('dsh-')) {
      actions({action: 'job', tool: 'model', id: id.slice(4)});
      return;
    }
    if (!id) return;
    const request = ++detailRequest;
    try {
      let j = JOBS.find(x => x.job_id === id) || null;
      if (!j || !DETAILS[id]) {
        const d = await getJSON('/api/jobs/' + id);
        j = d.job || j;
        DETAILS[id] = d.events || [];
      }
      if (!j) return;
      if (!CUR || CUR.job_id !== id) await focusJob(id);
      if (request !== detailRequest) return;
      fillModal(j, DETAILS[id] || []);
      $('detail-modal').classList.add('show');
      body.style.overflow = 'hidden';
      $('close-modal').focus();
    } catch (e) {
      toast('任务详情加载失败：' + e.message);
    }
  }

  function closeDetail() {
    detailRequest++;
    $('detail-modal').classList.remove('show');
    body.style.overflow = '';
    modalJobId = null;
  }

  /* ========== 语料库 ========== */
  function renderTaxonomy() {
    const items = (CORPUS && CORPUS.items) || [];
    const agg = {};
    items.forEach(x => {
      const a = agg[x.category] || (agg[x.category] = { ok: 0, n: 0 });
      if (x.status === 'migrated') a.ok++;
      a.n++;
    });
    const order = CAT_ORDER.filter(k => agg[k]);
    Object.keys(agg).forEach(k => { if (order.indexOf(k) < 0) order.push(k); });

    $('taxonomy').innerHTML = order.map(k => {
      const a = agg[k];
      const rate = a.n ? Math.round(a.ok * 100 / a.n) : 0;
      const color = CAT_COLOR[k] || 'var(--brand)';
      return `<button class="taxonomy-item" type="button" data-category="${esc(k)}"
          style="--barcolor:${color}" title="只看 ${esc(CAT_CN[k] || k)}">
        <div class="taxonomy-top"><span>${esc(CAT_CN[k] || k)}</span><strong>${rate}%</strong></div>
        <div class="taxonomy-note">${a.ok} / ${a.n} 个适配样本</div>
        <div class="bar"><span style="width:${rate}%"></span></div>
      </button>`;
    }).join('') || '<div class="empty" style="grid-column:1/-1">尚未导入历史模型语料</div>';

    const catLabel = $('model-category-count');
    if (catLabel) catLabel.textContent = `模型类别：${order.length}`;

    $('category-nav').innerHTML = order.map(k => {
      const a = agg[k];
      return `<button class="side-link side-cat" type="button" data-category="${esc(k)}">
        <span>${esc(CAT_CN[k] || k)}</span><span class="count">${a.n}</span></button>`;
    }).join('');

    $('taxonomy').querySelectorAll('[data-category]').forEach(b => {
      b.addEventListener('click', () => filterCategory(b.dataset.category));
    });
    $('category-nav').querySelectorAll('[data-category]').forEach(b => {
      b.addEventListener('click', () => { filterCategory(b.dataset.category); closeMenu(); });
    });
  }

  function filterCategory(key) {
    covCat = key;
    covPage = 1;
    $('catalog-category').value = key;
    renderCatalog();
    if (!managed) $('corpus').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function renderCatalog() {
    const all = (CORPUS && CORPUS.items) || [];
    let list = all.slice();
    if (covCat !== 'all') list = list.filter(x => x.category === covCat);
    const q = (covQ || '').trim().toLowerCase();
    if (q) {
      list = list.filter(x => (String(x.model) + ' ' + (CAT_CN[x.category] || '') + ' '
        + (x.route || '') + ' ' + (x.family || '')).toLowerCase().includes(q));
    }
    if (covSort === 'default') {
      // 按分类分组（顺序与上方分类卡一致），组内保持清单原顺序
      const rank = c => { const i = CAT_ORDER.indexOf(c); return i < 0 ? 99 : i; };
      list.sort((a, b) => rank(a.category) - rank(b.category));
    }
    if (covSort === 'name') list.sort((a, b) => a.model.localeCompare(b.model));
    if (covSort === 'size') list.sort((a, b) => (b.gb || 0) - (a.gb || 0));

    const pages = Math.max(1, Math.ceil(list.length / COV_PAGE));
    covPage = Math.min(Math.max(1, covPage), pages);
    const rows = list.slice((covPage - 1) * COV_PAGE, covPage * COV_PAGE);

    $('catalog-rows').innerHTML = rows.length ? rows.map(x => `
      <tr>
        <td><div class="model-cell">
          <span class="model-glyph">${esc(glyph(x.model))}</span>
          <div><strong>${esc(x.model)}</strong><small>${esc(x.family || '已适配 · 经验样本')}</small></div>
        </div></td>
        <td><span class="category-badge">${esc(CAT_CN[x.category] || x.category || '—')}</span></td>
        <td><span class="split-badge">${esc(x.split || '—')}</span></td>
        <td class="mono">${x.gb != null ? x.gb.toFixed(3) + 'G' : '—'}</td>
        <td><span class="status-pill ${x.status === 'migrated' ? 'success' : 'pending'}"><span class="bullet"></span>${x.status === 'migrated' ? '已迁移' : x.status === 'failed' ? '未通过' : '未验证'}</span></td>
        <td class="mono">${esc(x.route || '—')}</td>
      </tr>`).join('')
      : '<tr><td colspan="6"><div class="empty">没有匹配的模型，请尝试其他关键词或分类。</div></td></tr>';

    const from = list.length ? (covPage - 1) * COV_PAGE + 1 : 0;
    const to = Math.min(covPage * COV_PAGE, list.length);
    const filtered = covCat !== 'all' || !!q;
    $('catalog-summary').textContent = `显示 ${from}–${to} / ${list.length} 个模型`
      + (filtered ? `（全库 ${all.length} 个模型样本）` : '');
    $('catalog-pager').innerHTML = pagerHTML(covPage, pages);
    bindPager($('catalog-pager'), p => { covPage = p; renderCatalog(); });
  }

  async function loadCorpus() {
    try {
      const r = await getJSON('/api/corpus');
      CORPUS = r || {};
      if (!Array.isArray(CORPUS.items)) CORPUS.items = [];
      if (typeof CORPUS.total !== 'number') CORPUS.total = CORPUS.items.length;
      renderTaxonomy();
      renderCatalog();
      renderStats();
    } catch (e) {
      $('catalog-rows').innerHTML =
        `<tr><td colspan="6"><div class="empty">语料库加载失败：${esc(e.message)}</div></td></tr>`;
    }
  }

  /* ========== 交付产物 ========== */
  function bytes(n) {
    if (!n) return '—';
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + ' KB';
    return (n / 1024 / 1024).toFixed(1) + ' MB';
  }

  function renderDeliverables() {
    const q = (delivQ || '').trim().toLowerCase();
    const list = DELIV.filter(d => !q || String(d.package).toLowerCase().includes(q));
    const pages = Math.max(1, Math.ceil(list.length / DELIV_PAGE));
    delivPage = Math.min(Math.max(1, delivPage), pages);
    const rows = list.slice((delivPage - 1) * DELIV_PAGE, delivPage * DELIV_PAGE);

    $('deliv-rows').innerHTML = rows.length ? rows.map(d => {
      const docs = [];
      if (d['DEPLOY.md']) docs.push('部署');
      if (d['TEST_REPORT.md']) docs.push('测试');
      if (d['ADAPTATION.md']) docs.push('根因');
      const ok = String(d.verdict || '').toUpperCase() === 'PASS';
      return `<tr>
        <td><b>${esc(d.package)}</b>
          ${d.arch ? `<div class="mono">${esc(d.arch)}</div>` : ''}</td>
        <td class="deliv-docs">${docs.length ? docs.map(x => `<b>${x}</b>`).join(' · ') : '—'}</td>
        <td class="mono">${bytes(d.size)}</td>
        <td><span class="verdict${ok ? '' : ' bad'}">${esc(d.verdict || '—')}</span></td>
        <td class="dl-cell">
          <a class="dl-btn" href="${d.job ? '/control/api/jobs/' + encodeURIComponent(d.job) + '/package' : '/api/download?package=' + encodeURIComponent(d.package)}" download>
            ${ico('download')} ${d.job ? 'zip' : 'tar'}</a>
          ${d['PERF_REPORT.md'] ? `<a class="dl-btn ghost" target="_blank"
            href="/api/artifact?package=${encodeURIComponent(d.package)}&name=PERF_REPORT.md">性能</a>` : ''}
          ${d['weights_image.json'] ? `<button class="dl-btn ghost" type="button"
            data-img="${esc(d.package)}">镜像</button>` : ''}
        </td>
      </tr>`;
    }).join('') : '<tr><td colspan="5"><div class="empty">没有匹配的交付包</div></td></tr>';

    $('deliv-count').textContent = DELIV.length;
    $('deliv-summary').textContent = `${list.length} / ${DELIV.length} 个交付包`;
    $('deliv-foot').textContent = `显示 ${DELIV.length ? (delivPage - 1) * DELIV_PAGE + 1 : 0}–`
      + `${Math.min(delivPage * DELIV_PAGE, list.length)} / ${list.length} 个交付包`;
    $('deliv-pager').innerHTML = pagerHTML(delivPage, pages);
    bindPager($('deliv-pager'), p => { delivPage = p; renderDeliverables(); });
  }

  async function loadDeliverables() {
    const [archived, current] = await Promise.allSettled([
      getJSON('/api/deliveries'),
      managed ? getJSON('/control/api/packages?tool=model') : [],
    ]);
    DELIV = archived.status === 'fulfilled' && Array.isArray(archived.value.items) ? [...archived.value.items] : [];
    if (current.status === 'fulfilled') {
      DELIV.push(...current.value.map(p => ({package: p.subject, size: p.size, verdict: 'PASS',
        job: p.job_id, arch: '已验证复现包'})));
    }
    DELIV.sort((a, b) => a.package.localeCompare(b.package));
    renderDeliverables();
    const unavailable = [archived.status === 'rejected' && '历史交付', current.status === 'rejected' && 'dsh 交付']
      .filter(Boolean);
    if (unavailable.length) $('deliv-foot').textContent += ' · ' + unavailable.join('、') + '暂不可读';
    renderStats();
  }

  /* ========== 算力容量 ========== */
  function renderCapacity() {
    if (!CAP) return;
    const total = CAP.total || 0, free = CAP.free != null ? CAP.free : 0;
    const busy = CAP.in_use || 0, queued = CAP.queued || 0;
    $('cap-text').textContent = `空闲 ${free} / ${total} 卡`;
    $('cap-chip-text').innerHTML = `算力 <b>${busy}/${total}</b> 卡在用 · 空闲 ${free}`
      + (queued ? ` · 排队 ${queued}` : '');
    $('cap-note').textContent = `算力 ${busy}/${total} 卡在用`;
    $('engine-state').textContent = managed && !total ? '未授权' : free > 0 ? '● 就绪' : '● 满载';
    const wsCap = $('ws-cap');
    if (wsCap) wsCap.textContent = `${free} / ${total} 卡`;
  }

  async function loadCapacity() {
    try {
      if (managed) {
        const shared = await getJSON('/control/api/resources?tool=model');
        CAP = {total: shared.npu_limit, free: shared.available, in_use: shared.in_use};
      } else {
        CAP = await getJSON('/api/capacity');
      }
      renderCapacity();
    } catch (e) { /* ignore */ }
  }

  /* ========== 提交迁移 ========== */
  const BATCH = [
    'AI-ModelScope/t5-small',
    'AI-ModelScope/roberta-base',
    'google/electra-small-discriminator',
    'OpenGVLab/pvt_v2_b0',
    'google/electra-small-generator'
  ];

  // 单次提交上限。注意 parseModels 不再截断：截断后 `models.length > MAX_MODELS`
  // 永远不成立，那条「一次最多提交 50 个模型」的提示就永远不会出现（实测踩过）。
  const MAX_MODELS = 50;

  function parseModels(text) {
    return [...new Set(String(text || '')
      .split(/[\n\r,，;；]+/)
      .flatMap(x => x.split(/\s{2,}/))
      .map(x => x.trim())
      .filter(x => x && x.includes('/') && !/\s/.test(x)))];
  }

  function updateCounter() {
    const n = parseModels($('model-input').value).length;
    $('model-counter').textContent = n > MAX_MODELS
      ? n + ' 个模型（超过单次上限 ' + MAX_MODELS + '）'
      : n + ' 个模型';
  }

  function autoGrow() {
    const t = $('model-input');
    t.style.height = 'auto';
    t.style.height = Math.min(t.scrollHeight, 190) + 'px';
  }

  function formError(msg) {
    $('form-error').textContent = msg || '';
  }

  async function submitMigration() {
    const models = parseModels($('model-input').value);
    if (!models.length) {
      formError('请至少输入一个模型（格式 org/name）');
      $('model-input').focus();
      return;
    }
    if (models.length > MAX_MODELS) {
      formError('一次最多提交 ' + MAX_MODELS + ' 个模型，当前 ' + models.length + ' 个');
      return;
    }
    formError('');
    if (managed) {
      workbench('new', models);
      return;
    }
    const btn = $('start-btn');
    btn.disabled = true;
    $('form-state').className = 'status-pill running';
    $('form-state').textContent = '提交中';
    try {
      const r = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ models })
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok || !d.job_id) throw new Error(d.error || ('HTTP ' + r.status));
      $('model-input').value = '';
      autoGrow();
      updateCounter();
      $('form-state').className = 'status-pill success';
      $('form-state').textContent = d.count > 1 ? `已提交 ${d.count} 个` : '已提交';
      toast(d.count > 1 ? `已提交 ${d.count} 个迁移任务，自动并行排队` : '迁移任务已提交');
      await loadJobs();
      const first = (d.jobs && d.jobs[0] && d.jobs[0].job_id) || d.job_id;
      await focusJob(first);
      $('migrate').scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (e) {
      formError('提交失败：' + e.message);
      $('form-state').className = 'status-pill failed';
      $('form-state').textContent = '提交失败';
      toast('提交失败');
    } finally {
      btn.disabled = false;
    }
  }

  /* ========== 主题 ==========
     深浅色切换已移除：工作台固定浅色，不再读写 mb-theme，也不跟随系统深色。
     保留 applyTheme 为空壳会误导后来的人，所以整段删掉。 */

  function toggleWorkspace(open) {
    const btn = $('workspace-btn'), pop = $('workspace-pop');
    if (!btn || !pop) return;
    const show = open === undefined ? !pop.classList.contains('show') : !!open;
    pop.classList.toggle('show', show);
    btn.setAttribute('aria-expanded', String(show));
  }

  function closeMenu() {
    $('sidebar').classList.remove('open');
    $('overlay').classList.remove('show');
    $('menu-btn').setAttribute('aria-expanded', 'false');
    toggleWorkspace(false);
  }

  /* ========== 时间格式 ========== */
  function fmtTime(ts) {
    if (!ts) return '—';
    const d = new Date(ts * 1000);
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} `
      + `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  /* ========== 事件绑定 ========== */
  $('migration-form').addEventListener('submit', ev => {
    ev.preventDefault();
    submitMigration();
  });

  $('model-input').addEventListener('keydown', ev => {
    if (ev.isComposing || ev.keyCode === 229) return;
    if (ev.key === 'Enter' && !ev.shiftKey) {
      ev.preventDefault();
      $('migration-form').requestSubmit();
    }
  });
  $('model-input').addEventListener('input', () => { autoGrow(); updateCounter(); formError(''); });

  scope.querySelectorAll('[data-example]').forEach(b => {
    b.addEventListener('click', () => {
      const v = b.dataset.example;
      const cur = $('model-input').value.trim();
      $('model-input').value = cur ? cur + '\n' + v : v;
      autoGrow();
      updateCounter();
      $('model-input').focus();
    });
  });
  scope.querySelectorAll('[data-batch]').forEach(b => {
    b.addEventListener('click', () => {
      const cur = $('model-input').value.trim();
      $('model-input').value = cur ? cur + '\n' + BATCH.join('\n') : BATCH.join('\n');
      autoGrow();
      updateCounter();
      $('model-input').focus();
    });
  });

  $('task-query').addEventListener('input', () => { taskPage = 1; renderTasks(); });

  $('task-tabs').addEventListener('click', ev => {
    const b = ev.target.closest('[data-filter]');
    if (!b) return;
    taskFilter = b.dataset.filter;
    taskPage = 1;
    $('task-tabs').querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === b));
    renderTasks();
  });

  $('task-refresh').addEventListener('click', () => {
    toast('正在刷新…');
    Promise.all([loadJobs(), loadCorpus(), loadDeliverables()])
      .then(() => toast('已刷新任务、语料库与交付清单'));
    loadCapacity();
  });

  $('catalog-search').addEventListener('input', () => {
    covQ = $('catalog-search').value;
    covPage = 1;
    renderCatalog();
  });
  $('catalog-category').addEventListener('change', () => {
    covCat = $('catalog-category').value;
    covPage = 1;
    renderCatalog();
  });
  $('catalog-sort').addEventListener('change', () => {
    covSort = $('catalog-sort').value;
    covPage = 1;
    renderCatalog();
  });

  $('deliv-search').addEventListener('input', () => {
    delivQ = $('deliv-search').value;
    delivPage = 1;
    renderDeliverables();
  });

  $('log-copy').addEventListener('click', () => {
    if (!CUR) { toast('还没有可复制的日志'); return; }
    copyText(logText(DETAILS[CUR.job_id] || []));
  });
  $('log-detail').addEventListener('click', () => {
    if (CUR) openDetail(CUR.job_id);
  });
  $('modal-copy').addEventListener('click', () => {
    if (modalJobId) copyText(logText(DETAILS[modalJobId] || []));
  });

  ['log-lines', 'modal-logs'].forEach(id => {
    $(id).addEventListener('click', ev => {
      const line = ev.target.closest('.log-line');
      if (!line) return;
      const msg = line.querySelector('.msg');
      if (msg && msg.textContent.trim()) copyText(msg.textContent.trim());
    });
  });

  $('close-modal').addEventListener('click', closeDetail);
  $('detail-modal').addEventListener('click', ev => {
    if (ev.target === $('detail-modal')) closeDetail();
  });

  $('menu-btn').addEventListener('click', () => {
    const open = !$('sidebar').classList.contains('open');
    $('sidebar').classList.toggle('open', open);
    $('overlay').classList.toggle('show', open);
    $('menu-btn').setAttribute('aria-expanded', String(open));
  });
  $('overlay').addEventListener('click', closeMenu);

  /* 工作空间卡片：点击展开信息面板 */
  $('workspace-btn').addEventListener('click', ev => {
    ev.stopPropagation();
    toggleWorkspace();
  });
  $('workspace-pop').addEventListener('click', ev => ev.stopPropagation());
  $('ws-pop-link').addEventListener('click', () => {
    toggleWorkspace(false);
    const nav = scope.querySelector('[data-nav="tasks"]');
    if (nav) activateNav(nav);
  });
  scope.addEventListener('click', () => toggleWorkspace(false));

  function activateNav(nav) {
    scope.querySelectorAll('[data-nav]').forEach(x => {
      x.classList.toggle('active', x === nav);
      if (x === nav) x.setAttribute('aria-current', 'page');
      else x.removeAttribute('aria-current');
    });
    if (nav.dataset.crumb) $('page-crumb').textContent = nav.dataset.crumb;
    closeMenu();
  }

  scope.querySelectorAll('[data-nav]').forEach(a => {
    a.addEventListener('click', () => activateNav(a));
  });

  $('global-search').addEventListener('click', () => {
    if (managed) actions({tool:'model', action:'navigate', section:'corpus'});
    else $('corpus').scrollIntoView({ behavior: 'smooth', block: 'start' });
    setTimeout(() => $('catalog-search').focus(), 260);
  });

  scope.addEventListener('keydown', ev => {
    if ((ev.ctrlKey || ev.metaKey) && String(ev.key).toLowerCase() === 'k') {
      ev.preventDefault();
      $('global-search').click();
    }
    if (ev.key === 'Escape') {
      toggleWorkspace(false);
      if ($('detail-modal').classList.contains('show')) closeDetail();
      else closeMenu();
    }
  });

  /* ========== 启动 ========== */
  if (managed) {
    // Keep the standalone entry functional; the portal owns task creation.
    parked.append($('migration-form').closest('section'));
    $('migrate').append($('exec'));
    parked.append(...pages.values());
    $('managed-jobs').hidden = false;
    $('managed-jobs').addEventListener('click', () => workbench('jobs'));
    $('ws-accelerator').textContent = '共享算力池';
    $('engine-accelerator').textContent = '共享算力池';
    $('target-platform').textContent = '共享算力池';
    $('model-input-hint').textContent = '可输入多个模型，再选择执行算力';
    $('migration-notice').textContent = '确认模型、适配要求与计算设备后，由 dsh 派发任务。';
  }
  renderPipeline();
  renderLogPanel();
  renderStats();
  renderTasks();
  renderCatalog();
  renderDeliverables();
  loadPhases();
  loadJobs();
  loadCorpus();
  loadDeliverables();
  loadCapacity();
  timers.push(setInterval(() => { if (!managed || !body.hidden) loadJobs(); }, 5000));
  timers.push(setInterval(() => { if (!managed || !body.hidden) loadCapacity(); }, 8000));
  timers.push(setInterval(() => { if (!managed || !body.hidden) loadDeliverables(); }, 60000));
  return {
    navigate(section) {
      const next = pages.get(section);
      if (!next || next === activePage) return;
      closeDetail();
      if (activePage) parked.append(activePage);
      $('main').append(next);
      activePage = next;
    },
    leave() { closeDetail(); },
    dispose() { for (const timer of timers) clearInterval(timer); clearInterval(pollTimer); }
  };
}

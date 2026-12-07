#!/usr/bin/env python3
"""一键模型迁移平台 · 后端（零第三方依赖，纯标准库）。

设计对应最终目标：
  客户在网页输入模型 -> 后端判定走「经验快速路径」还是「逐步迁移路径」
  -> 实时把阶段进度推给网页。

沿用模型迁移工作台的阶段模型：
  resolve -> match_recipe -> prepare_env -> adapt -> validate_infer -> quality -> deliver

存储：SQLite（jobs / events），与 harness 的 store.py 同构。
推送：SSE（Server-Sent Events）——events 是 append-only，天然匹配；
      断线重连带 ?after=<seq> 即可续上。

用法: python3 app.py [--port 8090] [--root /data/model_corpus]
"""
import argparse
import ctypes
import errno
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.environ.get("CORPUS_ROOT", "/data/model_corpus")
PROBE = os.path.join(ROOT, "_probe", "probe.sh")

# ---------------------------------------------------------------- 算力服务器
# 拓扑：控制台运行平台，算力服务器保存模型权重并提供加速设备。
# 因此"迁移"这件事必须通过 SSH 到算力服务器上执行，
# 平台本身只负责编排 + 把过程流式推给前端。
NPU_SH = os.environ.get("NPU_SH")   # 为空时按当前 ROOT 延迟推导
REMOTE_ROOT = os.environ.get("REMOTE_ROOT", "/data/model_corpus")
MODEL_SSH_TARGET = os.environ.get("MODEL_SSH_TARGET", "compute.example.com")


def _npu_sh():
    """按当前 ROOT 推导 npu.sh 路径（ROOT 会被 --root 参数覆盖，不能提前算死）。"""
    if NPU_SH:
        return NPU_SH
    for cand in (os.path.join(os.path.dirname(ROOT), "npu.sh"),
                 os.path.join(ROOT, "npu.sh"),
                 os.path.expanduser("~/workspace/npu.sh")):
        if os.path.isfile(cand):
            return cand
    return os.path.expanduser("~/workspace/npu.sh")


def npu(cmd, timeout=120):
    """在算力服务器上执行命令，返回 (returncode, 合并输出)。"""
    sh = _npu_sh()
    if not os.path.isfile(sh):
        return 127, "算力服务器连接脚本不存在：%s" % sh
    try:
        p = subprocess.run(["bash", sh, cmd], capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "算力服务器命令超时（%ss）" % timeout
    except Exception as e:  # noqa: BLE001
        return 1, "%s: %s" % (type(e).__name__, str(e)[:200])


_REMOTE_CACHE = {"ts": 0.0, "dirs": set()}


def _remote_dirs(force=False):
    """缓存算力服务器上的 '<分类>/<org__name>' 目录集合（60 秒）。"""
    now = time.time()
    if not force and _REMOTE_CACHE["dirs"] and now - _REMOTE_CACHE["ts"] < 60:
        return _REMOTE_CACHE["dirs"]
    rc, out = npu("find %s -mindepth 2 -maxdepth 2 -type d -printf '%%P\\n' 2>/dev/null"
                  % REMOTE_ROOT, 90)
    dirs = set()
    if rc == 0:
        for line in out.splitlines():
            line = line.strip()
            if "/" in line and "__" in line and not line.startswith("_"):
                dirs.add(line)
    _REMOTE_CACHE["ts"] = now
    _REMOTE_CACHE["dirs"] = dirs
    return dirs
DB = os.path.join(ROOT, "_platform", "platform.db")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

PHASES = ["resolve", "match_recipe", "prepare_env", "adapt",
          "validate_infer", "quality", "deliver"]
PHASE_CN = {
    "resolve": "解析模型", "match_recipe": "匹配配方", "prepare_env": "准备环境",
    "adapt": "执行适配", "validate_infer": "验证推理", "quality": "冒烟测试",
    "deliver": "归档交付",
}
# 五个官方分类的中文名（前端与 /api/experience 共用同一套叫法）
CAT_CN = {
    "nlp": "自然语言处理", "cv": "计算机视觉", "multi-modal": "多模态",
    "audio": "语音", "scientific-computing": "科学计算",
}
# /static/* 的 Content-Type 映射（缺了会让浏览器按二进制处理，CSS/JS 不生效）
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".md": "text/markdown; charset=utf-8",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, model TEXT NOT NULL, route TEXT,
  status TEXT NOT NULL, phase TEXT, exit_code INTEGER, error TEXT,
  result_json TEXT, created_at REAL, started_at REAL, finished_at REAL);
CREATE TABLE IF NOT EXISTS events (
  job_id TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL,
  phase TEXT, status TEXT, message TEXT, PRIMARY KEY (job_id, seq));
"""

_lock = threading.Lock()


def db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = sqlite3.connect(DB, timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript(SCHEMA)
    return c


def kill_orphan_downloads():
    """清理算力服务器上遗留的下载进程。

    平台重启后 SSH 连接断了，但远端的 `python3 /tmp/_dl.py` 不会跟着死，
    多次重启会堆积成多个并发下载抢带宽（实测堆过 7 个、缓存 47GB）。
    """
    try:
        rc, out = npu("pkill -9 -f '/tmp/_dl.py' 2>/dev/null; "
                      "sleep 1; ps aux | grep -c '[_]dl.py'", 60)
        n = (out or "").strip().splitlines()[-1] if out else "?"
        return n
    except Exception:  # noqa: BLE001
        return "?"


def reap_orphans(c):
    """平台重启后，上一次进程里的任务线程都没了，但库里还留着 running/pending。

    不清理的话：页面显示"进行中"但永远不动，而且这些任务占着卡调度名额。
    这里把它们标成 interrupted，并如实写明原因。
    """
    try:
        rows = c.execute(
            "SELECT job_id FROM jobs WHERE status IN ('running','pending','queued')").fetchall()
        if not rows:
            return 0
        now = time.time()
        for r in rows:
            c.execute(
                "UPDATE jobs SET status='failed', phase=COALESCE(phase,'adapt'), "
                "finished_at=?, error=? WHERE job_id=?",
                (now, "平台重启，任务线程已中断（重新提交即可继续）", r["job_id"]))
            emit(c, r["job_id"], "adapt", "warn",
                 "平台重启，本任务已中断；重新提交同一模型会走已缓存的内容，很快完成")
        c.commit()
        return len(rows)
    except Exception:  # noqa: BLE001
        return 0


def emit(c, job_id, phase, status, message):
    row = c.execute("SELECT COALESCE(MAX(seq),0)+1 n FROM events WHERE job_id=?",
                    (job_id,)).fetchone()
    c.execute("INSERT INTO events (job_id,seq,ts,phase,status,message) VALUES (?,?,?,?,?,?)",
              (job_id, row["n"], time.time(), phase, status, message))
    # 同步 jobs.phase：否则并发时队列里显示的阶段会一直停在旧值（实测停在 resolve）
    if phase:
        try:
            c.execute("UPDATE jobs SET phase=? WHERE job_id=?", (phase, job_id))
            c.commit()
        except Exception:  # noqa: BLE001
            pass
    return row["n"]


# ---------------------------------------------------------------- 配方库
def load_recipes():
    """已探通（LOAD-OK）的模型 = 已验证配方，走快速路径。"""
    reg = {}
    rp = os.path.join(ROOT, "_manifest", "registry.json")
    if os.path.isfile(rp):
        for m in json.load(open(rp, encoding="utf-8")).get("models", []):
            reg[m["_key"]] = m
    ok = {}
    for d in os.listdir(os.path.join(ROOT, "_probe")) if os.path.isdir(os.path.join(ROOT, "_probe")) else []:
        # 优先读权威配方记录 recipe.json（救援产物，重跑探针不会覆盖它）；
        # 退化到 probe.json（通用探针结果，可被重跑覆盖 —— 曾因此弄丢过配方）
        rj = os.path.join(ROOT, "_probe", d, "recipe.json")
        pj = os.path.join(ROOT, "_probe", d, "probe.json")
        src = rj if os.path.isfile(rj) else pj
        if not os.path.isfile(src):
            continue
        try:
            p = json.load(open(src, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if p.get("loaded"):
            mid = p.get("model") or d.replace("__", "/")
            ok[mid] = {"model": mid,
                       "route": p.get("route") or (p.get("result") or {}).get("route"),
                       "elapsed_s": p.get("elapsed_s"),
                       "autodeps": [(x.get("package") if isinstance(x, dict) else str(x))
                       for x in (p.get("autodeps") or [])],
                       "category": (reg.get(mid) or {}).get("category"),
                       "gb": (reg.get(mid) or {}).get("gb"),
                       # 复现包的环境指纹与入口哈希：没有它就只能"盲回放"
                       "fingerprint": p.get("fingerprint") or {},
                       "entry_sha16": p.get("entry_sha16") or "",
                       "verified_at": p.get("verified_at") or "",
                       # note/metrics 是历史适配的浓缩结论，之前被丢掉，
                       # 导致 Agent 拿不到"上次怎么跑通的"，只能从零重探。
                       "note": p.get("note") or "",
                       "metrics": p.get("metrics") or {},
                       "authoritative": bool(p.get("authoritative"))}
    return ok


def load_corpus_status():
    """100 模型迁移状态总览（离线汇总，看板数据源）。"""
    p = os.path.join(ROOT, "_manifest", "corpus_status.json")
    if not os.path.isfile(p):
        return {"total": 0, "items": []}
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"total": 0, "items": []}


_PIT = {"entries": [], "loaded": 0}


DELIV = os.path.join(ROOT, "_delivery")
DELIVERY_REQUIRED = ("DEPLOY.md", "TEST_REPORT.md", "run.sh", "entry.py",
                     "npu_shim.py", "validate_delivery.py", "weights_manifest.json")
_DELIVERY_LOCKS = {}
_DELIVERY_LOCKS_GUARD = threading.Lock()
_CORPUS_WRITE_LOCK = threading.Lock()


class DeliveryError(RuntimeError):
    """交付失败必须终止当前任务，不能继续标记迁移成功。"""

    def __init__(self, message, exit_code=1):
        super().__init__(message)
        self.exit_code = exit_code or 1


def _delivery_lock(pkg):
    with _DELIVERY_LOCKS_GUARD:
        return _DELIVERY_LOCKS.setdefault(pkg, threading.Lock())


def _validate_delivery(path):
    missing = [name for name in DELIVERY_REQUIRED
               if not os.path.isfile(os.path.join(path, name))
               or not os.path.getsize(os.path.join(path, name))]
    if missing:
        raise DeliveryError("交付包缺少或包含空核心文件：%s" % ", ".join(missing))
    with open(os.path.join(path, "weights_manifest.json"), encoding="utf-8") as f:
        if not isinstance(json.load(f), dict):
            raise DeliveryError("交付包 weights_manifest.json 格式无效")


def _publish_delivery(staging, target):
    """同文件系统原子替换完整目录；发布失败时原包保持原位。"""
    if not os.path.lexists(target):
        os.replace(staging, target)
        return
    if os.path.islink(target) or not os.path.isdir(target):
        raise DeliveryError("交付目录不是普通目录，拒绝覆盖：%s" % target)
    libc = ctypes.CDLL(None, use_errno=True)
    exchange = getattr(libc, "renameat2", None)
    if exchange is None:
        raise OSError(errno.ENOTSUP, "系统不支持交付目录原子交换")
    exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                        ctypes.c_char_p, ctypes.c_uint)
    exchange.restype = ctypes.c_int
    if exchange(-100, os.fsencode(staging), -100, os.fsencode(target), 2):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _generate_and_sync_delivery(model, pkg, mdir=None, agent_res=None):
    """只构建当前模型；完整回同步并校验后，才发布页面下载使用的包。"""
    if not pkg or pkg in (".", "..") or any(ch in pkg for ch in ("/", "\\", "\x00")):
        raise DeliveryError("非法交付包名称")
    with _delivery_lock(pkg):
        staging = None
        try:
            command = "cd %s && CORPUS_ROOT=%s timeout 300 python3 make_delivery.py --model %s" % (
                shlex.quote(REMOTE_ROOT + "/_tools"), shlex.quote(REMOTE_ROOT),
                shlex.quote(model))
            rc, out = npu(command, 360)
            if rc:
                detail = (out or "").strip().splitlines()
                raise DeliveryError("交付包生成脚本返回 %s：%s" % (
                    rc, detail[-1][:240] if detail else "未返回错误详情"), rc)

            remote_pkg = REMOTE_ROOT + "/_delivery/" + pkg
            lock = REMOTE_ROOT + "/_delivery/.locks/" + pkg + ".lock"
            check = (
                "import json,os,sys; p=sys.argv[1]; "
                "required=%r; "
                "missing=[f for f in required if not os.path.isfile(os.path.join(p,f)) "
                "or not os.path.getsize(os.path.join(p,f))]; "
                "assert not missing, 'missing delivery files: '+', '.join(missing); "
                "assert isinstance(json.load(open(os.path.join(p,'weights_manifest.json'),"
                "encoding='utf-8')),dict), 'invalid weights manifest'; print('READY')"
            ) % (DELIVERY_REQUIRED,)
            rc, out = npu("flock -s %s python3 -c %s %s" % (
                shlex.quote(lock), shlex.quote(check), shlex.quote(remote_pkg)), 90)
            if rc:
                raise DeliveryError("远端交付包完整性校验失败：%s" % (out or "")[-240:], rc)

            delivery_root = os.path.join(ROOT, "_delivery")
            os.makedirs(delivery_root, exist_ok=True)
            staging = tempfile.mkdtemp(prefix=".sync-%s-" % pkg, dir=delivery_root)
            target = os.path.join(delivery_root, pkg)
            p = subprocess.run(
                ["rsync", "-az", "--rsync-path=flock -s %s rsync" % shlex.quote(lock),
                 "-e", _ssh_e(), MODEL_SSH_TARGET + ":" + shlex.quote(remote_pkg + "/"),
                 staging + os.sep], capture_output=True, text=True, timeout=180)
            if p.returncode:
                raise DeliveryError("交付包回同步失败（rsync rc=%s）：%s；原下载包已保留" % (
                    p.returncode, (p.stderr or p.stdout or "").strip()[-200:]), p.returncode)
            _validate_delivery(staging)
            report_error = None
            if agent_res and agent_res.get("transcript"):
                try:
                    _write_agent_report(mdir, model, pkg, agent_res, output_dir=staging)
                except Exception as e:  # noqa: BLE001
                    report_error = str(e)[:120]
            else:
                previous = os.path.join(target, "AGENT_REPORT.md")
                if os.path.isfile(previous) and not os.path.isfile(os.path.join(staging, "AGENT_REPORT.md")):
                    shutil.copy2(previous, os.path.join(staging, "AGENT_REPORT.md"))
            nfiles = len(os.listdir(staging))
            _publish_delivery(staging, target)
            return nfiles, report_error
        except DeliveryError:
            raise
        except Exception as e:  # noqa: BLE001
            raise DeliveryError("交付包生成或回同步失败：%s；原下载包已保留" % str(e)[:240]) from e
        finally:
            if staging and os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)


def load_deliveries():
    """交付包清单：每个已迁移模型一个自包含目录（model-delivery skill 规范）。"""
    if not os.path.isdir(DELIV):
        return {"count": 0, "items": []}
    items = []
    for name in sorted(os.listdir(DELIV)):
        d = os.path.join(DELIV, name)
        if not os.path.isdir(d) or name.startswith(".") or name in ("images", "archives"):
            continue
        it = {"package": name, "path": d}
        for f in ("DEPLOY.md", "TEST_REPORT.md", "ADAPTATION.md",
                  "run.sh", "entry.py", "validate_delivery.py",
                  "weights_manifest.json", "PERF_REPORT.md", "perf.json",
                  "weights_image.json", "ACCURACY_REPORT.md"):
            it[f] = os.path.isfile(os.path.join(d, f))
        it["has_adaptation"] = it.get("ADAPTATION.md", False)
        # 目录总体积（前端展示 + 估算 tar 大小）
        try:
            tot = 0
            for _rt, _ds, _fs in os.walk(d):
                for _f in _fs:
                    try:
                        tot += os.path.getsize(os.path.join(_rt, _f))
                    except OSError:
                        pass
            it["size"] = tot
        except Exception:  # noqa: BLE001
            it["size"] = 0
        # 从 TEST_REPORT 抓判定
        try:
            t = open(os.path.join(d, "TEST_REPORT.md"), encoding="utf-8").read()
            it["verdict"] = "PASS" if "✅ PASS" in t else ("未通过" if "❌" in t else "未记录")
            m = re.search(r"\|\s*耗时\s*\|\s*([^|]+)\|", t)
            it["elapsed"] = m.group(1).strip() if m else "—"
            m = re.search(r"\|\s*架构\s*\|\s*([^|]+)\|", t)
            it["arch"] = m.group(1).strip() if m else "—"
        except Exception:  # noqa: BLE001
            it["verdict"] = "未记录"
        items.append(it)
    return {"count": len(items), "items": items,
            "note": "每个模型一个自包含交付包（无总索引），遵循 model-delivery skill"}


def load_pitfalls():
    """加载坑库索引（build_pitfall_index.py 产出），供报错匹配。"""
    global _PIT
    fp = os.path.join(ROOT, "_manifest", "pitfalls.json")
    if not os.path.isfile(fp):
        return _PIT
    try:
        st = os.path.getmtime(fp)
    except OSError:
        st = 0
    if _PIT.get("mtime") != st:
        d = json.load(open(fp, encoding="utf-8"))
        _PIT = {"entries": d.get("entries", []), "loaded": d.get("count", 0), "mtime": st}
    return _PIT


def diagnose(err, topn=3):
    """按证据特征匹配坑库。对应 pitfall-index skill 的「先想特征，再找最像的经验」。"""
    ent = load_pitfalls().get("entries") or []
    if not err or not ent:
        return []
    low = err.lower()
    out = []
    for e in ent:
        score, hits = 0.0, []
        for sig in e.get("signatures") or []:
            sl = sig.lower()
            if len(sl) < 4:
                continue
            if sl in low:
                score += 1.0 + min(len(sl) / 20.0, 3.0)
                hits.append(sig)
        for kw, b in (("no module named", "A"), ("modulenotfound", "A"),
                      ("device should be", "B"), ("memoryformat", "B"),
                      ("not supported on the npu", "C"), ("aicore", "C"),
                      ("unknown task", "E"), ("unrecognized", "E")):
            if kw in low and e["bucket"] == b:
                score += 0.4
        if score > 0:
            out.append({"score": round(score, 2), "hits": hits[:5],
                        "bucket": e["bucket"], "bucket_cn": e["bucket_cn"],
                        "symptom": e["symptom"], "root_cause": e.get("root_cause", ""),
                        "direction": e.get("direction", ""), "case": e.get("case", ""),
                        "id": e.get("id", "")})
    out.sort(key=lambda x: -x["score"])
    return out[:topn]


def load_adaptations():
    """已救援模型的适配记录（现象→根因→修法），供网页展示人工介入点。"""
    p = os.path.join(ROOT, "_manifest", "adaptations.json")
    if not os.path.isfile(p):
        return {}
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return {x["model"]: x for x in d.get("items", [])}


def find_corpus_dir(model):
    """把 'org/name' 映射到语料目录。

    先查虚拟机本地，再查算力服务器（权重实际存放处）。
    算力服务器命中时返回远程绝对路径，后续 probe 也在远程执行。
    """
    safe = model.replace("/", "__")
    for cat in ("nlp", "multi-modal", "audio", "cv", "scientific-computing"):
        d = os.path.join(ROOT, cat, safe)
        if os.path.isdir(d):
            return cat, d
        if "%s/%s" % (cat, safe) in _remote_dirs():
            return cat, "%s/%s/%s" % (REMOTE_ROOT, cat, safe)
    return None, None


# 魔搭 task -> 语料分类（自动下载后据此归位）
TASK2CAT = {
    "text-generation": "nlp", "text-classification": "nlp",
    "fill-mask": "nlp", "sentence-similarity": "nlp",
    "feature-extraction": "nlp", "text-ranking": "nlp",
    "token-classification": "nlp", "text2text-generation": "nlp",
    "image-classification": "cv", "object-detection": "cv",
    "image-segmentation": "cv", "depth-estimation": "cv",
    "image-to-image": "cv", "video-classification": "cv",
    "visual-question-answering": "multi-modal", "image-text-to-text": "multi-modal",
    "text-to-image": "multi-modal", "image-captioning": "multi-modal",
    "multi-modal-embedding": "multi-modal", "visual-entailment": "multi-modal",
    "text-to-speech": "audio", "automatic-speech-recognition": "audio",
    "audio-classification": "audio", "voice-activity-detection": "audio",
    "protein-structure": "scientific-computing",
}


def guess_category(model):
    """未入库时先按名字关键字猜，猜不到默认 nlp。"""
    m = model.lower()
    for kw, cat in (("speech", "audio"), ("asr", "audio"), ("tts", "audio"),
                    ("whisper", "audio"), ("voice", "audio"), ("audio", "audio"),
                    ("clip", "multi-modal"), ("blip", "multi-modal"),
                    ("vl", "multi-modal"), ("vlm", "multi-modal"),
                    ("vision-language", "multi-modal"), ("caption", "multi-modal"),
                    ("protein", "scientific-computing"), ("fold", "scientific-computing"),
                    ("molecul", "scientific-computing"), ("chem", "scientific-computing"),
                    ("vit", "cv"), ("resnet", "cv"), ("yolo", "cv"),
                    ("detr", "cv"), ("seg", "cv"), ("sam", "cv"),
                    ("swin", "cv"), ("convnext", "cv"), ("diffusion", "cv")):
        if kw in m:
            return cat
    return "nlp"


# ---------------------------------------------------------------- 卡调度
# 并发跑多个迁移时，每个任务必须落在不同的空闲卡上。
# 只用 npu-smi 判空闲还不够：两个任务可能同时抢到同一张，
# 所以再叠一层进程内的预留集合。
_CARD_LOCK = threading.Lock()
_CARD_BUSY = set()


def _free_cards():
    """返回算力服务器上当前无进程的卡号列表（0..7）。"""
    cmd = ('for i in 0 1 2 3 4 5 6 7; do '
           's=$(npu-smi info -t proc-mem -i $i 2>/dev/null); '
           'if echo "$s" | grep -q "No process in device"; then echo "$i"; fi; done')
    rc, out = npu(cmd, 90)
    cards = []
    if rc == 0:
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit() and 0 <= int(line) <= 7:
                cards.append(int(line))
    return sorted(cards)


# 可用卡上限：算力服务器 8 张，但被别人占用的卡不算。
# 超过这个数就排队 —— 这就是"显存/算力已满"的判据。
MAX_CARDS = int(os.environ.get("MAX_CARDS", "8"))


def _usable_cards():
    """本平台可用的卡：无外进程、且不超过 MAX_CARDS。"""
    return _free_cards()[:MAX_CARDS]


def release_card(card):
    """释放卡位。必须在任务结束时调用（含异常路径），否则卡会被永久占用。"""
    if card is None:
        return
    with _CARD_LOCK:
        _CARD_BUSY.discard(card)
    # 让容量缓存尽快失效，排队任务能立刻看到空出来的卡
    _CAP_CACHE["ts"] = 0.0


_CAP_CACHE = {"ts": 0.0, "usable": None}


def _usable_cached(ttl=8):
    """_free_cards() 每次要 SSH 跑 8 张卡的 npu-smi（5-10 秒），
    前端每 4 秒轮询一次受不了，所以缓存 usable 列表。"""
    now = time.time()
    if _CAP_CACHE["usable"] is not None and now - _CAP_CACHE["ts"] < ttl:
        return _CAP_CACHE["usable"]
    u = _free_cards()[:MAX_CARDS]
    _CAP_CACHE["ts"] = now
    _CAP_CACHE["usable"] = u
    return u


def capacity():
    """当前算力容量快照，供前端展示与排队判定。"""
    with _CARD_LOCK:
        busy = set(_CARD_BUSY)
    usable = _usable_cached()
    # 用并集去重：一张卡刚被平台占用时，会同时出现在「缓存里的 usable」
    # 和「实时的 busy」中；直接 len(usable)+len(busy) 会把它算两次，
    # 导致 in_use + free != total（实测 total 在 5/6 之间跳变）。
    total = min(MAX_CARDS, len(set(usable) | busy))
    return {
        "max_cards": MAX_CARDS,
        "total": total,
        "in_use": len(busy),
        "free": len([c for c in usable if c not in busy]),
        "busy_cards": sorted(busy),
        "free_cards": [c for c in usable if c not in busy],
    }


def wait_for_card(job_id, c, model=""):
    """排队等卡：没卡就把任务置为 queued 并阻塞等待，拿到卡返回卡号。

    这是"并行 + 排队"的核心：
      - 有空卡 -> 立刻占用，状态回到 running
      - 无空卡 -> 标记排队，每隔几秒重试；前面任务释放后自动开始
    """
    notified = False
    while True:
        with _CARD_LOCK:
            # 关键：限流看的是"已预留卡数"，不是物理空闲卡数。
            # 否则刚预留、docker 还没起来的卡仍显示为空闲，
            # 新任务会再抢一张 -> 突破 MAX_CARDS（实测跑出 3 个并发）。
            busy = len(_CARD_BUSY)
            if busy < MAX_CARDS:
                usable = _usable_cached()
                free = [x for x in usable if x not in _CARD_BUSY]
                if free:
                    card = free[0]
                    _CARD_BUSY.add(card)
                    c.execute("UPDATE jobs SET status='running' WHERE job_id=?", (job_id,))
                    return card
            cap = MAX_CARDS
        if not notified:
            ahead = c.execute(
                "SELECT COUNT(*) n FROM jobs q WHERE q.status IN ('queued','running') "
                "AND q.created_at < (SELECT created_at FROM jobs WHERE job_id=?)",
                (job_id,)).fetchone()["n"]
            c.execute("UPDATE jobs SET status='queued', phase='adapt' WHERE job_id=?", (job_id,))
            emit(c, job_id, "adapt", "queued",
                 "算力已满（%d/%d 张卡在用）→ 进入排队，前面还有 %d 个任务"
                 % (busy, cap, max(0, ahead - busy)))
            notified = True
        time.sleep(5)


# ---------------------------------------------------------------- 体积上限
# 910B1 单卡 HBM = 64 GB（实测 HBM Capacity 65536 MB），8 卡合计 512 GB。
# 权重超过这个量级，任何并行策略都装不下 -> 直接报错，不要浪费几十分钟下载。
CARD_HBM_GB = int(os.environ.get("CARD_HBM_GB", "64"))
MAX_MODEL_GB = int(os.environ.get("MAX_MODEL_GB", str(CARD_HBM_GB * 8)))


# 同一模型只允许一个下载：多个任务同时点同一个模型时，
# 后到的等前一个下完直接用缓存，避免 N 份并发下载抢带宽。
_DL_LOCK = threading.Lock()
_DL_INFLIGHT = {}


def _acquire_download(model):
    """返回 True 表示由我来下；False 表示别人已在下（等下完用缓存）。"""
    with _DL_LOCK:
        if model in _DL_INFLIGHT:
            return False
        _DL_INFLIGHT[model] = time.time()
        return True


def _release_download(model):
    with _DL_LOCK:
        _DL_INFLIGHT.pop(model, None)


def _wait_download(model, timeout=1800):
    """等别的任务把同一个模型下完。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _DL_LOCK:
            if model not in _DL_INFLIGHT:
                return True
        time.sleep(5)
    return False


def remote_model_size_gb(model):
    """查询模型在魔搭上的总大小（GB）。失败返回 None（不阻塞流程）。"""
    py = (
        "import sys\n"
        "from modelscope.hub.api import HubApi\n"
        "api=HubApi()\n"
        "fs=api.get_model_files(sys.argv[1], recursive=True)\n"
        "t=0\n"
        "for f in fs:\n"
        "    n=f.get('Name') if isinstance(f,dict) else getattr(f,'Name',None)\n"
        "    sz=f.get('Size') if isinstance(f,dict) else getattr(f,'Size',None)\n"
        "    if sz is None: continue\n"
        "    t+=int(sz or 0)\n"
        "print('SIZE_GB', round(t/1024.0/1024/1024, 2))\n"
    )
    # ModelScope 的 get_model_files 实测要 47 秒（大仓库更久）。
    # 这里只给它 25 秒：查不到就放行，靠下载后的真实目录大小做权威判定。
    rc, out = npu("cat > /tmp/_sz.py <<'PYEOF'\n%s\nPYEOF\npython3 /tmp/_sz.py %s"
                  % (py, model), 25)
    for line in (out or "").splitlines():
        if line.startswith("SIZE_GB"):
            try:
                return float(line.split()[1])
            except Exception:  # noqa: BLE001
                return None
    return None


def dir_size_gb(path):
    """算力服务器上某目录的总大小（GB）。"""
    rc, out = npu("du -sb %s 2>/dev/null | cut -f1" % path, 120)
    try:
        return round(int(out.strip()) / 1024.0 / 1024 / 1024, 2)
    except Exception:  # noqa: BLE001
        return None


def enforce_size_limit(job_id, c, gb, label=""):
    """超限就置失败并给出明确原因；返回 True 表示放行。"""
    if gb is None:
        return True
    if gb <= MAX_MODEL_GB:
        return True
    emit(c, job_id, "prepare_env", "failed",
         "模型体积 %.1f GB，超过 %d 张卡的可用显存合计 %d GB —— 无法在本机迁移"
         % (gb, MAX_CARDS, MAX_MODEL_GB))
    c.execute("UPDATE jobs SET status='failed', phase='prepare_env', finished_at=?, "
              "error=? WHERE job_id=?",
              (time.time(),
               "模型过大：%.1f GB > %d GB（%d 卡 × %d GB）%s"
               % (gb, MAX_MODEL_GB, MAX_CARDS, CARD_HBM_GB, label), job_id))
    return False


def _register_in_corpus(model, cat, pkg, mdir=None, gb=None):
    """把网页新迁成功的模型登记进 corpus_status.json（本机与算力服务器各一份）。

    没有这一步，make_delivery.py 会跳过它 -> 交付包为空目录。
    """
    # 体积：能测就测，写进条目，前端"体积"列直接用这个字段
    if gb is None and mdir:
        try:
            gb = dir_size_gb(mdir)
        except Exception:  # noqa: BLE001
            gb = None
    # 锁住读改写，并原子发布清单；不同模型并发登记也不能互相覆盖或留下半份 JSON。
    rpy = (
        "import fcntl,json,os,sys,tempfile\n"
        "root,model,cat,pkg=sys.argv[1:5]\n"
        "gb=sys.argv[5] if len(sys.argv)>5 else ''\n"
        "p=os.path.join(root,'_manifest','corpus_status.json')\n"
        "os.makedirs(os.path.dirname(p),exist_ok=True)\n"
        "lock=open(os.path.join(os.path.dirname(p),'.corpus_status.lock'),'a')\n"
        "fcntl.flock(lock,fcntl.LOCK_EX)\n"
        "d=json.load(open(p,encoding='utf-8')) if os.path.isfile(p) else {'items':[]}\n"
        "old=[x for x in d.get('items',[]) if x.get('model')==model]\n"
        "items=[x for x in d.get('items',[]) if x.get('model')!=model]\n"
        "new=dict(old[0]) if old else {}\n"
        "new.update({'model':model,'category':cat,'status':'migrated',"
        "'package':pkg,'source':'web'})\n"
        "if gb:\n"
        "    new['gb']=round(float(gb),3)\n"
        "    new['size_bytes']=int(float(gb)*1073741824)\n"
        "items.append(new)\n"
        "sc={}\n"
        "for x in items: sc[x.get('status','')]=sc.get(x.get('status',''),0)+1\n"
        "d['items']=items; d['status_count']=sc; d['total']=len(items)\n"
        "fd,tmp=tempfile.mkstemp(prefix='.corpus-status-',dir=os.path.dirname(p))\n"
        "try:\n"
        "    with os.fdopen(fd,'w',encoding='utf-8') as f: "
        "json.dump(d,f,ensure_ascii=False,indent=2)\n"
        "    os.replace(tmp,p)\n"
        "finally:\n"
        "    if os.path.exists(tmp): os.unlink(tmp)\n"
        "print('REGISTERED',len(items))\n"
    )
    rc, out = npu("python3 -c %s %s" % (
        shlex.quote(rpy),
        " ".join(shlex.quote(value) for value in
                 (REMOTE_ROOT, model, cat, pkg, "" if gb is None else "%.3f" % gb))), 120)
    if rc:
        raise DeliveryError("模型交付清单登记失败：%s" % (out or "")[-240:], rc)
    # 本机
    fp = os.path.join(ROOT, "_manifest", "corpus_status.json")
    with _CORPUS_WRITE_LOCK:
        try:
            if os.path.isfile(fp):
                d = json.load(open(fp, encoding="utf-8"))
                old = next((x for x in d.get("items", []) if x.get("model") == model), {})
                entry = dict(old)
                entry.update({"model": model, "category": cat, "status": "migrated",
                              "package": pkg, "source": "web", "ts": time.time()})
                if gb is not None:
                    entry["gb"] = round(float(gb), 3)
                    entry["size_bytes"] = int(float(gb) * 1073741824)
                    entry["size_measured_at"] = time.strftime("%F %T")
                items = [x for x in d.get("items", []) if x.get("model") != model]
                items.append(entry)
                d["items"] = items
                sc = {}
                for x in items:
                    k = x.get("status", "")
                    sc[k] = sc.get(k, 0) + 1
                d["status_count"] = sc
                d["total"] = len(items)
                fd, temporary = tempfile.mkstemp(prefix=".corpus-status-", dir=os.path.dirname(fp))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(d, f, ensure_ascii=False, indent=2)
                    os.replace(temporary, fp)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
        except Exception:  # noqa: BLE001
            pass

def download_model(model, job_id, c):
    """把模型从魔搭拉到算力服务器，并归位到对应分类目录。"""
    safe = model.replace("/", "__")
    cat = guess_category(model)
    dst = "%s/%s/%s" % (REMOTE_ROOT, cat, safe)
    emit(c, job_id, "prepare_env", "running",
         "语料库无此模型 → 从魔搭下载（归类：%s）" % CAT_CN.get(cat, cat))

    # 同一模型并发提交时只让一个真下，其余等缓存
    if not _acquire_download(model):
        emit(c, job_id, "prepare_env", "running",
             "已有其他任务在下载同一模型，等待其完成（避免重复下载抢带宽）…")
        _wait_download(model)
        rc0, out0 = npu("ls -d /tmp/ms_dl/models/%s/* 2>/dev/null | head -1"
                        % model.replace("/", "/"), 60)
        if out0.strip():
            src0 = out0.strip().splitlines()[0]
            rc1, _ = npu("mkdir -p %s && cp -rn %s/. %s/ 2>/dev/null" % (dst, src0, dst), 900)
            _release_download(model)
            _remote_dirs(force=True)
            emit(c, job_id, "prepare_env", "ok",
                 "复用已下载的缓存（未重复下载）：%s/（%.1f GB）"
                 % (dst.replace(REMOTE_ROOT, "语料库"), dir_size_gb(dst) or 0))
            return cat, dst
        _release_download(model)
    # 体积查询（ModelScope API 实测 47 秒）与下载**并行**：
    # 查到了就判定；查不到不影响下载，最后再用真实目录大小兜底。
    _size_box = {}

    def _probe_size():
        try:
            _size_box["gb"] = remote_model_size_gb(model)
        except Exception:  # noqa: BLE001
            _size_box["gb"] = None

    _st = threading.Thread(target=_probe_size, daemon=True)
    _st.start()

    def _cache_mb():
        """返回缓存目录当前 MB；失败返回 None。用于算本次增量。"""
        try:
            _rc, _out = npu("du -sm /tmp/ms_dl 2>/dev/null | cut -f1", 30)
            lines = [x.strip() for x in (_out or "").splitlines() if x.strip()]
            return int(lines[-1]) if lines else 0
        except Exception:  # noqa: BLE001
            return None

    # 下载前基线：之后的进度只报"本次新增"，不再报缓存目录的总量
    _base_mb = _cache_mb() or 0
    try:
        _st.join(3)          # 最多等 3 秒：尽量一开始就告诉用户这个模型多大
    except Exception:  # noqa: BLE001
        pass
    _exp0 = _size_box.get("gb")
    emit(c, job_id, "prepare_env", "running",
         "开始下载 %s（%s）"
         % (model, ("预计 %.2f GB" % _exp0) if _exp0 else "大小探测中，稍后补齐"))
    py = (
        "import sys\n"
        "from modelscope.hub.snapshot_download import snapshot_download\n"
        "d=snapshot_download(sys.argv[1], cache_dir='/tmp/ms_dl')\n"
        "print('DOWNLOADED', d)\n"
    )
    # 下载用 Popen 跑，边下边看体积查询的结果：超限立刻杀进程，不白等几十分钟
    _cmd = "cat > /tmp/_dl.py <<'PYEOF'\n%s\nPYEOF\npython3 /tmp/_dl.py %s" % (py, model)
    _p = subprocess.Popen(["bash", _npu_sh(), _cmd],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace")
    _killed = False
    _last_hb = time.time()
    _t0 = time.time()
    while True:
        try:
            _out, _ = _p.communicate(timeout=5)
            break
        except subprocess.TimeoutExpired:
            gb = _size_box.get("gb")
            if gb is not None and gb > MAX_MODEL_GB:
                _p.kill()
                _out, _ = _p.communicate()
                _killed = True
                break
            # 心跳：下载可能要几分钟，不发心跳前端会以为卡死了
            if time.time() - _last_hb > 30:
                _last_hb = time.time()
                cur_mb = _cache_mb()
                got = ""
                if cur_mb is not None:
                    delta = max(0, cur_mb - _base_mb)
                    exp = _size_box.get("gb")
                    got = "（本次已下载 %.2f GB" % (delta / 1024.0)
                    if exp:
                        try:
                            pct = max(0, min(99, int(delta / 1024.0 / float(exp) * 100)))
                        except Exception:  # noqa: BLE001
                            pct = 0
                        got += " / 预计 %.2f GB，%d%%" % (exp, pct)
                    else:
                        got += "，总量探测中"
                    got += "）"
                emit(c, job_id, "prepare_env", "running",
                     "下载中…%s 已用 %ds%s"
                     % (model.split("/")[-1], int(time.time() - _t0), got))
    out = _out or ""
    rc = _p.returncode
    if _killed:
        _release_download(model)
        enforce_size_limit(job_id, c, _size_box.get("gb"), "，下载中发现超限已中止")
        return None, None
    if rc != 0 or "DOWNLOADED" not in out:
        emit(c, job_id, "prepare_env", "failed",
             "下载失败：%s" % (out.strip().splitlines()[-1][:180] if out.strip() else "未知"))
        return None, None
    src = out.split("DOWNLOADED", 1)[1].strip().splitlines()[0].strip()
    rc, out2 = npu("mkdir -p %s && cp -rn %s/. %s/ 2>/dev/null; ls %s | wc -l"
                   % (dst, src, dst, dst), 900)
    _release_download(model)
    real_gb = dir_size_gb(dst)
    emit(c, job_id, "prepare_env", "running",
         "已下载并归档到 %s/（%s 个文件）%s"
         % (dst.replace(REMOTE_ROOT, "语料库"), out2.strip()[:8],
            ("，实测 %.1f GB" % real_gb) if real_gb is not None else ""))
    # 权威判定：用下载后的真实体积。超限直接失败，不进入探路（免得白跑一轮）
    if not enforce_size_limit(job_id, c, real_gb, "，下载后实测"):
        return None, None
    emit(c, job_id, "prepare_env", "ok",
         "体积校验通过：%.1f GB ≤ %d GB" % (real_gb or 0, MAX_MODEL_GB))
    _remote_dirs(force=True)
    return cat, dst



# ---------------------------------------------------------------- 错误分桶
# 对应 pitfall-index skill 的 A/B/C/D 证据特征分类
BUCKETS = [
    ("A · 环境与依赖",
     r"ModuleNotFoundError|No module named|requires the .* library|"
     r"依赖 .* 安装失败|cannot import name",
     "按需补装依赖；补装时必须带版本约束（numpy<2 / pyarrow<17），否则会带崩 NPU 栈"),
    ("B · 设备 API",
     r"device should be either|CUDA|\.cuda\(|npu_available|Device|device_type",
     "启用 NPU 兼容层（verify_device 补丁 + transfer_to_npu 重定向）"),
    ("E · 模型结构与自定义代码",
     r"does not recognize this architecture|Unrecognized model|"
     r"Should have a .* key|no file named|is not a valid JSON|"
     r"Unrecognized configuration class",
     "该模型是自定义架构，通用加载器无法覆盖；需按 README 写模型专用入口（逐步迁移）"),
    ("C · 算子",
     r"aclnn|AscendC|kernel|not implemented|Unsupported op|operator",
     "走 operator-bridge：判定能否复用 / 需 aclnn 或 AscendC 桥接"),
    ("D · 性能与资源",
     r"out of memory|OOM|HBM|timeout|RouteTimeout",
     "检查卡占用与显存；必要时降 batch 或换空闲卡"),
]


def classify_error(err):
    """把报错归到 A/B/C/D 桶，返回 (桶名, 建议动作)。"""
    if not err:
        return None, None
    for name, rx, advice in BUCKETS:
        if re.search(rx, err, re.I):
            return name, advice
    return "未分类", "需人工判读原始 traceback"


# ---------------------------------------------------------------- 环境指纹
# 复现包只在与「当初跑通时」同一套环境里才敢直接回放。
# 只存 loaded=true 而不存环境，就等于「配方命中 ≠ 现在能跑」——
# 实测就是这条让语料库里标"已迁移"的模型重跑失败（推理栈一升级全废）。
_FP = {"ts": 0.0, "data": None}
FP_TTL = 300


def env_fingerprint(force=False):
    """探针镜像 ID + 驱动/固件版本 -> 一个可比对的指纹。"""
    now = time.time()
    if not force and _FP["data"] and now - _FP["ts"] < FP_TTL:
        return _FP["data"]
    img = os.environ.get("PROBE_IMG", "model-corpus-probe:v8")
    cmd = ("docker images --no-trunc --format '{{.ID}}' %s 2>/dev/null | head -1; "
           "echo '---'; sed -n '1,3p' /usr/local/Ascend/driver/version.info 2>/dev/null; "
           "echo '---'; npu-smi info -t board -i 0 2>/dev/null "
           "| grep -iE 'firmware|software' | head -4") % img
    rc, out = npu(cmd, 90)
    parts = {"image": img, "image_id": "", "driver": "", "firmware": ""}
    if rc == 0:
        chunks = (out or "").split("---")
        parts["image_id"] = chunks[0].strip().splitlines()[0] if chunks and chunks[0].strip() else ""
        parts["driver"] = " ".join(x.strip() for x in (chunks[1].splitlines() if len(chunks) > 1 else []) if x.strip())[:200]
        parts["firmware"] = " ".join(x.strip() for x in (chunks[2].splitlines() if len(chunks) > 2 else []) if x.strip())[:200]
    import hashlib
    token = hashlib.sha256(("%s|%s|%s" % (parts["image_id"], parts["driver"],
                                           parts["firmware"])).encode()).hexdigest()[:16]
    parts["token"] = token if parts["image_id"] else ""
    parts["at"] = time.time()
    _FP["ts"], _FP["data"] = now, parts
    return parts


def _ssh_e():
    args = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
    if port := os.environ.get("MODEL_SSH_PORT"):
        args.extend(["-p", port])
    if key := os.environ.get("MODEL_SSH_KEY"):
        args.extend(["-i", os.path.expanduser(key)])
    return shlex.join(args)


def _probe_name(mdir):
    return os.path.basename(str(mdir).rstrip("/"))


def sync_probe_meta(mdir, timeout=180):
    """把远端 _probe/<M>/ 的结论同步回本地镜像。

    这一步原来是缺的：探针在算力机写 probe.json，平台在虚拟机读本地
    probe.json，两者从不同步。结果是平台永远看旧结论（实测 Qwen2.5
    远端 11-04 12:06 通过、本地还停在 10-19），新迁的模型也永远进不了
    复现包清单。返回 (ok, 同步到的文件名列表)。
    """
    name = _probe_name(mdir)
    local = os.path.join(ROOT, "_probe", name)
    try:
        os.makedirs(local, exist_ok=True)
        p = subprocess.run(
            ["rsync", "-az", "--max-size=8m", "--timeout=60", "-e", _ssh_e(),
             f"{MODEL_SSH_TARGET}:{REMOTE_ROOT}/_probe/{name}/", local + "/"],
            capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            return False, (p.stderr or "").strip().splitlines()[-1:] or ["rsync rc=%s" % p.returncode]
        return True, sorted(x for x in os.listdir(local) if os.path.isfile(os.path.join(local, x)))
    except Exception as e:  # noqa: BLE001
        return False, ["%s: %s" % (type(e).__name__, str(e)[:120])]


def demote_failed_entry(mdir):
    """上一次 LOAD-FAIL 的 entry.py 不要原样重放。

    否则每轮回放都会撞同一个错，再把 28 轮预算重新烧一遍（tacotron2 实测）。
    """
    mark = os.path.join(ROOT, "_probe", _probe_name(mdir), "entry_failed.json")
    if not os.path.isfile(mark):
        return "NONE", ""
    try:
        sha = str(json.load(open(mark, encoding="utf-8")).get("sha16") or "")
    except Exception:  # noqa: BLE001
        return "NONE", ""
    if not sha:
        return "NONE", ""
    cmd = ("M='%s'; [ -f \"$M/entry.py\" ] && S=$(sha256sum \"$M/entry.py\" | cut -c1-16) || S=''; "
           "echo \"S=$S\"; if [ -n \"$S\" ] && [ \"$S\" = \"%s\" ]; then "
           "mv \"$M/entry.py\" \"$M/entry.py.failed-%s\" && echo DEMOTED; fi"
           % (mdir, sha, time.strftime("%Y%m%d-%H%M%S")))
    rc, out = npu(cmd, 60)
    cur = ""
    for line in (out or "").splitlines():
        if line.startswith("S="):
            cur = line[2:].strip()
    if "DEMOTED" in (out or ""):
        try:
            os.unlink(mark)
        except OSError:
            pass
        return "DEMOTED", sha
    return "OK", cur


def mark_entry_failed(mdir, sha16):
    d = os.path.join(ROOT, "_probe", _probe_name(mdir))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "entry_failed.json"), "w", encoding="utf-8") as fh:
        json.dump({"sha16": sha16, "at": time.strftime("%F %T")}, fh)


def install_replay_entry(mdir, model):
    """把交付包里的专用入口落位到语料目录，让探针走「专用入口」分支。

    实测：111 个交付包里有 entry.py，语料目录里只有 6 个。entry.py 是当年
    真正让模型跑通的东西，它没落位，重跑就只能走通用探针再失败一次 ——
    这就是"配方命中却跑不通"的第二个根源。
    返回 ("HAVE"|"INSTALLED"|"NONE", entry sha16 或 "")。
    """
    name = _probe_name(mdir)
    pkg = model.replace("/", "-").lower()
    # 交付包里的 entry.py 有 30/116 与通用探针 probe_model.py 字节相同，那不是专用
    # 入口。以前会照样装回模型目录，probe.sh 于是走"专用入口"分支跑通用探针，
    # 必然 LOAD-FAIL 并升级 Agent。这里按 sha 识别并忽略。
    cmd = ("M='%(mdir)s'; PK='%(root)s/_delivery/%(pkg)s/entry.py'; "
           "GEN='%(root)s/_probe/probe_model.py'; "
           "G=$(sha256sum \"$GEN\" 2>/dev/null | cut -d' ' -f1); "
           "isprobe(){ grep -q 'ROUTE_ORDER' \"$1\" 2>/dev/null && grep -q 'routes_tried' \"$1\" 2>/dev/null; }; "
           "if [ -f \"$M/entry.py\" ]; then "
           "  if isprobe \"$M/entry.py\"; then "
           "    mv \"$M/entry.py\" \"$M/entry.py.scaffold-$(date +%%Y%%m%%d-%%H%%M%%S)\" && S=SCAFFOLD_REMOVED; "
           "  else S=HAVE; fi; "
           "elif [ -f \"$PK\" ]; then "
           "  if isprobe \"$PK\"; then S=SCAFFOLD; "
           "  else cp -a \"$PK\" \"$M/entry.py\" && S=INSTALLED; fi; "
           "else S=NONE; fi; "
           "echo \"ENTRY=$S\"; sha256sum \"$M/entry.py\" 2>/dev/null | cut -c1-16"
           % {"mdir": mdir, "root": REMOTE_ROOT, "pkg": pkg})
    rc, out = npu(cmd, 60)
    state, sha = "UNKNOWN", ""
    for line in (out or "").splitlines():
        line = line.strip()
        if line.startswith("ENTRY="):
            state = line.split("=", 1)[1].strip()
        elif re.fullmatch(r"[0-9a-f]{16}", line):
            sha = line
    return state, sha


def decide_route(model):
    """判定这条任务该走「复现包回放」还是「Agent 适配」。

    返回 {"route": "replay"|"agent", "why": str, "fp": {...}, "recipe": {...}}
    """
    r = load_recipes().get(model)
    fp = env_fingerprint()
    if not r:
        return {"route": "agent", "recipe": None, "fp": fp,
                "why": "无复现包：该模型从未在本平台跑通过，走首次探测 + Agent 适配"}
    rfp = (r.get("fingerprint") or {})
    if not rfp.get("token"):
        return {"route": "replay", "recipe": r, "fp": fp, "legacy": True,
                "why": "命中历史配方（未记录环境指纹）：先按原样回放一次验证，通过后自动补指纹"}
    if rfp.get("token") != fp.get("token"):
        return {"route": "agent", "recipe": r, "fp": fp,
                "why": "复现包环境指纹与当前不一致（配方记录 %s，当前 %s）→ 需重新适配"
                       % (rfp.get("token"), fp.get("token"))}
    return {"route": "replay", "recipe": r, "fp": fp,
            "why": "命中复现包且环境指纹一致：直接回放，不调用 Agent"}


# ---------------------------------------------------------------- Agent 配置
def _agent_key():
    """按优先级找 API Key：env > 配置的密钥文件 > 本地 agent.key。"""
    env = os.environ.get("MODEL_AGENT_KEY")
    if env:
        return env.strip()
    for p in (os.environ.get("MODEL_AGENT_KEY_FILE"),
              os.path.join(ROOT, "_platform", "agent.key")):
        if p and os.path.isfile(p):
            try:
                return open(p, encoding="utf-8").read().strip()
            except Exception:  # noqa: BLE001
                continue
    return ""


def agent_config():
    return {
        "enabled": os.environ.get("MODEL_AGENT_ENABLED", "1") not in ("0", "false", "False"),
        "base_url": os.environ.get("MODEL_AGENT_BASE_URL", "https://api.deepseek.com/v1"),
        "model": os.environ.get("MODEL_AGENT_MODEL", "deepseek-v4.1-flash-1017"),
        "key": _agent_key(),
        # 源码型仓库（E 桶）在 16 轮里常常刚装完依赖就到顶，默认放宽到 28 轮；
        # 环境变量仍可覆盖。
        "max_turns": int(os.environ.get("MODEL_AGENT_MAX_TURNS", "28")),
        "max_wall": float(os.environ.get("MODEL_AGENT_MAX_WALL", "2700")),
        # 代码类动作很长，1600 tokens 会被截断成非法 JSON（实测连续两轮解析失败）
        # entry.py 动辄 9-10KB，4000 tokens 装不下会被截断成非法 JSON，
        # 实测每次运行因此白丢 4-7 轮。
        "max_tokens": int(os.environ.get("MODEL_AGENT_MAX_TOKENS", "8000")),
    }


# ---------------------------------------------------------------- Agent 沙箱
class AgentSandbox(object):
    """Agent 能做的全部事情。工具 = 白名单，路径 = 锁在模型目录内。

    设计原则：给 agent 真正的动手能力（容器内跑代码、改入口），
    但不给它改平台、改别的模型、改权重的能力。
    """

    def __init__(self, cat, mdir, card, job_id, c):
        self.cat = cat
        self.mdir = str(mdir).rstrip("/")
        self.name = _probe_name(mdir)
        self.card = card
        self.job_id = job_id
        self.c = c
        self.turn = 0
        self.probe_runs = 0
        self.last_probe_tail = []
        self.wrote_entry = False

    # -- 路径与安全 -------------------------------------------
    def _rel(self, p):
        p = str(p or ".").strip()
        if p.startswith("/"):
            # 允许写绝对路径但必须落在模型目录内
            if not os.path.normpath(p).startswith(os.path.normpath(self.mdir)):
                raise ValueError("路径越界（只允许模型目录内）：%s" % p)
            return os.path.relpath(os.path.normpath(p), self.mdir)
        r = os.path.normpath(p)
        if r == ".." or r.startswith("../"):
            raise ValueError("路径越界（不允许向上）：%s" % p)
        return r

    def _abs(self, p):
        r = self._rel(p)
        return os.path.join(self.mdir, r) if r != "." else self.mdir

    def _emit(self, status, msg):
        emit(self.c, self.job_id, "adapt", status, "🤖 " + msg)

    # -- 工具 --------------------------------------------------
    def tool_list_dir(self, path="."):
        d = self._abs(path)
        rc, out = npu("find %s -maxdepth 1 -printf '%%f\\t%%y\\t%%s\\n' 2>/dev/null | sort | head -80"
                      % d, 60)
        if rc != 0:
            return {"ok": False, "error": "列目录失败：%s" % (out or "")[:200]}
        rows = []
        for line in (out or "").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0] not in (".",):
                rows.append("%s%s  %s B" % (parts[0], "/" if parts[1] == "d" else "",
                                            parts[2]))
        return {"ok": True, "path": path, "files": rows}

    def tool_read_text(self, path, max_bytes=12000):
        f = self._abs(path)
        n = max(200, min(int(max_bytes or 12000), 60000))
        rc, out = npu("head -c %d -- %s 2>/dev/null" % (n, f), 60)
        if rc != 0 or not (out or "").strip():
            return {"ok": False, "error": "读不到或为空：%s" % path}
        return {"ok": True, "path": path, "content": out[:n]}

    def tool_write_entry(self, content):
        content = str(content or "")
        if len(content) > 200000:
            return {"ok": False, "error": "入口文件过大（%d 字节）" % len(content)}
        try:
            compile(content, "entry.py", "exec")
        except SyntaxError as e:
            return {"ok": False, "error": "Python 语法错误（第 %s 行）：%s"
                    % (e.lineno, e.msg)}
        import base64
        b64 = base64.b64encode(content.encode("utf-8")).decode()
        target = os.path.join(self.mdir, "entry.py")
        cmd = ("T='%s'; [ -f \"$T\" ] && cp -a \"$T\" \"$T.bak-$(date +%%Y%%m%%d-%%H%%M%%S)\"; "
               "echo '%s' | base64 -d > \"$T.tmp\" && mv \"$T.tmp\" \"$T\" && "
               "python3 -m py_compile \"$T\" && echo WROTE_OK && sha256sum \"$T\" | cut -c1-16"
               % (target, b64))
        rc, out = npu(cmd, 120)
        if "WROTE_OK" not in (out or ""):
            return {"ok": False, "error": "写入失败：%s" % (out or "")[-300:]}
        self.wrote_entry = True
        sha = ""
        for line in (out or "").splitlines():
            if re.fullmatch(r"[0-9a-f]{16}", line.strip()):
                sha = line.strip()
        self._emit("ok", "已写入专用入口 entry.py（%d 字节，sha %s）" % (len(content), sha))
        return {"ok": True, "bytes": len(content), "sha256_16": sha,
                "note": "已写入。用 run_probe 复验；判定只认 VERDICT=LOAD-OK。"}

    def tool_patch_json(self, path, patch):
        if not isinstance(patch, dict) or not patch:
            return {"ok": False, "error": "patch 必须是非空对象"}
        import base64
        f = self._abs(path)
        b64 = base64.b64encode(json.dumps(patch, ensure_ascii=False).encode()).decode()
        py = (
            "import base64,json,os,shutil,sys\n"
            "f=sys.argv[1]\n"
            "patch=json.loads(base64.b64decode(sys.argv[2]).decode())\n"
            "shutil.copy2(f, f+'.bak')\n"
            "d=json.load(open(f,encoding='utf-8'))\n"
            "d.update(patch)\n"
            "json.dump(d, open(f,'w',encoding='utf-8'), ensure_ascii=False, indent=2)\n"
            "print('PATCHED', list(patch.keys()))\n")
        b64py = base64.b64encode(py.encode()).decode()
        cmd = ("echo '%s' | base64 -d > /tmp/_pj.py && python3 /tmp/_pj.py '%s' '%s'"
               % (b64py, f, b64))
        rc, out = npu(cmd, 60)
        if "PATCHED" not in (out or ""):
            return {"ok": False, "error": "改 json 失败：%s" % (out or "")[-260:]}
        return {"ok": True, "result": (out or "").strip()[:200]}

    def tool_run_py(self, code, timeout=300):
        code = str(code or "")
        if not code.strip():
            return {"ok": False, "error": "code 为空"}
        if len(code) > 40000:
            return {"ok": False, "error": "单次代码过长（>40KB）"}
        bad = re.search(r"\b(rm\s+-rf\s+/|shutil\.rmtree\(\s*['\"]/"
                        r"|os\.system\(\s*['\"]rm)", code)
        if bad:
            return {"ok": False, "error": "拒绝执行：疑似破坏性命令（%s）" % bad.group(0)[:40]}
        import base64
        self.turn += 1
        fn = "turn_%02d.py" % self.turn
        b64 = base64.b64encode(code.encode("utf-8")).decode()
        cmd = ("D='%s/_probe/%s/_agent'; mkdir -p \"$D\"; "
               "echo '%s' | base64 -d > \"$D/%s\"; echo SCRIPT_OK"
               % (REMOTE_ROOT, self.name, b64, fn))
        rc, out = npu(cmd, 60)
        if "SCRIPT_OK" not in (out or ""):
            return {"ok": False, "error": "下发脚本失败：%s" % (out or "")[-200:]}
        rc2, out2 = npu("cd %s/_probe && bash agent_exec.sh %s %s %d %s"
                        % (REMOTE_ROOT, self.cat, self.name, self.card, fn),
                        max(60, min(int(timeout or 300), 600)))
        txt = out2 or ""
        if rc2 == 124:
            return {"ok": True, "timeout": True, "stdout_tail": txt[-2500:] or "（超时且无输出）"}
        return {"ok": True, "stdout_tail": txt[-3500:]}

    def tool_run_probe(self):
        self.probe_runs += 1
        ok, err, tail = _run_probe(self.job_id, self.c, self.cat, self.mdir, self.card)
        self.last_probe_tail = tail
        return {"ok": True, "passed": bool(ok), "error": (err or "")[:400],
                "stdout_tail": "\n".join(tail[-45:])}


# ---------------------------------------------------------------- Agent 入口
ENV_RX = [
    re.compile(r"KeyError: 'flash_attn'"),
    re.compile(r"cannot import name '(FlashCrossAttention|flash_attn_\w+)'"),
    re.compile(r"requires 'torch-cluster'"),
    re.compile(r"AclSetCompileopt|GEInitializeV2|SetPrecisionMode"),
    re.compile(r"Torch not compiled with CUDA enabled"),
    re.compile(r"libascend_hal\.so"),
    re.compile(r"Failed to load the backend extension"),
]


def _is_env_error(err):
    """共享层（镜像/桩/PYTHONPATH/算子）缺陷，而不是模型不兼容。

    这类问题重试无意义：Agent 在容器里改不动镜像和桩，只会白烧 28 轮。
    """
    text = str(err or "")
    return any(rx.search(text) for rx in ENV_RX)


def run_agent(job_id, c, model, cat, mdir, card, decision, first_tail, first_err):
    """让 agent 上手；返回 dict（含 ok / transcript 路径 / 结论）。

    注意：agent 自己说 ok 不算数，调用方必须再用 _run_probe 复验一次。
    """
    import agent_bridge
    cfg = agent_config()
    if not cfg["enabled"]:
        return {"ok": False, "skipped": True,
                "summary": "Agent 已被 MODEL_AGENT_ENABLED=0 关闭", "transcript": None}
    client = agent_bridge.LlmClient(cfg["base_url"], cfg["key"], cfg["model"],
                                 max_tokens=cfg.get("max_tokens", 4000))
    if not client.available():
        emit(c, job_id, "adapt", "warn",
             "Agent 未就绪：缺少 API Key（%s）—— 本条只能按普通失败处理"
             % ("已禁用" if not cfg["enabled"] else "找不到 key"))
        return {"ok": False, "skipped": True,
                "summary": "Agent 未配置 API Key", "transcript": None}

    box = AgentSandbox(cat, mdir, card, job_id, c)
    loop = agent_bridge.AgentLoop(
        client, box,
        emit=lambda ph, st, msg: emit(c, job_id, ph, st, msg),
        log=lambda m: emit(c, job_id, "adapt", "running", m[:400]) if False else None,
        max_turns=cfg["max_turns"], max_wall=cfg["max_wall"])

    emit(c, job_id, "adapt", "running",
         "Agent 介入：模型 %s（%s 类），模型目录 %s" % (model, cat, mdir))
    if decision.get("recipe") is None:
        emit(c, job_id, "adapt", "running",
             "介入原因：%s" % decision.get("why"))
    else:
        emit(c, job_id, "adapt", "running", "介入原因：%s" % decision.get("why"))

    brief = build_agent_brief(model, cat, mdir, decision, first_tail, first_err, box)
    res = loop.run(brief)
    tp = os.path.join(ROOT, "_probe", _probe_name(mdir), "agent.jsonl")
    loop.dump_jsonl(tp)
    res["transcript"] = tp if os.path.isfile(tp) else None
    res["sandbox"] = {"probe_runs": box.probe_runs, "wrote_entry": box.wrote_entry}
    return res


def build_agent_brief(model, cat, mdir, decision, first_tail, first_err, box):
    """把「现场证据」一次性交给 agent：目录、配置、上次输出、坑库、已有入口。"""
    pf = profile_model(mdir)
    lines = [
        "## 任务",
        "模型：%s" % model,
        "分类：%s" % cat,
        "模型目录：%s（容器内挂载为 /workspace/model，只读）" % mdir,
        "目标：让 run_probe 打印 VERDICT=LOAD-OK —— 即模型在 NPU 上真的加载 + 跑通一次前向。",
        "",
        "## 路线判定",
        decision.get("why") or "",
        "",
        "## 目录画像",
        "文件数 %s；标准配置 %s；架构 %s；权重文件 %s 个"
        % (pf.get("files"), "/".join(pf.get("configs") or ["无"]) or "无",
           pf.get("arch") or "未知", pf.get("weights")),
    ]
    # ---- 历史适配知识注入 ----
    # 曾经的失败模式：配方里明明写着"怎么跑通过"，模型目录里也有 ADAPTATION.md，
    # 但 Agent 从第 1 轮开始重新探索，16 轮烧完还没进到加载。这里把历史结论
    # 直接放进 brief，并要求先核对再动手。
    def _read_model_file(name, limit):
        p = os.path.join(mdir, name)
        try:
            if mdir.startswith(REMOTE_ROOT):
                rc, out = npu("head -c %d -- '%s'" % (limit, p), 45)
                return out[:limit] if rc == 0 and out.strip() else ""
            if os.path.isfile(p):
                return open(p, encoding="utf-8", errors="replace").read()[:limit]
        except Exception:  # noqa: BLE001
            pass
        return ""

    _rec = decision.get("recipe") or {}
    _hist = []
    if _rec.get("note"):
        _hist.append("配方注记：%s" % str(_rec["note"])[:1500])
    if _rec.get("metrics"):
        try:
            _hist.append("配方指标：%s" % json.dumps(_rec["metrics"], ensure_ascii=False)[:700])
        except Exception:  # noqa: BLE001
            pass
    if _rec.get("autodeps"):
        _hist.append("配方依赖：%s" % ",".join(str(x) for x in _rec["autodeps"]))
    _adapt = _read_model_file("ADAPTATION.md", 7000)
    if _adapt:
        _hist.append("模型目录 ADAPTATION.md（前次适配留下的结论）：\n" + _adapt)
    _scaffold = False
    _ent_path = os.path.join(mdir, "entry.py")
    try:
        if mdir.startswith(REMOTE_ROOT):
            rc, out = npu("sha256sum -- '%s' '%s/_probe/probe_model.py' 2>/dev/null"
                          % (_ent_path, REMOTE_ROOT), 45)
            _shas = [l.split()[0] for l in (out or "").splitlines() if l.strip()]
            _scaffold = len(_shas) == 2 and _shas[0] == _shas[1]
        elif os.path.isfile(_ent_path):
            _scaffold = (open(_ent_path, "rb").read()
                         == open(os.path.join(ROOT, "_probe", "probe_model.py"), "rb").read())
    except Exception:  # noqa: BLE001
        _scaffold = False

    if _hist:
        lines += ["", "## 历史适配知识（平台注入，禁止从零重新探索）"] + _hist
        lines += ["", "要求：先逐条核对上面的历史结论；能直接复现就不要重新试探；",
                  "只有当历史做法与当前报错明确冲突时才换路线，并说明冲突在哪里。"]
    if _scaffold:
        lines += ["", "## 入口状态警告",
                  "模型目录里的 entry.py 是通用探针 probe_model.py 的逐字节副本，",
                  "不是专用入口，回放必然失败。必须写出真正的专用 entry.py：",
                  "接受 --model / --out，结尾打印 VERDICT=LOAD-OK 或 VERDICT=LOAD-FAIL。"]

    # ---- 路线卡：按模型特征注入已验证的适配套路 ----
    # 卡片放在 <CORPUS>/_probe/_route_cards/*.md，首行 SIGNALS 决定是否注入。
    # 只喂给 Agent，不改探针行为。
    import glob as _glob
    _sig = set()
    try:
        _cmd = ("find '%s' -maxdepth 3 \\( -name '*.ckpt' -o -name 'wrapper.py' "
                "-o -name '*.pth' -o -name '*.safetensors' -o -name 'model_index.json' "
                "-o -name 'hyperparams.yaml' \\) -printf '%%f\\n' 2>/dev/null | head -60" % mdir)
        _rc, _out = npu(_cmd, 60)
        _names = [l.strip().lower() for l in (_out or "").splitlines() if l.strip()]
        if any(n.endswith(".ckpt") for n in _names):
            _sig.add("ckpt")
        if "wrapper.py" in _names:
            _sig.add("wrapper")
        if any(n.endswith(".pth") for n in _names):
            _sig.add("pth")
        if any(n.endswith(".safetensors") for n in _names):
            _sig.add("safetensors")
        if "model_index.json" in _names:
            _sig.add("model_index")
        if "hyperparams.yaml" in _names:
            _sig.add("hyperparams")
    except Exception:  # noqa: BLE001
        _sig = set()
    _picked = []
    _cards_dir = os.path.join(ROOT, "_probe", "_route_cards")
    if os.path.isdir(_cards_dir):
        for _cp in sorted(_glob.glob(os.path.join(_cards_dir, "*.md"))):
            if os.path.basename(_cp).lower() in ("readme.md", "index.md"):
                continue      # 卡库说明，不是卡片
            try:
                _txt = open(_cp, encoding="utf-8", errors="replace").read()
            except Exception:  # noqa: BLE001
                continue
            _head = "\n".join(_txt.splitlines()[:5])   # SIGNALS 必须在开头
            _m = re.search(r"^SIGNALS:\s*(.+)$", _head, re.M)
            if not _m:
                continue
            _want = {x.strip().lower() for x in _m.group(1).split(",") if x.strip()}
            if "always" in _want or (_want & _sig):
                _picked.append((os.path.basename(_cp), _txt[:4200]))
        # 通用契约优先，其余最多两张
        _picked.sort(key=lambda x: 0 if "always" in x[1][:200] else 1)
        _picked = _picked[:3]   # contract + routing(always) + 特征卡(ckpt/wrapper)
    if _picked:
        lines += ["", "## 已知路线卡（按本模型特征匹配，优先采用，不要重新发明）"]
        for _name, _txt in _picked:
            lines += ["", "### 路线卡：%s" % _name, _txt]

    lines += ["", "## 收工要求（平台会检查）",
              "1. 必须用 write_entry 把跑通的加载方式写成模型目录的 entry.py。"
              "只写在临时 run_py 里，下次回放还会失败，平台会在事件里告警。",
              "2. entry.py 要自解释：docstring 写清模型结构、用哪个权重文件、"
              "需要哪些额外依赖、踩过哪些坑——它是唯一的交接文件。",
              "3. 需要额外 pip 包时：写在 entry.py 顶部注释里，并在 finish 的结论里"
              "明确写「需要专用镜像 + 包名列表」。平台目前不会自动构建镜像，"
              "人工据此建（参考 _runtime_builds/<model>-<日期>/ 的做法），否则换个容器又缺包。",
              "4. 最后用 run_probe 复验，只认 VERDICT=LOAD-OK，不要伪报。"]

    # ---- 上一轮 Agent 的记录（跨轮记忆）----
    def _prev_agent_digest():
        pj = os.path.join(ROOT, "_probe", _probe_name(mdir), "agent.jsonl")
        try:
            if os.path.isfile(pj):
                with open(pj, encoding="utf-8", errors="replace") as fh:
                    out = "".join(fh.readlines()[-14:])
                rc = 0
            else:
                rc, out = npu("tail -n 14 -- '%s' 2>/dev/null" % pj, 45)
        except Exception:  # noqa: BLE001
            return ""
        if rc != 0 or not (out or "").strip():
            return ""
        rows = []
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            act = r.get("action") or r.get("kind") or ""
            obs = (r.get("observation") or r.get("error") or "").replace("\n", " ")
            rows.append("轮%s %s：%s" % (r.get("turn"), act, obs[:240]))
        return "\n".join(rows[-10:])

    _prev = _prev_agent_digest()
    if _prev:
        lines += ["", "## 上一轮 Agent 记录（同一模型；结论可直接复用，禁止重复探索）", _prev]

    cfg = None
    for fn in ("config.json", "configuration.json"):
        try:
            p = os.path.join(mdir, fn)
            if mdir.startswith(REMOTE_ROOT):
                rc, out = npu("head -c 3000 -- '%s'" % p, 45)
                if rc == 0 and out.strip():
                    cfg = (fn, out[:3000])
                    break
            elif os.path.isfile(p):
                cfg = (fn, open(p, encoding="utf-8", errors="replace").read()[:3000])
                break
        except Exception:  # noqa: BLE001
            continue
    if cfg:
        lines += ["", "## %s（截断）" % cfg[0], "```json", cfg[1], "```"]

    ent = os.path.join(mdir, "entry.py")
    ent_txt = ""
    if os.path.isfile(ent):
        ent_txt = open(ent, encoding="utf-8", errors="replace").read()[:7000]
    elif mdir.startswith(REMOTE_ROOT):
        rc, out = npu("head -c 7000 -- '%s'" % ent, 45)
        if rc == 0 and out.strip():
            ent_txt = out
    if ent_txt:
        lines += ["", "## 已有专用入口 entry.py（%d 字节，这是你的起点，可改）" % len(ent_txt),
                  "```python", ent_txt, "```"]
    else:
        lines += ["", "## 无专用入口（将走通用探针）"]

    if first_tail:
        lines += ["", "## 上次探针输出（末尾 40 行）", "```",
                  "\n".join(first_tail[-40:])[:5000], "```"]
    if first_err:
        bucket, advice = classify_error(first_err)
        lines += ["", "## 报错", first_err[:600], "",
                  "分桶：%s；建议方向：%s" % (bucket, advice)]
        hits = diagnose(first_err, 2)
        if hits:
            lines += ["", "## 坑库命中"]
            for i, h in enumerate(hits, 1):
                lines.append("%d. [%s桶] %s → %s" % (i, h["bucket"], h["symptom"][:90],
                                                    (h["direction"] or "")[:160]))
    lines += ["", "现在开始。第一步先看证据，不要急着写 entry.py。", ""]
    lines += [
        "## 平台约定（重要，别重复踩）",
        "· 容器内 PYTHONPATH 已含 /workspace/probe，可直接 `import npu_shim` 并 "
        "`npu_shim.apply_all()` —— 它会补齐 7 类兼容补丁（verify_device 接受 npu、"
        "torch.cuda.* 重定向、config 缺的生成参数、transformers 新版属性、torchaudio 旧 API 等）。"
        "探针自己也会打这些补丁，所以你写的 entry.py 也应当先 apply，否则 run_py 里手动验证"
        "会出现 probe 里本来没有的报错。",
        "· run_py 单次可接受最长 40KB 代码，正常写即可，不必为了短而拆碎。",
        "· run_py 是独立进程，模型每轮都要重新 from_pretrained；大模型加载慢，优先用一次脚本"
        "把「验证 + 打印结论」做完。",
        "· 写 entry.py 时：--out 传进来的值是 `/workspace/out/entry_result.json`，"
        "两种写法平台都支持（直接当文件写，或当目录用并在其下写 entry_result.json，"
        "平台会自动拍平）；最后必须打印 VERDICT=LOAD-OK / VERDICT=LOAD-FAIL。",
    ]
    return "\n".join(lines)


def profile_model(mdir):
    """画像：读配置，说明这是什么模型（对应 model-profile skill）。

    路径可能在算力服务器上（权重存那边），此时改用 SSH 读取。
    """
    import glob
    if mdir.startswith(REMOTE_ROOT) and not os.path.isdir(mdir):
        py = (
            "import glob,json,os,sys\n"
            "d=sys.argv[1]\n"
            "i={'files':len(os.listdir(d)),'configs':[],'weights':0}\n"
            "for fn in ('configuration.json','config.json','model_index.json','hyperparams.yaml'):\n"
            "    if os.path.isfile(os.path.join(d,fn)): i['configs'].append(fn)\n"
            "cf=os.path.join(d,'config.json')\n"
            "if os.path.isfile(cf):\n"
            "    try:\n"
            "        c=json.load(open(cf,encoding='utf-8'))\n"
            "        i['arch']=c.get('architectures') or c.get('model_type')\n"
            "    except Exception: pass\n"
            "w=[]\n"
            "for e in ('.safetensors','.bin','.pt','.pth','.ckpt'):\n"
            "    w+=glob.glob(os.path.join(d,'**','*'+e),recursive=True)\n"
            "i['weights']=len(w)\n"
            "print('PROFILE',json.dumps(i,ensure_ascii=False))\n"
        )
        rc, out = npu("cat > /tmp/_pf.py <<'PYEOF'\n%s\nPYEOF\npython3 /tmp/_pf.py %s"
                      % (py, mdir), 120)
        for line in out.splitlines():
            if line.startswith("PROFILE"):
                try:
                    info = json.loads(line[len("PROFILE"):].strip())
                    info.setdefault("configs", [])
                    info["dir"] = mdir
                    return info
                except Exception:  # noqa: BLE001
                    break
        return {"dir": mdir, "files": 0, "configs": [], "weights": 0, "arch": None}

    info = {"dir": mdir, "files": len(os.listdir(mdir))}
    for fn in ("configuration.json", "config.json", "model_index.json",
               "hyperparams.yaml"):
        fp = os.path.join(mdir, fn)
        if os.path.isfile(fp):
            info.setdefault("configs", []).append(fn)
    try:
        cf = os.path.join(mdir, "config.json")
        if os.path.isfile(cf):
            c = json.load(open(cf, encoding="utf-8"))
            info["arch"] = c.get("architectures") or c.get("model_type")
    except Exception:  # noqa: BLE001
        pass
    w = []
    for ext in (".safetensors", ".bin", ".pt", ".pth", ".ckpt"):
        w += glob.glob(os.path.join(mdir, "**", "*" + ext), recursive=True)
    info["weights"] = len(w)
    return info


# ---------------------------------------------------------------- 迁移执行
STAGE_RULES = [
    (re.compile(r"\[npu_shim\]"), ("adapt", "ok", "NPU 兼容层就绪")),
    (re.compile(r"补装: |\"autodeps\": \[[^\]]"), ("prepare_env", "running", "补装缺失依赖")),
    (re.compile(r"VERDICT=LOAD-OK"), ("validate_infer", "ok", "模型加载成功")),
    (re.compile(r"VERDICT=LOAD-FAIL"), ("validate_infer", "failed", "模型加载失败")),
]


def _run_probe(job_id, c, cat, mdir, card):
    """跑一次探针（专用入口优先），把过程按阶段规则推给前端。

    返回 (ok, err, tail_lines)。ok 只认 stdout 里的 VERDICT=LOAD-OK ——
    这是容器里真的跑完一次加载+前向才打印的那一行。
    """
    remote_cmd = ("cd %s/_probe && PROBE_ROUTE_TIMEOUT=%s bash probe.sh %s %s %d"
                  % (REMOTE_ROOT, os.environ.get("PROBE_ROUTE_TIMEOUT", "240"),
                     cat, _probe_name(mdir), card))
    p = subprocess.Popen(["bash", _npu_sh(), remote_cmd],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", start_new_session=True)
    verdict, err, tail = None, None, []
    emitted = set()
    for line in p.stdout:
        line = line.rstrip("\n")
        if line.strip():
            tail.append(line)
            if len(tail) > 60:
                tail.pop(0)
        for rx, (ph, st, msg) in STAGE_RULES:
            if rx.search(line) and msg not in emitted:
                emitted.add(msg)
                emit(c, job_id, ph, st, msg)
        if "VERDICT=" in line:
            verdict = "LOAD-OK" in line
        if line.startswith("ERROR:"):
            err = line[6:].strip()[:300]
    p.wait(timeout=60)
    return bool(verdict), err, tail


def replayability(mdir, model):
    """返回 (ok, checks, blockers, facts)；必要时把本次镜像钉回 runtime_image.txt。"""
    facts = {}
    cmd = ("M='%s'; "
           "E=no; [ -f \"$M/entry.py\" ] && E=yes; "
           "P=no; if [ -f \"$M/entry.py\" ] && grep -q ROUTE_ORDER \"$M/entry.py\" 2>/dev/null "
           "&& grep -q routes_tried \"$M/entry.py\" 2>/dev/null; then P=yes; fi; "
           "S=no; for f in config.json configuration.json model_index.json hyperparams.yaml; do "
           "[ -f \"$M/$f\" ] && S=yes; done; "
           "I=no; [ -f \"$M/infer.py\" ] && I=yes; "
           "R=''; [ -f \"$M/runtime_image.txt\" ] && R=$(tr -d '\n' < \"$M/runtime_image.txt\"); "
           "X=no; if [ -n \"$R\" ] && docker image inspect \"$R\" >/dev/null 2>&1; then X=yes; fi; "
           "echo \"E=$E|P=$P|S=$S|I=$I|R=$R|X=$X\""
           % mdir)
    rc, out = npu(cmd, 90)
    for line in (out or "").splitlines():
        if line.startswith("E=") and "|" in line:
            for kv in line.strip().split("|"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    facts[k] = v
            break

    # 读配方（成功作业会在这里写好指纹）
    rec = {}
    rp = os.path.join(ROOT, "_probe", _probe_name(mdir), "recipe.json")
    if os.path.isfile(rp):
        try:
            rec = json.load(open(rp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            rec = {}

    # 镜像缺失就用本次指纹里的 image_id 补钉（这是"当时真的用的那个镜像"）
    if not facts.get("R"):
        image_id = ((rec.get("fingerprint") or {}).get("image_id") or "").strip()
        if image_id:
            npu("printf '%%s\\n' '%s' > \"%s/runtime_image.txt\"" % (image_id, mdir), 45)
            facts["R"] = image_id
            facts["X"] = "yes" if npu("docker image inspect '%s' >/dev/null 2>&1 && echo ok" % image_id, 45)[1].strip() == "ok" else "no"
            facts.setdefault("pinned_now", "yes")

    autodeps = rec.get("autodeps")
    checks = {
        "R1_entry_or_route": bool(
            (facts.get("E") == "yes" and facts.get("P") != "yes")
            or facts.get("S") == "yes" or facts.get("I") == "yes"),
        "R2_pinned_image": bool(facts.get("R")) and facts.get("X") == "yes",
        "R3_deps_known": isinstance(autodeps, list) or (bool(facts.get("R")) and facts.get("X") == "yes"),
        "R4_fingerprint": bool((rec.get("fingerprint") or {}).get("token")),
    }
    blockers = [k for k, v in checks.items() if not v]
    return (not blockers), checks, blockers, facts


def _mark_replayable(mdir, model):
    """把可回放性写进配方，并返回阻塞项列表。"""
    ok, checks, blockers, facts = replayability(mdir, model)
    rp = os.path.join(ROOT, "_probe", _probe_name(mdir), "recipe.json")
    try:
        rec = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else {}
        rec["replayable"] = ok
        rec["replay_checks"] = checks
        rec["replay_blockers"] = blockers
        rec["replay_checked_at"] = time.strftime("%F %T")
        if facts.get("R"):
            rec["runtime_image"] = facts["R"]
        json.dump(rec, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass
    return ok, blockers, facts


def _persist_recipe(job_id, c, model, cat, mdir, agent_res, entry_state, entry_sha):
    """跑通后写复现包：把「怎么跑通的」和「当时的环境」一起记下来。

    只记 loaded=true 不记环境，就是之前那条 known-issue：配方命中 ≠ 现在能跑。
    """
    import base64
    name = _probe_name(mdir)
    fp = env_fingerprint()
    payload = {
        "model": model, "category": cat,
        "fingerprint": fp,
        "entry_state": entry_state, "entry_sha16": entry_sha,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "verified_by_job": job_id,
        # 用 None 而不是 {"used": False}：远端合并脚本对 None 会跳过，
        # 于是「回放这次没调 agent」不会把上一次真实的 agent 记录擦掉
        # （实测第二次回放把 agent 字段清成了 null，审计信息丢了）。
        "agent": ({"used": True, "turns": (agent_res or {}).get("turns"),
                   "root_cause": ((agent_res or {}).get("root_cause") or "")[:300],
                   "fix": ((agent_res or {}).get("fix") or "")[:600],
                   "llm": (agent_res or {}).get("llm")}
                  if agent_res and agent_res.get("ok") else None),
        "last_run": {"job": job_id, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "path": "agent" if (agent_res and agent_res.get("ok")) else "replay",
                     "agent_turns": (agent_res or {}).get("turns") if agent_res else 0},
    }
    # 基线必须是 recipe.json 而不是 probe.json：
    # recipe 是"怎么跑通的"权威记录（含历史 agent 修法、环境指纹），
    # probe 只是最近一次探针的原始输出。以 probe 为基线会把历史信息冲掉
    # （实测第二次回放把 agent 字段清空，审计证据丢失）。
    py = (
        "import base64,json,os,sys\n"
        "d=sys.argv[1]\n"
        "p=json.loads(base64.b64decode(sys.argv[2]).decode())\n"
        "def rd(f):\n"
        "    fp=os.path.join(d,f)\n"
        "    if not os.path.isfile(fp): return {}\n"
        "    try: return json.load(open(fp,encoding='utf-8')) or {}\n"
        "    except Exception: return {}\n"
        "recipe=rd('recipe.json'); probe=rd('probe.json')\n"
        "out=dict(recipe)\n"
        "# 探针事实用最新一次的（这些是会随环境/入口变化的值）\n"
        "FRESH=('loaded','route','verdict','elapsed_s','device','n_params','model',\n"
        "       'source','metrics','caveat','category','entry_state','autodeps',\n"
        "       'authoritative','note')\n"
        "for k in FRESH:\n"
        "    if k in probe and probe[k] is not None: out[k]=probe[k]\n"
        "if 'loaded' not in out: out['loaded']=bool(probe.get('loaded'))\n"
        "for k,v in p.items():\n"
        "    if v is not None: out[k]=v\n"
        "if not out.get('model'): out['model']=p.get('model')\n"
        "json.dump(out, open(os.path.join(d,'recipe.json'),'w',encoding='utf-8'),\n"
        "          ensure_ascii=False, indent=2)\n"
        "print('RECIPE_OK loaded=%s route=%s agent=%s'\n"
        "      % (out.get('loaded'), out.get('route'), (out.get('agent') or {}).get('used')))\n")
    b64py = base64.b64encode(py.encode()).decode()
    b64p = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode()).decode()
    d_remote = "%s/_probe/%s" % (REMOTE_ROOT, name)
    rc, out = npu("echo '%s' | base64 -d > /tmp/_rc.py && python3 /tmp/_rc.py '%s' '%s'"
                  % (b64py, d_remote, b64p), 90)
    ok = "RECIPE_OK" in (out or "")
    ok_sync, files = sync_probe_meta(mdir)
    if ok:
        emit(c, job_id, "deliver", "ok",
             "复现包已归档：环境指纹 %s，入口 %s，结论已回同步本地镜像"
             % (fp.get("token") or "未取到",
                ("entry.py sha %s" % entry_sha) if entry_sha else "通用探针"))
    else:
        emit(c, job_id, "deliver", "warn",
             "复现包写入失败：%s" % (out or "")[-160:].replace("\n", " "))
    if not ok_sync:
        emit(c, job_id, "deliver", "warn",
             "探针结论回同步失败：%s（平台可能仍读旧结论）" % (files[-1] if files else ""))
    return ok


def _append_adaptation(model, agent_res, err):
    """把 agent 这次的「现象→根因→修法」沉淀进适配库，下次同家族直接可参考。"""
    p = os.path.join(ROOT, "_manifest", "adaptations.json")
    try:
        d = {"items": []}
        if os.path.isfile(p):
            d = json.load(open(p, encoding="utf-8")) or {"items": []}
        items = [x for x in (d.get("items") or []) if x.get("model") != model]
        bucket, _ = classify_error((agent_res or {}).get("root_cause") or err or "")
        items.append({
            "model": model, "source": "agent", "n_steps": 1, "n_auto": 1,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "steps": [{"bucket": (bucket or "未分类").split(" ")[0],
                       "symptom": ((agent_res or {}).get("root_cause") or err or "")[:160],
                       "fix": ((agent_res or {}).get("fix") or "")[:220]}],
        })
        d["items"] = items
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return True
    except Exception:  # noqa: BLE001
        return False


def _write_agent_report(mdir, model, pkg, agent_res, output_dir=None):
    """把 Agent 介入过程写进交付包，作为可审计证据（不是"我们修好了"的一句话）。"""
    name = _probe_name(mdir)
    tp = os.path.join(ROOT, "_probe", name, "agent.jsonl")
    rows = []
    if os.path.isfile(tp):
        for line in open(tp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                pass
    L = ["# Agent 介入记录", "",
         "- 模型：`%s`" % model,
         "- 生成时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"),
         "- 轮数：%s" % (agent_res or {}).get("turns"),
         "- 停止原因：%s" % (agent_res or {}).get("stop_reason"),
         "- 结论：%s" % ((agent_res or {}).get("summary") or "")[:400],
         "", "## 根因与修法", "",
         "- 根因：%s" % (((agent_res or {}).get("root_cause") or "未给出")[:400]),
         "- 修法：%s" % (((agent_res or {}).get("fix") or "未给出")[:600]),
         "", "## 逐轮动作", "", "| 轮 | 动作 | 结果 |", "|---|---|---|"]
    for r in rows:
        if r.get("kind") == "action":
            obs = str(r.get("observation") or "").replace("|", "/").replace("\n", " ")[:150]
            L.append("| %s | `%s` | %s |" % (r.get("turn"), r.get("action"), obs))
        elif r.get("kind") == "finish":
            L.append("| %s | `finish` | ok=%s |" % (r.get("turn"), r.get("ok")))
    llm = (agent_res or {}).get("llm") or {}
    L += ["", "## 模型调用用量", "",
          "- 调用次数 %s；prompt %s tokens；completion %s tokens；总耗时 %ss"
          % (llm.get("calls"), llm.get("prompt_tokens"), llm.get("completion_tokens"),
             llm.get("elapsed_s")),
          "", "> 判定口径：本包只有在 `run_probe` 复验出现 `VERDICT=LOAD-OK` 后才会生成；",
          "> agent 自述的成功不作为通过依据。", ""]
    text = "\n".join(L)
    lp = output_dir or os.path.join(ROOT, "_delivery", pkg)
    os.makedirs(lp, exist_ok=True)
    with open(os.path.join(lp, "AGENT_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(text)
    # 后续回放会从远端同步；同生成器共用模型锁，原子保存最新审计，避免旧报告回流。
    remote_pkg = REMOTE_ROOT + "/_delivery/" + pkg
    report_lock = REMOTE_ROOT + "/_delivery/.locks/" + pkg + ".lock"
    report_script = (
        "import os,sys,tempfile\n"
        "directory,text=sys.argv[1:]\n"
        "if not os.path.isdir(directory): raise FileNotFoundError(directory)\n"
        "fd,tmp=tempfile.mkstemp(prefix='.agent-report-',dir=os.path.dirname(directory))\n"
        "try:\n"
        "    with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(text)\n"
        "    os.replace(tmp,os.path.join(directory,'AGENT_REPORT.md'))\n"
        "finally:\n"
        "    if os.path.exists(tmp): os.unlink(tmp)\n"
    )
    rc, out = npu("flock -x %s python3 -c %s %s %s" % (
        shlex.quote(report_lock), shlex.quote(report_script),
        shlex.quote(remote_pkg), shlex.quote(text)), 90)
    if rc:
        raise RuntimeError("Agent 记录远端保存失败：%s" % (out or "")[-120:])
    return text


def run_migration(job_id, model):
    c = db()
    _card = None
    decision = None
    agent_res = None
    entry_state, entry_sha = "", ""
    try:
        c.execute("UPDATE jobs SET status='running', phase='resolve', started_at=? WHERE job_id=?",
                  (time.time(), job_id))
        emit(c, job_id, "resolve", "ok", "解析模型：%s" % model)

        cat, mdir = find_corpus_dir(model)
        if not mdir:
            cat, mdir = download_model(model, job_id, c)
            if not mdir:
                row = c.execute("SELECT status, error FROM jobs WHERE job_id=?",
                                (job_id,)).fetchone()
                if not (row and row["status"] == "failed" and (row["error"] or "").strip()):
                    c.execute("UPDATE jobs SET status='failed', phase='prepare_env', "
                              "finished_at=?, error=? WHERE job_id=?",
                              (time.time(), "模型下载失败或不存在", job_id))
                return

        # ---- ① 复现包落位：交付包里的入口装回语料目录 ----
        # probe.sh 优先用 $MDIR/entry.py。实测 111 个交付包有入口、语料目录只有 6 个，
        # 入口没落位，重跑就只能再走通用探针再失败一次。
        _demoted, _dsha = demote_failed_entry(mdir)
        if _demoted == "DEMOTED":
            emit(c, job_id, "match_recipe", "warn",
                 "上次验证失败的入口 entry.py（sha %s）已旁置，本次不再重放同一脚本" % _dsha)
        entry_state, entry_sha = install_replay_entry(mdir, model)
        if entry_state == "INSTALLED":
            emit(c, job_id, "match_recipe", "ok",
                 "复现包落位：已把交付包里的专用入口 entry.py 装回语料目录（sha %s）"
                 % entry_sha)
        elif entry_state in ("SCAFFOLD", "SCAFFOLD_REMOVED"):
            emit(c, job_id, "match_recipe", "warn",
                 "交付包里的 entry.py 只是通用探针的副本，不是专用入口，已忽略（%s）；"
                 "本次按通用探针/待重写专用入口处理" % entry_state)

        # ---- ② 路线判定 ----
        decision = decide_route(model)
        route = decision["route"]
        c.execute("UPDATE jobs SET route=? WHERE job_id=?", (route, job_id))
        r = decision.get("recipe")
        if route == "replay":
            emit(c, job_id, "match_recipe", "ok", "路线：复现包回放 —— %s" % decision["why"])
            if r:
                emit(c, job_id, "match_recipe", "ok",
                     "配方：加载路线 %s；依赖 %s；历史耗时 %ss"
                     % (r.get("route"), ",".join(r.get("autodeps") or []) or "无",
                        r.get("elapsed_s")))
            ad = load_adaptations().get(model)
            if ad:
                emit(c, job_id, "adapt", "ok",
                     "该配方含 %d 步已沉淀修复（其中 %d 步已自动化），本次直接复用"
                     % (ad.get("n_steps", 0), ad.get("n_auto", 0)))
                for i, st in enumerate(ad.get("steps") or [], 1):
                    emit(c, job_id, "adapt", "ok",
                         "  历史修复 %d/%d [%s桶] %s → %s"
                         % (i, ad.get("n_steps", 0), st.get("bucket", "?"),
                            (st.get("symptom") or "")[:42], (st.get("fix") or "")[:70]))
        else:
            emit(c, job_id, "match_recipe", "warn", "路线：Agent 适配 —— %s" % decision["why"])
            pf = profile_model(mdir)
            emit(c, job_id, "match_recipe", "ok",
                 "画像：%d 个文件 / %s；架构=%s；权重文件 %d 个"
                 % (pf["files"], "/".join(pf.get("configs") or ["无标准配置"]),
                    pf.get("arch") or "未知", pf["weights"]))
            ad = load_adaptations().get(model)
            if ad:
                emit(c, job_id, "adapt", "running",
                     "命中已沉淀的适配方案（%d 步，其中 %d 步已自动化），供 Agent 参考"
                     % (ad.get("n_steps", 0), ad.get("n_auto", 0)))

        _gb = dir_size_gb(mdir) if mdir.startswith(REMOTE_ROOT) else None
        if _gb is not None and _gb > MAX_MODEL_GB:
            emit(c, job_id, "prepare_env", "warn",
                 "该模型目录 %.1f GB，超过 %d 卡合计 %d GB，加载大概率 OOM"
                 % (_gb, MAX_CARDS, MAX_MODEL_GB))
        emit(c, job_id, "prepare_env", "ok",
             "语料目录 %s（%s 类）%s"
             % (mdir, CAT_CN.get(cat, cat),
                ("，%.1f GB" % _gb) if _gb is not None else ""))

        card = _card = wait_for_card(job_id, c, model)
        emit(c, job_id, "prepare_env", "ok", "已分配 NPU 卡 %d（共 8 张，独占使用）" % card)
        emit(c, job_id, "adapt", "running", "在算力服务器上启动 NPU 适配与加载…")

        # ---- ③ 第一次执行：回放（或首次探测） ----
        ok, err, tail = _run_probe(job_id, c, cat, mdir, card)
        if ok:
            emit(c, job_id, "adapt", "ok",
                 "复现包回放成功（全程未调用 Agent）" if route == "replay"
                 else "首次探测直接通过（未需要 Agent 介入）")
        else:
            # ---- ④ 失败 -> Agent 介入 ----
            if route == "replay":
                emit(c, job_id, "adapt", "warn",
                     "复现包回放失败（环境或入口已变化）→ 升级到 Agent 适配")
            else:
                emit(c, job_id, "adapt", "warn",
                     "首次探测未通过 → Agent 接手（%s）" % (err or "见上方日志")[:120])
            if _is_env_error(err):
                emit(c, job_id, "adapt", "warn",
                     "环境缺陷（ENV），不是模型问题：%s —— 跳过 Agent，避免空烧轮次"
                     % (err or "")[:140])
                agent_res = {"ok": False, "skipped": True,
                             "summary": "环境缺陷（ENV）：%s" % (err or "")[:160]}
            else:
                agent_res = run_agent(job_id, c, model, cat, mdir, card, decision, tail, err)
            if agent_res.get("skipped"):
                emit(c, job_id, "adapt", "warn",
                     "Agent 未启用，本条按普通失败处理：%s" % agent_res.get("summary"))
            else:
                # agent 自述的成功不算数：平台自己再跑一遍，只认 VERDICT=LOAD-OK
                emit(c, job_id, "adapt", "running", "Agent 收工，平台复验（只认容器返回的 VERDICT）")
                ok2, err2, tail2 = _run_probe(job_id, c, cat, mdir, card)
                if ok2:
                    emit(c, job_id, "adapt", "ok",
                         "复验通过：Agent 的修改在无干预条件下可复现（第 %s 轮）"
                         % (agent_res.get("turns")))
                    ok, err, tail = True, None, tail2
                    agent_res["ok"] = True
                    agent_res["verified_by_platform"] = True
                    # 平台复验只证明"这一次"跑通；只有专用 entry.py 落到模型目录，
                    # 下次回放才不用再进 Agent。没落地就明确告警，别让下一次又白跑。
                    _persisted = bool(agent_res.get("sandbox", {}).get("wrote_entry"))
                    if _persisted:
                        emit(c, job_id, "adapt", "ok",
                             "Agent 已把专用入口写入模型目录，下次同模型回放不必再进 Agent")
                    else:
                        emit(c, job_id, "adapt", "warn",
                             "Agent 未把入口固化到模型目录（只改在临时脚本里）"
                             "，下次回放仍可能失败，需人工把结论写入 entry.py")
                else:
                    ok, err, tail = False, (err2 or err), tail2
                    if agent_res.get("ok"):
                        emit(c, job_id, "adapt", "warn",
                             "Agent 声称跑通，但平台复验未通过 —— 以复验为准，判为失败")
                    agent_res["ok"] = False
                    agent_res["verified_by_platform"] = False

        # 入口状态可能在 agent 介入后变化（新写了或改写了入口）
        state2, sha2 = install_replay_entry(mdir, model)
        if sha2:
            entry_state, entry_sha = state2, sha2

        if ok:
            emit(c, job_id, "validate_infer", "ok", "端到端加载验证通过")
            # 产物校验不再靠"文件存在"这种间接证据：回同步后读回真实 loaded
            ok_sync, files = sync_probe_meta(mdir)
            loaded = None
            pj = os.path.join(ROOT, "_probe", _probe_name(mdir), "probe.json")
            try:
                if os.path.isfile(pj):
                    loaded = bool(json.load(open(pj, encoding="utf-8")).get("loaded"))
            except Exception:  # noqa: BLE001
                loaded = None
            if loaded is True:
                emit(c, job_id, "quality", "ok",
                     "产物校验：probe.json loaded=true（回同步 %s 个文件）" % len(files or []))
            elif loaded is False:
                emit(c, job_id, "quality", "warn",
                     "产物校验：探针 stdout 通过但 probe.json 记的是 loaded=false，判为不一致")
            else:
                emit(c, job_id, "quality", "warn",
                     "产物校验：读不到 probe.json（%s）" % (files[-1] if files else "未同步"))

            emit(c, job_id, "deliver", "running",
                 "性能测试与调优：测 P50/P95/P99 延迟、吞吐、显存…")
            rc_p, out_p = npu(
                "bash %s/_probe/perf.sh %s %s %d 3 20"
                % (REMOTE_ROOT, cat, _probe_name(mdir), card), 1800)
            _pl = [x for x in (out_p or "").splitlines() if x.startswith("PERF_VERDICT=")]
            if _pl:
                emit(c, job_id, "deliver", "ok", "性能测试完成：%s" % _pl[-1].split("=", 1)[1])
            else:
                emit(c, job_id, "deliver", "warn",
                     "性能测试未产出结果（%s）" % (out_p or "")[-90:].replace("\n", " "))

            emit(c, job_id, "deliver", "running", "构建模型权重镜像并上传 OBS…")
            rc_i, out_i = npu(
                "bash %s/_probe/mk_image.sh %s %s 0"
                % (REMOTE_ROOT, cat, _probe_name(mdir)), 3600)
            _img_line = [x for x in (out_i or "").splitlines()
                         if x.startswith(("OK ", "SKIP_SIZE", "SKIP_DISK", "FAIL"))]
            if _img_line:
                emit(c, job_id, "deliver", "ok", "权重镜像：%s" % _img_line[-1][:110])
            else:
                emit(c, job_id, "deliver", "warn",
                     "权重镜像未完成（%s）" % (out_i or "")[-90:].replace("\n", " "))

            emit(c, job_id, "deliver", "running", "生成交付包（DEPLOY/TEST_REPORT/run.sh…）…")
            pkg = model.replace("/", "-").lower()
            _register_in_corpus(model, cat, pkg, mdir=mdir)
            nfiles, report_error = _generate_and_sync_delivery(
                model, pkg, mdir=mdir, agent_res=agent_res)
            if agent_res and agent_res.get("transcript"):
                if report_error:
                    emit(c, job_id, "deliver", "warn", "Agent 记录写入失败：%s" % report_error)
                else:
                    emit(c, job_id, "deliver", "ok",
                         "Agent 介入记录已写入交付包（AGENT_REPORT.md，可审计）")
            emit(c, job_id, "deliver", "ok",
                 "交付包已生成并完整同步：%s.tar.gz（%d 个文件），可在页面「交付产物」下载"
                 % (pkg, nfiles))

            _persist_recipe(job_id, c, model, cat, mdir, agent_res, entry_state, entry_sha)
            try:
                _ok, _blockers, _facts = _mark_replayable(mdir, model)
                if _ok:
                    emit(c, job_id, "deliver", "ok",
                         "可回放性校验通过：入口/路线 + 镜像 %s + 依赖 + 环境指纹 四件齐备"
                         % (_facts.get("R") or "-")[:18])
                else:
                    emit(c, job_id, "deliver", "warn",
                         "可回放性不足，配方已标记 replayable=false；缺 %s"
                         % ",".join(_blockers))
            except Exception as _e:  # noqa: BLE001
                emit(c, job_id, "deliver", "warn", "可回放性校验异常：%s" % str(_e)[:120])
            if agent_res and agent_res.get("ok"):
                _append_adaptation(model, agent_res, err)
                emit(c, job_id, "deliver", "ok",
                     "Agent 的修法已沉淀进适配库，下次同模型直接走复现包")
            emit(c, job_id, "deliver", "ok", "配方已归档，可用于下次快速迁移")
            c.execute("UPDATE jobs SET status='succeeded', phase='deliver', exit_code=0, "
                      "finished_at=?, result_json=? WHERE job_id=?",
                      (time.time(), json.dumps(
                          {"verdict": "LOAD-OK", "package": pkg,
                           # path 是"实际怎么走通的"（可能是 replay→agent），
                           # route 只是跑之前的判定，别看混
                           "route": route,
                           "path": route + ("→agent" if agent_res and agent_res.get("ok") else ""),
                           "agent_turns": (agent_res or {}).get("turns") if agent_res else 0,
                           "agent_used": bool(agent_res and agent_res.get("ok"))},
                          ensure_ascii=False), job_id))
        else:
            emit(c, job_id, "quality", "failed", err or "加载未通过")
            # 记下失败的入口，下一次回放直接旁置，不重复烧 Agent 预算
            if entry_state in ("HAVE", "INSTALLED") and entry_sha:
                try:
                    mark_entry_failed(mdir, entry_sha)
                except Exception:  # noqa: BLE001
                    pass
            try:
                pj = os.path.join(ROOT, "_probe", _probe_name(mdir), "probe.json")
                if os.path.isfile(pj):
                    _d = (json.load(open(pj, encoding="utf-8")) or {}).get("deep") or {}
                    if _d.get("root_cause"):
                        emit(c, job_id, "quality", "warn",
                             "再挖一层：%s" % str(_d["root_cause"])[:170])
                        if _d.get("missing_package"):
                            emit(c, job_id, "adapt", "warn",
                                 "真实缺包 = %s（笼统报错常掩盖简单原因，勿据此判定不值得救）"
                                 % _d["missing_package"])
                        if not err:
                            err = str(_d["root_cause"])
            except Exception as e:  # noqa: BLE001
                emit(c, job_id, "quality", "warn",
                     "深挖结论读取失败：%s: %s" % (type(e).__name__, str(e)[:90]))

            if err:
                bucket, advice = classify_error(err)
                emit(c, job_id, "quality", "warn",
                     "错误分桶：%s ｜ 证据：%s" % (bucket, err[:120]))
                emit(c, job_id, "adapt", "warn", "建议动作：%s" % (advice or "待人工判读"))
                try:
                    hits = diagnose(err, 2)
                    if hits:
                        for i, h in enumerate(hits, 1):
                            emit(c, job_id, "quality", "warn",
                                 "坑库命中 %d/%d [%s桶 %s·匹配度%s] %s → %s" % (
                                     i, len(hits), h["bucket"], h["bucket_cn"], h["score"],
                                     h["symptom"][:70], (h["direction"] or "")[:110]))
                    else:
                        emit(c, job_id, "adapt", "warn",
                             "坑库未命中 —— 属新坑；修好后请回写坑库（这是经验增长的来源）")
                except Exception as e:  # noqa: BLE001
                    emit(c, job_id, "adapt", "warn", "坑库检索异常：%s" % str(e)[:80])
            if agent_res and not agent_res.get("skipped"):
                emit(c, job_id, "adapt", "warn",
                     "Agent 结论：%s" % ((agent_res.get("summary") or "")[:200]))
            c.execute("UPDATE jobs SET status='failed', phase='quality', exit_code=1, "
                      "finished_at=?, error=? WHERE job_id=?",
                      (time.time(), err, job_id))
    except DeliveryError as e:
        emit(c, job_id, "deliver", "failed", str(e))
        c.execute("UPDATE jobs SET status='failed', phase='deliver', exit_code=?, "
                  "error=?, finished_at=? WHERE job_id=?",
                  (e.exit_code, str(e)[:500], time.time(), job_id))
    except Exception as e:  # noqa: BLE001
        try:
            emit(c, job_id, "adapt", "failed", "执行异常：%s" % e)
            c.execute("UPDATE jobs SET status='failed', phase='adapt', error=?, finished_at=? WHERE job_id=?",
                      (str(e)[:300], time.time(), job_id))
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            release_card(_card)
        except Exception:  # noqa: BLE001
            pass
        c.close()


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _text(self, body, ctype="text/plain; charset=utf-8", code=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _file(self, path, ctype):
        try:
            b = open(path, "rb").read()
        except OSError:
            return self._json({"error": "not found"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self._file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
        # ---- 静态资源 ----
        # index.html 里外链了 /static/preview.css，但此前没有这个路由，
        # 导致 CSS 404 -> 整页无样式、viewBox 的 SVG 撑满屏幕。
        if u.path.startswith("/static/"):
            rel = u.path[len("/static/"):]
            # 防目录穿越：解析后必须仍在 STATIC 之内
            base = os.path.realpath(STATIC)
            fp = os.path.realpath(os.path.join(base, rel))
            if not (fp == base or fp.startswith(base + os.sep)) or not os.path.isfile(fp):
                return self._json({"error": "not found"}, 404)
            ctype = MIME.get(os.path.splitext(fp)[1].lower(),
                             "application/octet-stream")
            return self._file(fp, ctype)
        if u.path == "/api/phases":
            return self._json({"phases": [{"key": p, "cn": PHASE_CN[p]} for p in PHASES]})
        if u.path == "/api/deliveries":
            return self._json(load_deliveries())
        # ---- 交付包内单文件下载（性能报告、镜像清单等）----
        if u.path == "/api/artifact":
            pkg = (q.get("package") or [""])[0].strip()
            name = (q.get("name") or [""])[0].strip()
            if not pkg or "/" in pkg or ".." in pkg or not name or "/" in name or ".." in name:
                return self._json({"error": "参数非法"}, 400)
            fp = os.path.join(ROOT, "_delivery", pkg, name)
            if not os.path.isfile(fp):
                return self._json({"error": "文件不存在：%s" % name}, 404)
            ct = MIME.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
            if name.endswith(".md"):
                ct = "text/markdown; charset=utf-8"
            return self._file(fp, ct)
        # ---- 交付包下载：按需打成 tar.gz，不落盘（每个包只有几十 KB） ----
        if u.path == "/api/download":
            pkg = (q.get("package") or [""])[0].strip()
            if not pkg or "/" in pkg or ".." in pkg:
                return self._json({"error": "缺少或非法的 package 参数"}, 400)
            src = os.path.join(ROOT, "_delivery", pkg)
            import io
            import tarfile
            # 归档读取期间禁止切换同模型目录，避免文件来自两个不同版本。
            with _delivery_lock(pkg):
                if not os.path.isdir(src):
                    return self._json({"error": "交付包不存在：%s" % pkg}, 404)
                buf = io.BytesIO()
                # 解压后得到 <pkg>/ 目录，与 zip 版结构一致
                with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                    tf.add(src, arcname=pkg)
                data = buf.getvalue()
            fn = "%s.tar.gz" % pkg
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Disposition",
                             'attachment; filename="%s"' % fn)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Delivery-Package", pkg)
            self.end_headers()
            self.wfile.write(data)
            return
        # 交付包清单文件（供前端展示包内构成）
        if u.path == "/api/delivery-files":
            pkg = (q.get("package") or [""])[0].strip()
            if not pkg or "/" in pkg or ".." in pkg:
                return self._json({"error": "缺少或非法的 package 参数"}, 400)
            src = os.path.join(ROOT, "_delivery", pkg)
            if not os.path.isdir(src):
                return self._json({"error": "交付包不存在：%s" % pkg}, 404)
            files = []
            for rt, _dirs, fns in os.walk(src):
                for fn in sorted(fns):
                    fp = os.path.join(rt, fn)
                    files.append({
                        "name": os.path.relpath(fp, src),
                        "size": os.path.getsize(fp),
                    })
            return self._json({"package": pkg, "count": len(files),
                               "files": files,
                               "tar": "%s.tar.gz" % pkg})
        if u.path == "/api/report":
            fp = os.path.join(ROOT, "FINAL-REPORT.md")
            if not os.path.isfile(fp):
                return self._json({"error": "尚未生成总报告"}, 404)
            with open(fp, encoding="utf-8") as f:
                return self._text(f.read(), "text/markdown; charset=utf-8")
        if u.path == "/api/pitfalls":
            d = load_pitfalls()
            return self._json({"count": d.get("loaded", 0),
                               "entries": d.get("entries", [])})
        if u.path == "/api/validation":
            fp = os.path.join(ROOT, "_manifest", "testset_validation.json")
            if not os.path.isfile(fp):
                return self._json({"error": "尚未跑过验收"}, 404)
            return self._json(json.load(open(fp, encoding="utf-8")))
        if u.path == "/api/corpus":
            try:
                with open(os.path.join(ROOT, "_manifest", "corpus_status.json"), encoding="utf-8") as manifest:
                    cs = json.load(manifest)
                if not isinstance(cs, dict) or not isinstance(cs.get("items"), list):
                    return self._json({"error": "语料清单格式有误"}, 503)
            except FileNotFoundError:
                cs = {"total": 0, "items": []}
            except (OSError, ValueError):
                return self._json({"error": "语料清单无法读取"}, 503)
            only = (q.get("status") or [""])[0]
            cat = (q.get("category") or [""])[0]
            items = cs.get("items", [])
            if only:
                items = [x for x in items if x["status"] == only]
            if cat:
                items = [x for x in items if x["category"] == cat]
            head = {k: v for k, v in cs.items() if k != "items"}
            return self._json(dict(head, filtered=len(items), items=items))
        if u.path == "/api/experience":
            # 各分类的迁移经验：成功率 + 成功用到的加载路线分布。
            # 前端 loadExperience() 用它渲染顶部那排分类徽章。
            cs = load_corpus_status()
            rec = load_recipes()
            agg = {}
            for x in cs.get("items", []):
                c = x.get("category") or ""
                a = agg.setdefault(c, {"n_ok": 0, "n_total": 0, "routes": {}})
                a["n_total"] += 1
                if x.get("status") != "migrated":
                    continue
                a["n_ok"] += 1
                r = str((rec.get(x.get("model")) or {}).get("route") or "")
                r = r.split(":")[0].strip()
                if r:
                    a["routes"][r] = a["routes"].get(r, 0) + 1
            cats = []
            for c, a in agg.items():
                n = a["n_total"]
                cats.append({
                    "category": c,
                    "name": CAT_CN.get(c, c),
                    "n_ok": a["n_ok"],
                    "n_total": n,
                    "rate": int(round(a["n_ok"] * 100.0 / n)) if n else 0,
                    "routes": sorted(a["routes"].items(), key=lambda kv: -kv[1]),
                })
            cats.sort(key=lambda z: (-z["rate"], z["name"]))
            return self._json({"categories": cats, "total": len(cats)})
        if u.path == "/api/rescues":
            ad = load_adaptations()
            return self._json({"count": len(ad), "items": list(ad.values())})
        if u.path == "/api/recipes":
            r = load_recipes()
            return self._json({"count": len(r), "recipes": list(r.values())})
        if u.path == "/api/capacity":
            # 算力容量 + 排队情况，前端据此显示"N/6 卡在用 · M 个排队"
            cap = capacity()
            c = db()
            try:
                q = c.execute("SELECT COUNT(*) n FROM jobs WHERE status='queued'").fetchone()["n"]
                r = c.execute("SELECT COUNT(*) n FROM jobs WHERE status='running'").fetchone()["n"]
            finally:
                c.close()
            cap["queued"] = q
            cap["running"] = r
            return self._json(cap)
        if u.path == "/api/jobs":
            try:
                limit = int((q.get("limit") or ["50"])[0])
                offset = int((q.get("offset") or ["0"])[0])
                if not 1 <= limit <= 500 or not 0 <= offset <= 1_000_000:
                    raise ValueError
            except ValueError:
                return self._json({"error": "任务分页参数无效"}, 400)
            c = db()
            try:
                rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC, job_id DESC LIMIT ? OFFSET ?",
                                 (limit, offset)).fetchall()
            finally:
                c.close()
            return self._json([dict(x) for x in rows])
        if u.path == "/api/agent":
            cfg = agent_config()
            return self._json({
                "enabled": cfg["enabled"],
                "model": cfg["model"],
                "base_url": cfg["base_url"],
                "key_present": bool(cfg["key"]),
                "max_turns": cfg["max_turns"],
                "max_wall_s": cfg["max_wall"],
                "note": "只在「无复现包 / 指纹漂移 / 回放失败」时介入；已跑通且环境未变的任务不调用",
            })
        m = re.match(r"^/api/jobs/([\w-]+)/agent$", u.path)
        if m:
            jid = m.group(1)
            c = db()
            j = c.execute("SELECT job_id,model,route,status FROM jobs WHERE job_id=?",
                          (jid,)).fetchone()
            c.close()
            if not j:
                return self._json({"error": "no such job"}, 404)
            rows = []
            fp = os.path.join(ROOT, "_probe")
            name = None
            for d in os.listdir(fp) if os.path.isdir(fp) else []:
                if d.replace("__", "/") == j["model"]:
                    name = d
                    break
            tp = os.path.join(fp, name, "agent.jsonl") if name else None
            if tp and os.path.isfile(tp):
                for line in open(tp, encoding="utf-8"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except Exception:  # noqa: BLE001
                        pass
            return self._json({"job_id": jid, "model": j["model"],
                               "route": j["route"], "status": j["status"],
                               "turns": len([x for x in rows if x.get("kind") == "action"]),
                               "transcript": rows})
        m = re.match(r"^/api/jobs/([\w-]+)$", u.path)
        if m:
            c = db()
            j = c.execute("SELECT * FROM jobs WHERE job_id=?", (m.group(1),)).fetchone()
            ev = c.execute("SELECT * FROM events WHERE job_id=? ORDER BY seq", (m.group(1),)).fetchall()
            c.close()
            if not j:
                return self._json({"error": "no such job"}, 404)
            return self._json({"job": dict(j), "events": [dict(e) for e in ev]})
        m = re.match(r"^/api/jobs/([\w-]+)/stream$", u.path)
        if m:
            return self._stream(m.group(1), int((q.get("after") or ["0"])[0]))
        return self._json({"error": "not found"}, 404)

    def _stream(self, job_id, after):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        c = db()
        last = after
        t0 = time.time()
        try:
            while time.time() - t0 < 1800:
                rows = c.execute("SELECT * FROM events WHERE job_id=? AND seq>? ORDER BY seq",
                                 (job_id, last)).fetchall()
                for r in rows:
                    last = r["seq"]
                    self.wfile.write(("data: %s\n\n" % json.dumps(
                        {"seq": r["seq"], "phase": r["phase"], "status": r["status"],
                         "message": r["message"], "ts": r["ts"],
                         "phase_cn": PHASE_CN.get(r["phase"], r["phase"])},
                        ensure_ascii=False)).encode())
                j = c.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
                if j and j["status"] in ("succeeded", "failed", "cancelled"):
                    self.wfile.write(("data: %s\n\n" % json.dumps(
                        {"done": True, "status": j["status"]})).encode())
                    self.wfile.flush()
                    break
                self.wfile.write(b": ping\n\n")
                self.wfile.flush()
                time.sleep(1)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            c.close()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/diagnose":
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:  # noqa: BLE001
                return self._json({"error": "bad json"}, 400)
            err = body.get("error") or ""
            if not err.strip():
                return self._json({"error": "缺少 error 字段"}, 400)
            hits = diagnose(err, int(body.get("topn") or 3))
            return self._json({"error_excerpt": err[:400],
                               "matched": len(hits), "results": hits})
        if u.path != "/api/jobs":
            return self._json({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:  # noqa: BLE001
            return self._json({"error": "bad json"}, 400)
        # 支持两种入参：
        #   {"model": "org/name"}           单模型
        #   {"models": ["a/b", "c/d", ...]} 批量（前端多行输入走这个）
        raw = body.get("models")
        if raw is None:
            raw = [body.get("model") or ""]
        if not isinstance(raw, list):
            return self._json({"error": "models 必须是数组"}, 400)

        models, seen = [], set()
        for x in raw:
            m = str(x or "").strip()
            if not m:
                continue
            # 允许直接贴魔搭链接
            mm = re.search(r"modelscope\.cn/models/([^/?#]+/[^/?#]+)", m)
            if mm:
                m = mm.group(1)
            if m in seen:
                continue
            seen.add(m)
            models.append(m)
        if not models:
            return self._json({"error": "缺少 model 或 models 字段"}, 400)
        if len(models) > 50:
            return self._json({"error": "一次最多提交 50 个模型"}, 400)

        c = db()
        created = []
        for i, model in enumerate(models):
            job_id = "job-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            with _lock:
                c.execute("INSERT INTO jobs (job_id,model,status,created_at) VALUES (?,?,?,?)",
                          (job_id, model, "queued", time.time() + i * 1e-6))
            emit(c, job_id, "resolve", "running", "任务已创建，模型 %s" % model)
            created.append({"job_id": job_id, "model": model})
        c.close()
        for it in created:
            threading.Thread(target=run_migration,
                             args=(it["job_id"], it["model"]), daemon=True).start()
        first = created[0]
        return self._json({"job_id": first["job_id"], "model": first["model"],
                           "count": len(created), "jobs": created})


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()

    # 启动清理：把上次进程遗留的 running/pending 标为中断
    try:
        _c0 = db()
        _k = kill_orphan_downloads()
        if _k not in ("0", "?", ""):
            print("[startup] 清理了遗留下载进程，剩余:", _k)
        _n = reap_orphans(_c0)
        _c0.close()
        if _n:
            print("[startup] 已清理 %d 个中断任务" % _n)
    except Exception as _e:  # noqa: BLE001
        print("[startup] 清理中断任务失败:", _e)
    ROOT = a.root
    db().close()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print("迁移平台后端已启动: http://%s:%d  语料根目录=%s" % (a.host, a.port, ROOT), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

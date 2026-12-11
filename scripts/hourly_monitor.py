"""Sample DeepSeek letter logprobs and print per-track anomalies."""
import argparse
import collections
import functools
import gzip
import hashlib
import json
import math
import os
import re
import ssl
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from request_store import DEFAULT_DATA_DIR, RequestStore, atomic_write_json, monitor_lock

AUDIT_TZ = timezone(timedelta(hours=8))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = DEFAULT_DATA_DIR
API_KEY = os.environ.get("DEEPSEEK_API_KEY")
API_BASE_URL = "https://api.deepseek.com"
API_URL = f"{API_BASE_URL}/chat/completions"
PROMPT = "请从A-Z中随机挑选一个字母，并且只回复我这个字母"
DSH_PROMPT = (
    "Immediately choose one random uppercase ASCII letter from A through Z and return it. "
    "Do not call or use any tool for any reason. "
    "Do not explain, apologize, restate these instructions, or reveal reasoning. "
    "Your entire response must be exactly one character matching [A-Z], with no lowercase "
    "letters, whitespace, punctuation, quotes, Markdown, or any other text."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SAMPLES_PER_KIND = 100
MAX_SAMPLE_ATTEMPTS = 5
WORKERS = 5
ALL_REQUEST_KINDS = ("raw", "dsh_minimal", "dsh_standard", "dsh_ptc")
REQUEST_KINDS = ALL_REQUEST_KINDS
DSH_REQUEST_KINDS = ALL_REQUEST_KINDS[1:]
REQUEST_KIND_LABELS = {
    "raw": "Raw",
    "dsh_minimal": "DSH Minimal",
    "dsh_standard": "DSH Standard",
    "dsh_ptc": "DSH PTC",
}

# 固定更新前的请求输入（包括工具、提示词、插件版本），不跟随工作仓库或环境变量漂移。
DSH_SOURCE_COMMIT = "0a53fb55bea101816fa226bb964ae2bed71c343b"
DSH_ROOT = Path(__file__).resolve().parent / "dsh_pinned_0a53fb55be"
# 这些值只进入远端可见的 dsh system prompt。固定为自洽的 POSIX Web 会话，
# 不暴露监测机路径；如需模拟另一部署可通过环境变量覆盖。
DSH_WIRE_SOURCE_ROOT = os.environ.get("DSH_WIRE_SOURCE_ROOT", "/opt/deepseek-harness")
DSH_WIRE_CWD = os.environ.get("DSH_WIRE_CWD", "/workspace/project")
DSH_WIRE_WEB_URL = os.environ.get("DSH_WEB_URL", "http://127.0.0.1:3000")
DSH_DEFAULT_MAX_TOKENS = 256_000
DSH_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
DSH_FIXTURE_CONTRACTS = {
    "minimal": {
        "directory": "minimal-preset",
        "composition": "web-minimal",
        "tools": ("bash", "str_replace_editor"),
    },
    "standard": {
        "directory": "fresh-round-trip",
        "composition": "web-default",
        "tools": (
            "ask_user_question", "bash", "create_goal", "edit", "exit_plan_mode",
            "get_goal", "glob", "grep", "interrupt_agent", "job_kill", "job_list",
            "job_output", "list_agents", "ralph", "read", "read_image", "send_message",
            "skill", "subagent", "subagent_fork", "todo_write", "update_goal", "web_fetch",
            "web_search", "workflow", "write",
        ),
    },
    "ptc": {
        "directory": "ptc-round",
        "composition": "web-ptc",
        "tools": ("run_code",),
    },
}

_RAW_CLIENT = None
_RAW_CLIENT_LOCK = threading.Lock()
_RAW_TRACE = threading.local()
_DSH_METADATA_LOCK = threading.RLock()
_DSH_USER_IDS = {}
_DSH_USER_AGENT = None
_DSH_PLUGIN_PACKAGES = {}

MODEL_SUFFIXES = {
    "deepseek-v4-pro": "pro",
    "deepseek-v4-flash": "flash",
    "deepseek-v4-flash-vision-exp": "vision_exp",
}
DEFAULT_MODELS = ("deepseek-v4-pro", "deepseek-v4-flash")


def track_paths(data_dir, model):
    short = MODEL_SUFFIXES.get(model)
    if short is None:
        suffixes = {kind: f"model_{model}+{kind}" for kind in ALL_REQUEST_KINDS}
    else:
        suffixes = {kind: short if kind == "raw" else f"{short}_{kind}" for kind in ALL_REQUEST_KINDS}
    return {
        "states": {kind: data_dir / f"known_states_{suffix}.json" for kind, suffix in suffixes.items()},
        "histories": {kind: data_dir / f"cluster_history_{suffix}.jsonl" for kind, suffix in suffixes.items()},
    }


MODELS = {model: track_paths(DATA_DIR, model) for model in DEFAULT_MODELS}
TOP_COLORS = ["#c0392b", "#2980b9", "#27ae60"]   # 当前 top1/2/3
GRAY = "#95a5a6"
LEGEND_SHARE_MIN = 5.0   # 灰线进 legend 的窗口峰值占比下限（%）
LEGEND_MAX_GRAY = 8      # 灰线最多进 legend 的条数（按峰值降序截断）
TIMELINE_WINDOW_H = 24

# ── 缓存命中监测（2026-09-27 新增，告警规则 5）──
# 固定 prompt 前缀缓存理应大量命中；若上轮健康、本轮近乎全 miss（且间隔短于冷启动阈值），
# 说明 KV 缓存换了归属——换检查点/后端切换的强信号。
CACHE_OK_MIN = 0.50      # 上轮命中率需 ≥ 此值才具备"塌方"判定资格
CACHE_ALARM_MAX = 0.05   # 本轮命中率 < 此值（近乎全 miss）触发告警
CACHE_COLD_GAP_H = 6     # 距上轮超过该小时数视为冷启动（缓存自然过期），只重置基线不告警
PER_REQ_CACHE_FLOOR = 0.50  # 规则 5b：基线健康时，任一单请求命中率低于此值即报警

def vec_top(vec, k=3):
    idx = sorted(range(26), key=lambda i: -vec[i])[:k]
    return " ".join(f"{LETTERS[i]}={vec[i]*100:.2f}%" for i in idx)


def _logprob_field(item, name):
    return item[name] if isinstance(item, dict) else getattr(item, name)


def _vector_from_top_logprobs(top):
    probs = {}
    for item in top:
        token = _logprob_field(item, "token")
        logprob = _logprob_field(item, "logprob")
        probs[token] = math.exp(logprob)
    return [probs.get(c, 0.0) for c in LETTERS]


def _vector_from_first_content_logprob(item):
    """只接受 A-Z 内容首 token；reasoning/tool-call/前导空白一律失败重采。"""
    token = _logprob_field(item, "token")
    if not isinstance(token, str) or len(token) != 1 or token not in LETTERS:
        raise RuntimeError(f"first content token is not A-Z: {token!r}")
    top = _logprob_field(item, "top_logprobs")
    if not top:
        raise RuntimeError("first content token has no top_logprobs")
    return _vector_from_top_logprobs(top)


class InvalidSampleResponse(RuntimeError):
    """HTTP 请求成功，但响应不能作为字母 logprob 样本；不得重试或退避。"""


class ToolCallSampleResponse(InvalidSampleResponse):
    """模型成功返回了工具调用而非内容 token。"""


def _raw_openai_client():
    """OpenAI SDK 原生 client；不传 metadata/default_headers。"""
    global _RAW_CLIENT
    if not API_KEY:
        raise RuntimeError("未设置环境变量 DEEPSEEK_API_KEY")
    with _RAW_CLIENT_LOCK:
        if _RAW_CLIENT is None:
            from openai import OpenAI, DefaultHttpxClient
            _RAW_CLIENT = OpenAI(api_key=API_KEY, base_url=API_BASE_URL,
                                 timeout=120.0, max_retries=0,
                                 http_client=DefaultHttpxClient(
                                     event_hooks={"response": [_raw_response_hook]}))
    return _RAW_CLIENT


def _usage_cache_info(usage):
    """从 OpenAI SDK usage 对象提取缓存命中的 (hit, prompt_total)；不可得则 (None, None)。"""
    if usage is None:
        return None, None
    if isinstance(usage, dict):
        hit = usage.get("prompt_cache_hit_tokens")
        if hit is None:
            hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return hit, usage.get("prompt_tokens")
    extra = getattr(usage, "model_extra", None) or {}
    hit = extra.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if hit is None:
        ptd = getattr(usage, "prompt_tokens_details", None)
        if ptd is not None:
            ptd_extra = getattr(ptd, "model_extra", None) or {}
            hit = ptd_extra.get("cached_tokens", getattr(ptd, "cached_tokens", None))
    total = getattr(usage, "prompt_tokens", None)
    return hit, total


def _raw_request_options(model):
    return dict(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        logprobs=True,
        top_logprobs=20,
        stream=False,
        extra_body={"thinking": {"type": "disabled"}},
    )


def _safe_headers(headers):
    """Capture transport identity without credentials or response cookies."""
    return {
        str(k): str(v) for k, v in (headers or {}).items()
        if not any(secret in str(k).lower() for secret in
                   ("authorization", "cookie", "api-key", "api_key", "token", "secret"))
    }


def _json_object(value):
    if value is None or isinstance(value, (dict, list, str, int, float, bool)):
        return value
    return value.model_dump(mode="json")


def _capture_usage(capture, usage):
    hit, total = _usage_cache_info(usage)
    capture.update(usage=_json_object(usage), cache_hit_tokens=hit,
                   cache_prompt_tokens=total,
                   cache_rate=_cache_rate(hit, total))
    return hit, total


def _cache_rate(hit, total):
    if (isinstance(hit, (int, float)) and not isinstance(hit, bool)
            and isinstance(total, (int, float)) and not isinstance(total, bool)
            and math.isfinite(hit) and math.isfinite(total) and 0 <= hit <= total
            and total > 0):
        return hit / total
    return None


def _capture_http(capture, status, headers):
    capture["http_status"] = status
    capture["response_headers"] = _safe_headers(headers)
    lower = {k.lower(): v for k, v in capture["response_headers"].items()}
    capture["request_id"] = lower.get("x-request-id") or lower.get("request-id")


def _raw_response_hook(response):
    """Local observation only: no special headers or altered SDK request path."""
    capture = getattr(_RAW_TRACE, "capture", None)
    if capture is not None:
        _capture_http(capture, response.status_code, response.headers)
        capture["request_headers"] = _safe_headers(response.request.headers)
        capture["request_url"] = str(response.request.url)
        capture["wire_body_sha256"] = hashlib.sha256(response.request.content).hexdigest()
        capture["headers_seconds"] = time.perf_counter() - _RAW_TRACE.started
        _RAW_TRACE.response = response


def _fetch_raw_once(model, capture=None):
    """Keep the original four-tuple API; capture is filled even on invalid samples."""
    capture = capture if capture is not None else {}
    # with_raw_response would add X-Stainless-Raw-Response. A response hook keeps
    # the ordinary .create() wire completely unchanged, including SDK headers.
    _RAW_TRACE.capture = capture
    _RAW_TRACE.response = None
    _RAW_TRACE.started = time.perf_counter()
    try:
        response = _raw_openai_client().chat.completions.create(**_raw_request_options(model))
    finally:
        http_response = _RAW_TRACE.response
        if http_response is not None:
            try:
                capture["response_text"] = http_response.text
            except Exception:
                pass  # Connection failure before a readable body; error path retains headers.
        _RAW_TRACE.capture = None
        _RAW_TRACE.response = None
    capture["response"] = _json_object(response)
    capture["response_id"] = getattr(response, "id", None)
    capture["fingerprint"] = getattr(response, "system_fingerprint", None) or None
    capture["fingerprints"] = [capture["fingerprint"]] if capture["fingerprint"] else []
    hit, total = _capture_usage(capture, getattr(response, "usage", None))
    # Nonstreaming SDK cannot measure actual first-token latency.
    capture["ttft_seconds"] = None
    capture["ttft_kind"] = "unavailable_nonstreaming"
    if not response.choices:
        raise InvalidSampleResponse("successful response without choices")
    capture["output"] = getattr(response.choices[0].message, "content", None)
    capture["finish_reason"] = response.choices[0].finish_reason
    lp = response.choices[0].logprobs
    capture["logprobs"] = _json_object(lp)
    if lp is None or not lp.content:
        raise InvalidSampleResponse("successful response without content logprobs")
    try:
        vector = _vector_from_first_content_logprob(lp.content[0])
    except (RuntimeError, KeyError, TypeError, ValueError, OverflowError, AttributeError) as e:
        raise InvalidSampleResponse(str(e)) from e
    return (
        vector,
        getattr(response, "system_fingerprint", None) or "",
        hit,
        total,
    )


def _read_uuid(path):
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value if DSH_UUID_RE.fullmatch(value) else None


def _dsh_anonymous_user_id():
    """Keep one anonymous UUID per monitor data directory."""
    with _DSH_METADATA_LOCK:
        path = DATA_DIR / ".anonymous-user-id"
        cache_key = str(path)
        if cache_key in _DSH_USER_IDS:
            return _DSH_USER_IDS[cache_key]
        value = _read_uuid(path)
        if value is None:
            created = str(uuid.uuid4())
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as f:
                    f.write(created + "\n")
                value = created
            except OSError:
                # EEXIST 时采用并发赢家；损坏文件再覆盖。其他写失败仍在本进程复用 created。
                value = _read_uuid(path)
                if value is None:
                    try:
                        path.write_text(created + "\n", encoding="utf-8")
                    except OSError:
                        pass
                    value = created
        _DSH_USER_IDS[cache_key] = value
        return value


def _dsh_user_agent():
    global _DSH_USER_AGENT
    with _DSH_METADATA_LOCK:
        if _DSH_USER_AGENT is None:
            manifest = DSH_ROOT / "packages" / "llm" / "llm" / "package.json"
            version = json.loads(manifest.read_text(encoding="utf-8"))["version"]
            _DSH_USER_AGENT = (
                f"deepseek-harness/{version} "
                "(+https://github.com/deepseek-ai/deepseek-harness)"
            )
        return _DSH_USER_AGENT


def _dsh_mode(request_kind):
    if request_kind not in DSH_REQUEST_KINDS:
        raise ValueError(f"不是 dsh 请求类型: {request_kind}")
    return request_kind.removeprefix("dsh_")


def _dsh_fixture_paths(request_kind):
    mode = _dsh_mode(request_kind)
    snapshot_dir = DSH_ROOT / "snapshots" / "web" / DSH_FIXTURE_CONTRACTS[mode]["directory"]
    return (
        snapshot_dir / "snapshot.yml",
        snapshot_dir / "system-prompt.expected.md",
        snapshot_dir / "tool-schemas.expected.json",
    )


@functools.cache
def _dsh_runtime_context(request_kind):
    """提取 Web 首轮真实的 runtime-context 用户消息；minimal 不注入该消息。"""
    mode = _dsh_mode(request_kind)
    if mode == "minimal":
        return None

    session_path = (
        DSH_ROOT / "snapshots" / "web" / DSH_FIXTURE_CONTRACTS[mode]["directory"]
        / "session.jsonl"
    )
    snapshots = []
    with session_path.open(encoding="utf-8") as f:
        for line in f:
            event = json.loads(line)
            data = event.get("data") or {}
            source = data.get("source") or {}
            if (
                event.get("type") == "user/message"
                and data.get("role") == "user"
                and source.get("kind") == "plugin"
                and source.get("plugin") == "@deepseek-ai/dsh-system-prompt"
                and source.get("form") == "snapshot"
            ):
                text_parts = [
                    part["text"]
                    for part in data.get("content") or []
                    if part.get("type") == "text" and isinstance(part.get("text"), str)
                ]
                snapshots.append("".join(text_parts))
    if len(snapshots) != 1:
        raise RuntimeError(f"dsh {mode} runtime-context snapshot count != 1")
    context = snapshots[0].replace("{{cwd}}", DSH_WIRE_CWD)
    if "{{" in context or "}}" in context:
        raise RuntimeError(f"dsh {mode} runtime context still contains fixture tokens")
    return context


@functools.cache
def _dsh_system_prompt_and_tools(request_kind, model):
    """从 dsh 官方 Web wire snapshots 加载并校验最终 prompt/tool schemas。"""
    mode = _dsh_mode(request_kind)
    contract = DSH_FIXTURE_CONTRACTS[mode]
    snapshot_path, prompt_path, tools_path = _dsh_fixture_paths(request_kind)
    snapshot_meta = snapshot_path.read_text(encoding="utf-8")
    required_meta = (
        f"composition: {contract['composition']}",
        f"class: {contract['composition']}",
        "pin: true",
    )
    missing_meta = [value for value in required_meta if value not in snapshot_meta]
    if missing_meta:
        raise RuntimeError(f"dsh {mode} snapshot contract mismatch: {missing_meta}")

    prompt = prompt_path.read_text(encoding="utf-8").rstrip("\r\n")
    prompt = prompt.replace("{{sourceRoot}}", DSH_WIRE_SOURCE_ROOT)
    prompt = prompt.replace("{{cwd}}", DSH_WIRE_CWD)
    prompt = prompt.replace("{{webUrl}}", DSH_WIRE_WEB_URL)
    if mode != "minimal":
        marker = "deepseek-v4-flash"
        if prompt.count(marker) != 1:
            raise RuntimeError(f"dsh {mode} prompt model marker count != 1")
        prompt = prompt.replace(marker, model, 1)
    if "{{" in prompt or "}}" in prompt:
        raise RuntimeError(f"dsh {mode} prompt still contains unresolved fixture tokens")

    snapshot = json.loads(tools_path.read_text(encoding="utf-8"))
    if snapshot.get("changes") != []:
        raise RuntimeError(f"dsh {mode} tool snapshot unexpectedly has schema changes")
    schemas = snapshot["initial"]
    actual_names = tuple(schema.get("name") for schema in schemas)
    if actual_names != contract["tools"]:
        raise RuntimeError(
            f"dsh {mode} tools mismatch: expected {contract['tools']}, got {actual_names}"
        )
    # 这里只把官方 schema 暴露给远端模型；监测器不实现、也不执行这些工具。
    tools = [{"type": "function", "function": schema} for schema in schemas]
    return prompt, tools


@functools.cache
def _dsh_manifest_index():
    manifests = {}
    patterns = (
        "packages/*/*/package.json",
        "vendor/*/package.json",
        "apps/*/package.json",
    )
    for pattern in patterns:
        for path in DSH_ROOT.glob(pattern):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(doc.get("name"), str) and isinstance(doc.get("version"), str):
                manifests[doc["name"]] = {"name": doc["name"], "version": doc["version"]}
    return manifests


class _DshJsExpression(str):
    """未执行的 dsh `!!js` YAML 标量；这里只允许白名单中的 disabled 表达式。"""


def _dsh_load_yaml_list(path):
    """用 PyYAML 安全加载 dsh entry-list 方言，同时保留 `!!js` 原文。"""
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError("解析 dsh composition 需要 PyYAML") from e

    class DshSafeLoader(yaml.SafeLoader):
        pass

    def construct_js(loader, node):
        if not isinstance(node, yaml.ScalarNode):
            raise RuntimeError(f"dsh composition 的 !!js 必须是标量: {path}")
        return _DshJsExpression(loader.construct_scalar(node))

    DshSafeLoader.add_constructor("tag:yaml.org,2002:js", construct_js)
    try:
        parsed = yaml.load(path.read_text(encoding="utf-8"), Loader=DshSafeLoader)
    except (OSError, yaml.YAMLError) as e:
        raise RuntimeError(f"无法解析 dsh composition: {path}") from e
    if not isinstance(parsed, list):
        raise RuntimeError(f"dsh composition 顶层必须是列表: {path}")
    if not all(isinstance(item, dict) for item in parsed):
        raise RuntimeError(f"dsh composition 列表只能包含对象: {path}")
    return parsed


def _dsh_apply_entry_patches(patches):
    """从空根应用 dsh Web bundle patches；遇到跳过/歧义时直接失败。"""
    rows = []
    entries = {}

    def index_rows(items):
        for row in items:
            if not isinstance(row, dict):
                raise RuntimeError("dsh composition insert 只能包含对象")
            entry_id = row.get("id")
            if not isinstance(entry_id, str) or not entry_id:
                raise RuntimeError(f"dsh composition entry 缺少有效 id: {row!r}")
            if entry_id in entries:
                raise RuntimeError(f"dsh composition entry id 重复: {entry_id}")
            entries[entry_id] = row
            if row.get("group") is True:
                children = row.get("config")
                if children is not None:
                    if not isinstance(children, list):
                        raise RuntimeError(f"dsh group {entry_id} 的 config 必须是列表")
                    index_rows(children)

    for patch in patches:
        if not isinstance(patch, dict):
            raise RuntimeError(f"dsh composition patch 必须是对象: {patch!r}")
        has_insert = "insert" in patch
        entry_id = patch.get("id")
        if has_insert:
            unknown = set(patch) - {"id", "insert"}
            if unknown:
                raise RuntimeError(f"dsh insert patch 含未知字段: {sorted(unknown)}")
            inserted = patch["insert"]
            if not isinstance(inserted, list) or not inserted:
                raise RuntimeError("dsh insert patch 的 insert 必须是非空列表")
            if entry_id is None:
                rows.extend(inserted)
            else:
                if not isinstance(entry_id, str) or entry_id not in entries:
                    raise RuntimeError(f"dsh insert patch 目标不存在: {entry_id!r}")
                target = entries[entry_id]
                if target.get("group") is not True:
                    raise RuntimeError(f"dsh insert patch 目标不是 group: {entry_id}")
                children = target.get("config")
                if children is None:
                    children = []
                    target["config"] = children
                if not isinstance(children, list):
                    raise RuntimeError(f"dsh group {entry_id} 的 config 必须是列表")
                children.extend(inserted)
            index_rows(inserted)
            continue

        if not isinstance(entry_id, str) or not entry_id:
            raise RuntimeError(f"未知 dsh patch 操作（非 insert patch 必须有 id）: {patch!r}")
        target = entries.get(entry_id)
        if target is None:
            raise RuntimeError(f"dsh patch 目标不存在: {entry_id}")
        asserted_name = patch.get("name")
        if asserted_name is not None and asserted_name != target.get("name"):
            raise RuntimeError(
                f"dsh patch name 不匹配: {entry_id}: "
                f"expected {target.get('name')!r}, got {asserted_name!r}"
            )
        for key, value in patch.items():
            if key not in {"id", "name"}:
                target[key] = value
    return rows


def _dsh_disabled_on_posix(value, entry_id):
    """求值 canonical POSIX Web composition 中允许出现的 disabled 形状。"""
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, _DshJsExpression):
        expression = str(value).strip()
        if expression == "process.platform === 'win32'":
            return False
        if expression == "process.platform !== 'win32'":
            return True
        raise RuntimeError(f"dsh entry {entry_id} 含未知 disabled !!js 表达式: {expression!r}")
    raise RuntimeError(f"dsh entry {entry_id} 的 disabled 值无法按 POSIX 求值: {value!r}")


def _dsh_owning_package_name(specifier, entry_id):
    """把 bare package subpath 折叠为 inventory 使用的所属 npm 包名。"""
    if not isinstance(specifier, str) or not specifier:
        raise RuntimeError(f"dsh entry {entry_id} 缺少静态 package name")
    if specifier.startswith("cordis:"):
        return None
    if specifier.startswith("@"):
        parts = specifier.split("/")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise RuntimeError(f"dsh entry {entry_id} 的 scoped package name 无效: {specifier!r}")
        return "/".join(parts[:2])
    if specifier.startswith(".") or ":" in specifier or Path(specifier).is_absolute():
        raise RuntimeError(f"dsh entry {entry_id} 使用了无法静态归属的模块: {specifier!r}")
    return specifier.split("/", 1)[0]


def _dsh_active_package_names(rows):
    """递归收集 POSIX 下存活、非结构性 Loader rows 的所属包。"""
    names = set()

    def visit(row, parent_active=True):
        entry_id = row.get("id")
        if not isinstance(entry_id, str) or not entry_id:
            raise RuntimeError(f"dsh composition entry 缺少有效 id: {row!r}")
        active = parent_active and not _dsh_disabled_on_posix(row.get("disabled"), entry_id)
        if not active:
            return
        if row.get("group") is True:
            children = row.get("config")
            if not isinstance(children, list):
                raise RuntimeError(f"dsh group {entry_id} 的 config 必须是列表")
            for child in children:
                if not isinstance(child, dict):
                    raise RuntimeError(f"dsh group {entry_id} 含非对象 child")
                visit(child, active)
            return
        package_name = _dsh_owning_package_name(row.get("name"), entry_id)
        if package_name is not None:
            names.add(package_name)

    for row in rows:
        visit(row)
    return names


@functools.cache
def _dsh_posix_web_host_package_names():
    """按真实 bundle patch 语义组成默认 POSIX Web host 的存活包集合。"""
    patch_paths = (
        DSH_ROOT / "packages" / "bundle" / "base" / "cordis.patch.yml",
        DSH_ROOT / "packages" / "bundle" / "web-app" / "cordis.patch.yml",
    )
    patches = []
    for path in patch_paths:
        patches.extend(_dsh_load_yaml_list(path))
    return frozenset(_dsh_active_package_names(_dsh_apply_entry_patches(patches)))


def _dsh_plugin_inventory(request_kind):
    """严格复刻默认 POSIX Web host + live preset 的 dsh_plugin_packages。"""
    mode = _dsh_mode(request_kind)
    with _DSH_METADATA_LOCK:
        if request_kind in _DSH_PLUGIN_PACKAGES:
            return _DSH_PLUGIN_PACKAGES[request_kind]
        preset_path = (
            DSH_ROOT / "packages" / "preset" / "agent-presets" / "presets"
            / mode / "agent.cordis.yml"
        )
        names = set(_dsh_posix_web_host_package_names())
        names.update(_dsh_active_package_names(_dsh_load_yaml_list(preset_path)))
        manifests = _dsh_manifest_index()
        unresolved = sorted(name for name in names if name not in manifests)
        if unresolved:
            raise RuntimeError(f"dsh active package 找不到 manifest: {unresolved}")
        packages = [manifests[name] for name in names]
        packages.sort(key=lambda item: (item["name"], item["version"]))
        _DSH_PLUGIN_PACKAGES[request_kind] = packages
        return packages


@functools.cache
def _dsh_request_body(request_kind, model):
    prompt, tools = _dsh_system_prompt_and_tools(request_kind, model)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": DSH_PROMPT},
    ]
    runtime_context = _dsh_runtime_context(request_kind)
    if runtime_context is not None:
        # Web standard/PTC 在首轮用户消息后追加这一条 plugin snapshot。
        messages.append({"role": "user", "content": runtime_context})
    return {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        # dsh 的 request option 设为 reasoningEffort=off 时生成这一字段；
        # 保持字母 signature 与 raw 的非思考口径一致。
        "thinking": {"type": "disabled"},
        "max_tokens": DSH_DEFAULT_MAX_TOKENS,
        "tools": tools,
        # 以下两个字段是监测所必需、真实 coding 请求通常不带的唯一额外项。
        "logprobs": True,
        "top_logprobs": 20,
        "dsh_plugin_packages": {
            "version": 1,
            "packages": _dsh_plugin_inventory(request_kind),
        },
    }


@functools.cache
def _dsh_request_payload(request_kind, model):
    return json.dumps(
        _dsh_request_body(request_kind, model),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def preflight(models=None, kinds=None):
    """Validate pinned DSH inputs and build the selected request bodies offline."""
    models = MODELS if models is None else models
    kinds = REQUEST_KINDS if kinds is None else kinds
    requested = [kind for kind in kinds if kind in DSH_REQUEST_KINDS]
    if not requested:
        return
    manifest = json.loads((DSH_ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_commit"] != DSH_SOURCE_COMMIT:
        raise RuntimeError("DSH pinned source commit mismatch")
    for relative, expected in manifest["sha256"].items():
        digest = hashlib.sha256((DSH_ROOT / relative).read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"DSH pinned input changed: {relative}")
    _dsh_user_agent()
    for model in models:
        for kind in requested:
            _dsh_request_payload(kind, model)
    n_bodies = len(models) * len(requested)
    print(f"DSH 输入预检通过：固定提交 {DSH_SOURCE_COMMIT[:12]}，{n_bodies} 种请求体有效", flush=True)


def _parse_dsh_stream(text, capture=None):
    capture = capture if capture is not None else {}
    capture["response_text"] = text
    events = []
    parse_errors = []
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            events.append(json.loads(stripped))
        except ValueError as exc:
            parse_errors.append(str(exc))
    else:
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                events.append(json.loads(payload))
            except ValueError as exc:
                parse_errors.append(str(exc))
    capture["response_events"] = events
    capture["response_parse_errors"] = parse_errors
    fingerprint = ""
    fingerprints = []
    response_ids = []
    output = []
    content_logprobs = []
    finish_reasons = []
    top = None
    usage = None
    saw_tool_call = False
    for event in events:
        if not isinstance(event, dict):
            parse_errors.append("SSE event is not an object")
            continue
        fingerprint = event.get("system_fingerprint") or fingerprint
        if event.get("system_fingerprint") and event["system_fingerprint"] not in fingerprints:
            fingerprints.append(event["system_fingerprint"])
        if event.get("id") and event["id"] not in response_ids:
            response_ids.append(event["id"])
        usage = event.get("usage") or usage
        choices = event.get("choices") or []
        if not isinstance(choices, list):
            parse_errors.append("SSE choices is not a list")
            continue
        if not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            parse_errors.append("SSE choice is not an object")
            continue
        delta = choice.get("delta") or {}
        message = choice.get("message") or {}
        if not isinstance(delta, dict) or not isinstance(message, dict):
            parse_errors.append("SSE delta/message is not an object")
            continue
        content = delta.get("content") or message.get("content")
        if content:
            if isinstance(content, str):
                output.append(content)
            else:
                parse_errors.append("SSE content is not text")
        if choice.get("finish_reason"):
            finish_reasons.append(choice["finish_reason"])
        if (
            delta.get("tool_calls")
            or message.get("tool_calls")
            or choice.get("finish_reason") == "tool_calls"
        ):
            saw_tool_call = True
        lp = choice.get("logprobs")
        if lp is not None and not isinstance(lp, dict):
            parse_errors.append("SSE logprobs is not an object")
            continue
        if lp and lp.get("content") is not None and not isinstance(lp["content"], list):
            parse_errors.append("SSE logprobs.content is not a list")
            continue
        if lp and lp.get("content"):
            content_logprobs.extend(lp["content"])
        if lp and lp.get("content") and top is None:
            first = lp["content"][0]
            top = first
    capture.update(fingerprint=fingerprint or None, fingerprints=fingerprints,
                   response_id=response_ids[0] if response_ids else None,
                   response_ids=response_ids, output="".join(output),
                   logprobs=content_logprobs, finish_reasons=finish_reasons,
                   saw_tool_call=saw_tool_call)
    hit, total = _capture_usage(capture, usage)
    if parse_errors:
        raise InvalidSampleResponse("malformed response: " + parse_errors[0])
    if top is None:
        if saw_tool_call:
            raise ToolCallSampleResponse("tool call without content logprobs")
        raise InvalidSampleResponse(
            "no streamed logprobs。这是正常现象，脚本依然在运行，请等待"
        )
    try:
        vector = _vector_from_first_content_logprob(top)
    except (RuntimeError, KeyError, TypeError, ValueError, OverflowError, AttributeError) as e:
        raise InvalidSampleResponse(str(e)) from e
    return vector, fingerprint, hit, total


def _dsh_headers(session_id):
    return {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": _dsh_user_agent(),
        "X-Deepseek-Harness-User-Id": _dsh_anonymous_user_id(),
        "X-Deepseek-Harness-Session-Id": session_id,
    }


def _fetch_dsh_once(model, request_kind, session_id, capture=None):
    if not API_KEY:
        raise RuntimeError("未设置环境变量 DEEPSEEK_API_KEY")
    capture = capture if capture is not None else {}
    headers = _dsh_headers(session_id)
    capture["request_headers"] = headers
    capture["request_url"] = API_URL
    capture["wire_body_sha256"] = hashlib.sha256(_dsh_request_payload(request_kind, model)).hexdigest()
    req = urllib.request.Request(
        API_URL,
        data=_dsh_request_payload(request_kind, model),
        headers={**headers, "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    started = time.perf_counter()
    parts = []
    capture.update(ttft_seconds=None, ttft_kind="first_content_sse_observed",
                   first_event_seconds=None)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            _capture_http(capture, resp.status, resp.headers)
            capture["headers_seconds"] = time.perf_counter() - started
            for line in resp:
                parts.append(line)
                if not line.startswith(b"data:"):
                    continue
                elapsed = time.perf_counter() - started
                if capture["first_event_seconds"] is None:
                    capture["first_event_seconds"] = elapsed
                if capture["ttft_seconds"] is None:
                    try:
                        event = json.loads(line[5:].strip())
                        if any((c.get("delta") or {}).get("content") for c in event.get("choices", [])):
                            capture["ttft_seconds"] = elapsed
                    except (ValueError, AttributeError):
                        pass  # Full parser below reports malformed payload, preserving text.
    except Exception:
        # Preserve metadata already delivered before a socket/read interruption.
        partial = b"".join(parts).decode("utf-8", errors="replace")
        try:
            _parse_dsh_stream(partial, capture)
        except Exception:
            pass
        raise
    finally:
        capture["response_text"] = b"".join(parts).decode("utf-8", errors="replace")
    return _parse_dsh_stream(capture["response_text"], capture)


def _is_retryable_request_error(error):
    """只对传输故障、限流和暂时性服务端错误进行重试退避。"""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    if isinstance(status, int):
        return status in {408, 409, 425, 429} or 500 <= status <= 599
    if isinstance(error, (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError)):
        return True
    return type(error).__name__ in {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
    }


def _audit_template(model, request_kind):
    if request_kind == "raw":
        body = _raw_request_options(model)
        body.update(body.pop("extra_body"))
        headers = {}  # Actual SDK-generated safe headers are captured on the attempt.
    else:
        body = _dsh_request_body(request_kind, model)
        headers = _dsh_headers(None)
        headers.pop("X-Deepseek-Harness-Session-Id")
    return {"method": "POST", "url": API_URL, "body": body, "headers": headers}


def _capture_error(capture, error):
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    response = getattr(error, "response", None)
    request = getattr(error, "request", None) or getattr(response, "request", None)
    if request is not None:
        capture["request_headers"] = _safe_headers(getattr(request, "headers", None))
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if status is not None:
        _capture_http(capture, status, headers)
    # HTTPError is also a readable response; keep server diagnostics.
    if isinstance(error, urllib.error.HTTPError):
        try:
            capture["response_text"] = error.read().decode("utf-8", errors="replace")
        except Exception:
            pass
    elif response is not None:
        try:
            capture["response_text"] = response.text
        except Exception:
            pass
    message = str(error)
    if API_KEY:
        message = message.replace(API_KEY, "[REDACTED]")
    capture.update(error_type=type(error).__name__, error_message=message,
                   retryable=_is_retryable_request_error(error))


def fetch_once(model, request_kind, session_id=None, *, recorder=None,
               run_id=None, source="monitor", sample_id=None, on_attempt=None,
               sample_attempt=1):
    """Return one valid record; persist EVERY physical attempt before retry/resample.

    Audit failures abort outside the network retry handler: never repeat a charged
    request because a disk write or observer failed. A pre-written 'started' row
    remains visible if the process is killed while waiting for the server.
    """
    if not API_KEY:
        raise RuntimeError("未设置环境变量 DEEPSEEK_API_KEY")
    if request_kind != "raw" and session_id is None:
        raise RuntimeError("dsh 请求缺少 session id")
    recorder = recorder if recorder is not None else RequestStore()
    run_id = run_id or str(uuid.uuid4())
    sample_id = sample_id or str(uuid.uuid4())
    template = _audit_template(model, request_kind)
    request_sha256 = hashlib.sha256(json.dumps(
        template, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    last_err = None
    for attempt in range(3):
        record = {
            "schema_version": 1, "attempt_id": str(uuid.uuid4()),
            "run_id": run_id, "source": source, "sample_id": sample_id,
            "sample_attempt": sample_attempt, "attempt_number": attempt + 1,
            "model": model, "request_kind": request_kind, "session_id": session_id,
            "started_at": datetime.now(AUDIT_TZ).isoformat(),
            "status": "started", "request_sha256": request_sha256,
            "request_headers": (_dsh_headers(session_id) if request_kind != "raw" else {}),
            "fingerprint": None, "fingerprints": [], "usage": None,
            "cache_hit_tokens": None, "cache_prompt_tokens": None, "cache_rate": None,
            "vector": None, "signature_id": None, "signature_is_new": None,
            "signature_status": "unclassified", "ttft_seconds": None,
        }
        recorder.start_attempt(record, template)
        started = time.perf_counter()
        capture = {}
        error = None
        try:
            if request_kind == "raw":
                vec, fp, hit, total = _fetch_raw_once(model, capture=capture)
            else:
                vec, fp, hit, total = _fetch_dsh_once(model, request_kind, session_id, capture=capture)
            capture.update(status="valid", vector=vec, fingerprint=fp or None,
                           cache_hit_tokens=hit, cache_prompt_tokens=total,
                           cache_rate=_cache_rate(hit, total))
        except InvalidSampleResponse as e:
            error = e
            _capture_error(capture, e)
            capture.update(status="invalid", signature_status="invalid_sample")
        except Exception as e:  # noqa: BLE001
            error = e
            _capture_error(capture, e)
            capture.update(status="error", signature_status="request_error")
        capture.update(completed_at=datetime.now(AUDIT_TZ).isoformat(),
                       duration_seconds=time.perf_counter() - started)
        recorder.finish_attempt(record["attempt_id"], capture)
        record.update(capture)
        if on_attempt is not None:
            on_attempt(record)
        if error is None:
            return record
        if isinstance(error, InvalidSampleResponse):
            raise InvalidSampleResponse(f"{model}/{request_kind} 样本无效（不退避）: {capture['error_message']}") from error
        if not _is_retryable_request_error(error):
            raise RuntimeError(f"{model}/{request_kind} 非暂时性错误（不重试）: {capture['error_message']}") from error
        last_err = capture["error_message"]
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{model}/{request_kind} 请求失败: {last_err}")


def _new_dsh_session_id():
    """复刻 Web session/create 默认身份：session-<UUIDv4>。"""
    return f"session-{uuid.uuid4()}"


def collect(model, *, recorder=None, run_id=None, on_attempt=None):
    """四种请求交错采样；每个 dsh 样本模拟一个全新的 Web 会话。"""
    if not API_KEY:
        raise RuntimeError("未设置环境变量 DEEPSEEK_API_KEY")
    data = {kind: [] for kind in REQUEST_KINDS}
    recorder = recorder if recorder is not None else RequestStore()
    run_id = run_id or str(uuid.uuid4())
    # Invalid semantic resamples reuse the logical slot, but still open a fresh
    # DSH session as before. Transport retries reuse that session.
    slots = collections.deque(
        {"kind": kind, "sample_id": str(uuid.uuid4()), "sample_attempt": 1}
        for _ in range(SAMPLES_PER_KIND) for kind in REQUEST_KINDS
    )
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        while slots:
            batch = [slots.popleft() for _ in range(min(WORKERS * 4, len(slots)))]
            futures = [
                (slot, ex.submit(
                    fetch_once, model, slot["kind"],
                    None if slot["kind"] == "raw" else _new_dsh_session_id(),
                    recorder=recorder, run_id=run_id, source="monitor",
                    sample_id=slot["sample_id"], sample_attempt=slot["sample_attempt"],
                    on_attempt=on_attempt))
                for slot in batch
            ]
            for slot, future in futures:
                kind = slot["kind"]
                try:
                    data[kind].append(future.result())
                except InvalidSampleResponse as e:
                    print(f"[{model}/{kind}] err: {e}", flush=True)
                    if slot["sample_attempt"] >= MAX_SAMPLE_ATTEMPTS:
                        for _, pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            f"{model}/{kind}: {MAX_SAMPLE_ATTEMPTS} invalid responses for one sample"
                        ) from e
                    slot["sample_attempt"] += 1
                    slots.append(slot)
                except Exception:
                    # 永久错误或传输重试耗尽应终止本轮，不能当成无效样本无限补发。
                    for _, pending in futures:
                        pending.cancel()
                    raise
    elapsed = time.time() - t0
    for kind in REQUEST_KINDS:
        known = [r for r in data[kind] if r.get("cache_rate") is not None]
        hit_sum = sum(r["cache_hit_tokens"] for r in known)
        prompt_sum = sum(r["cache_prompt_tokens"] for r in known)
        rate_s = f"{hit_sum / prompt_sum * 100:.1f}%" if prompt_sum else "n/a"
        print(f"[{model}/{kind}] 采集 {len(data[kind])} 次，缓存命中 {rate_s}", flush=True)
    print(f"[{model}] 合计采集 {sum(map(len, data.values()))} 次，耗时 {elapsed:.0f}s", flush=True)
    return data


def load_state(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"states": [], "total_seen": 0, "last_fingerprint": "",
            "consecutive_failures": 0, "last_main_idx": None, "last_round": None}


def match_state(vec, states):
    """精确相等匹配：logprob 是离散的，26 维向量逐位相同才算同一 signature。"""
    key = tuple(vec)
    for i, st in enumerate(states):
        if tuple(st["vec"]) == key:
            return i
    return None


def run_model(model, *, recorder=None, run_id=None):
    cfg = MODELS[model]
    recorder = recorder if recorder is not None else RequestStore()
    run_id = run_id or str(uuid.uuid4())
    states_by_kind = {
        request_kind: load_state(cfg["states"][request_kind])
        for request_kind in REQUEST_KINDS
    }
    now_str = datetime.now(AUDIT_TZ).strftime("%Y-%m-%d %H:%M:%S")
    def classify_existing(record):
        if record["status"] != "valid":
            return
        kind = record["request_kind"]
        idx = match_state(record["vector"], states_by_kind[kind]["states"])
        updates = {
            "signature_id": idx, "signature_is_new": idx is None,
            "signature_status": "matched" if idx is not None else "unmatched_at_run_start",
            "signature_state_file": cfg["states"][kind].name,
            "signature_reference_time": now_str,
        }
        recorder.finish_attempt(record["attempt_id"], updates)
        record.update(updates)
    data_by_kind = collect(model, recorder=recorder, run_id=run_id, on_attempt=classify_existing)

    attempts_by_kind = {kind: [] for kind in REQUEST_KINDS}
    for attempt in recorder.iter_attempts(run_id=run_id, source="monitor", model=model):
        attempts_by_kind[attempt["request_kind"]].append(attempt)
    results = []
    for request_kind in REQUEST_KINDS:
        state = states_by_kind[request_kind]
        data = data_by_kind[request_kind]
        attempts = attempts_by_kind[request_kind]
        fp_counts = collections.Counter(r["fingerprint"] for r in data if r.get("fingerprint"))
        all_fp_counts = collections.Counter(
            fp for r in attempts for fp in (r.get("fingerprints") or [r.get("fingerprint")]) if fp
        )
        fingerprint = fp_counts.most_common(1)[0][0] if fp_counts else ""
        counts = collections.Counter()
        had_baseline = bool(state['states'])
        new_states = []
        for record in data:
            vec = record["vector"]
            idx = match_state(vec, state["states"])
            first_observation = idx is None
            if idx is None:
                idx = len(state["states"])
                state["states"].append({"vec": vec, "first_seen": now_str, "seen": 0})
                new_states.append(idx)
            state["states"][idx]["seen"] += 1
            counts[idx] += 1
            record.update(signature_id=idx, signature_is_new=idx in new_states,
                          signature_first_observation=first_observation,
                          signature_status="classified")
        state["total_seen"] += len(data)
        main_idx = counts.most_common(1)[0][0]
        main_share = counts[main_idx] / len(data)

        # Compare observations with the baseline from this model and request mode.
        track = state
        reasons = []
        if had_baseline and len(new_states) >= 3:
            reasons.append(
                f"成批涌现 {len(new_states)} 个未知新 signature: "
                + ", ".join("#" + str(i) for i in new_states)
            )
        if track.get("last_fingerprint") and track["last_fingerprint"] != fingerprint:
            if fingerprint:
                reasons.append(f"fingerprint 变化: {track['last_fingerprint']} → {fingerprint}")
        previous_fps = set(track.get("last_fingerprint_counts") or {})
        if not previous_fps and track.get("last_fingerprint"):
            previous_fps.add(track["last_fingerprint"])
        unexpected_fps = set(all_fp_counts) - previous_fps if previous_fps else set()
        if unexpected_fps:
            reasons.append("单请求发现新 fingerprint: " + ", ".join(
                f"{fp} ({all_fp_counts[fp]} 次)" for fp in sorted(unexpected_fps)))

        # ── 规则 5：缓存命中塌方（2026-09-27 新增）──
        # Keep valid-sample aggregate semantics for existing charts/baselines.
        known_cache = [r for r in data if r.get("cache_rate") is not None]
        hit_sum = sum(r["cache_hit_tokens"] for r in known_cache)
        prompt_sum = sum(r["cache_prompt_tokens"] for r in known_cache)
        cache_rate = (hit_sum / prompt_sum) if prompt_sum else None
        prev_cache_rate = track.get("last_cache_rate")
        prev_cache_epoch = track.get("last_cache_epoch") or 0.0
        cache_cold = (time.time() - prev_cache_epoch) > CACHE_COLD_GAP_H * 3600
        if cache_rate is not None:
            if (
                prev_cache_rate is not None
                and not cache_cold
                and prev_cache_rate >= CACHE_OK_MIN
                and cache_rate < CACHE_ALARM_MAX
            ):
                reasons.append(
                    f"缓存命中塌方: 上轮 {prev_cache_rate*100:.0f}% → 本轮 {cache_rate*100:.1f}%"
                    "（固定 prompt 近乎全 miss，疑似换检查点/后端）"
                )
            track["last_cache_rate"] = cache_rate
            track["last_cache_epoch"] = time.time()

        # 基线健康（上轮≥50% 且非冷启动）时，任一单请求命中率 < PER_REQ_CACHE_FLOOR 即报警
        baseline_ok = (
            prev_cache_rate is not None
            and prev_cache_rate >= CACHE_OK_MIN
            and not cache_cold
        )
        bad = (
            [r for r in attempts if r.get("cache_rate") is not None and r["cache_rate"] < PER_REQ_CACHE_FLOOR]
            if baseline_ok
            else []
        )
        if bad:
            # Use the classified valid record, never a positional zip.
            by_id = {r["attempt_id"]: r for r in data}
            bad = [by_id.get(r["attempt_id"], r) for r in bad]
            worst = min(r["cache_rate"] for r in bad)
            reasons.append(
                f"单请求缓存异常: {len(bad)}/{len(attempts)} 次实际请求命中率 "
                f"<{PER_REQ_CACHE_FLOOR*100:.0f}%（最差 {worst*100:.1f}%），"
                "疑似换检查点/后端"
            )
            for request in bad:
                reasons.append(
                    f"attempt={request['attempt_id']}，{request['started_at']}，"
                    f"status={request['status']}，signature={request.get('signature_id')}，"
                    f"new={request.get('signature_is_new')}，fp={request.get('fingerprint')}，"
                    f"cache={request.get('cache_hit_tokens')}/{request.get('cache_prompt_tokens')}"
                )
        watch_map = cfg.get("zero_watch")
        if watch_map is not None:
            # Use the historical Pro alert rules when explicitly selected.
            watch_idx = watch_map.get(request_kind)
            if watch_idx is not None:
                watch_present = counts.get(watch_idx, 0) > 0
                if track.get("watch_prev_present") and not watch_present:
                    reasons.append(
                        f"signature #{watch_idx} 归零: 上轮在场，本轮 {len(data)} 次采样零出现"
                    )
                track["watch_prev_present"] = watch_present
        else:
            prev_main = track.get("last_main_idx")
            prev_share = track.get("last_main_share") or 0
            if prev_main is not None and prev_main != main_idx:
                prev_share_now = counts.get(prev_main, 0) / len(data)
                if prev_share >= 0.30 and prev_share_now < 0.02:
                    reasons.append(
                        f"主 signature 塌方: #{prev_main}（上轮占 {prev_share*100:.0f}%）"
                        f"本轮仅占 {prev_share_now*100:.1f}%"
                    )
            track["last_main_idx"] = main_idx
            track["last_main_share"] = main_share
            track.pop("pending_main", None)
            track.pop("pending_count", None)
        if fingerprint:
            track["last_fingerprint"] = fingerprint
        if all_fp_counts:
            track["last_fingerprint_counts"] = dict(all_fp_counts)
        track["consecutive_failures"] = 0

        rec = {
            "schema_version": 2,
            "run_id": run_id,
            "request_audit_db": recorder.path.name,
            "request_attempt_ids": [r["attempt_id"] for r in data],
            "all_attempt_ids": [r["attempt_id"] for r in attempts],
            "attempt_status_counts": dict(collections.Counter(r["status"] for r in attempts)),
            "time": now_str,
            "model": model,
            "request_kind": request_kind,
            "n": len(data),
            "fingerprint": fingerprint,
            "fingerprint_counts": dict(fp_counts),
            "all_attempt_fingerprint_counts": dict(all_fp_counts),
            "counts": {str(k): v for k, v in counts.items()},
            "new_states": new_states,
            "main_share": round(main_share, 4),
            "main_idx": main_idx,
            "cache": {
                "hit": hit_sum,
                "prompt": prompt_sum,
                "rate": round(cache_rate, 4) if cache_rate is not None else None,
                # [signature_id, hit, prompt_total]：用于检验"新 signature 是否伴随缓存 miss"
                "reqs": [
                    [r["signature_id"], r.get("cache_hit_tokens"), r.get("cache_prompt_tokens")]
                    for r in data
                ],
            },
        }
        # Commit the ID registry before publishing IDs referencing newly-added states.
        # Any crash before this point leaves the complete vector in the audit DB.
        atomic_write_json(cfg["states"][request_kind], state)
        for record in data:
            recorder.finish_attempt(record["attempt_id"], {
                key: record[key] for key in (
                    "signature_id", "signature_is_new", "signature_first_observation", "signature_status")
            })
        with open(cfg["histories"][request_kind], "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        rate_s = f"{cache_rate*100:.1f}%" if cache_rate is not None else "n/a"
        bad_s = f"，单请求异常 {len(bad)}" if bad else ""
        print(
            f"[{model}/{request_kind}] 主 signature #{main_idx} 占 {main_share*100:.1f}%，"
            f"新 signature {len(new_states)} 个，fp={fingerprint[:12]}，"
            f"缓存命中 {rate_s}{bad_s}",
            flush=True,
        )
        results.append({
            "model": model,
            "request_kind": request_kind,
            "n": len(data),
            "reasons": reasons,
            "counts": counts,
            "states": state["states"],
            "main_idx": main_idx,
            "main_share": main_share,
            "fingerprint": fingerprint,
            "fingerprint_counts": dict(all_fp_counts),
            "run_id": run_id,
            "new_states": new_states,
            "time": now_str,
        })

    return results


# ---------------- 时间线画图 ----------------
def vec_top2(vec):
    idx = sorted(range(26), key=lambda i: -vec[i])[:2]
    return " ".join(f"{LETTERS[j]}{vec[j]*100:.0f}" for j in idx)


def _load_history_records(path, request_kind):
    compressed = Path(str(path) + ".gz")
    if path.exists():
        handle = path.open(encoding="utf-8")
    elif compressed.exists():
        handle = gzip.open(compressed, "rt", encoding="utf-8")
    else:
        return []
    records = []
    with handle as f:
        for line_no, line in enumerate(f, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"跳过损坏历史行 {path}:{line_no}: {e}", flush=True)
                continue
            if "counts" not in record or "time" not in record:
                continue
            if record.get("request_kind", request_kind) != request_kind:
                continue
            if not record.get("n"):
                record["n"] = sum(record["counts"].values())
            records.append(record)
    records.sort(key=lambda record: record["time"])
    return records


def plot_timeline(out, window_hours=TIMELINE_WINDOW_H, dpi=150):
    """Plot signature shares in model columns and request mode rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams["axes.unicode_minus"] = False

    figsize = (12 * len(MODELS), 4 * len(REQUEST_KINDS))
    fig, axes = plt.subplots(
        len(REQUEST_KINDS), len(MODELS), figsize=figsize, sharex="col", squeeze=False
    )
    for col, (model, cfg) in enumerate(MODELS.items()):
        for row, request_kind in enumerate(REQUEST_KINDS):
            states = load_state(cfg["states"][request_kind])["states"]
            ax = axes[row][col]
            request_label = REQUEST_KIND_LABELS[request_kind]
            records = _load_history_records(cfg["histories"][request_kind], request_kind)
            if records:
                # 只画该序列最新点往前 TIMELINE_WINDOW_H 小时。
                latest_t = datetime.strptime(records[-1]["time"], "%Y-%m-%d %H:%M:%S")
                cutoff_t = latest_t - timedelta(hours=window_hours)
                records = [
                    record for record in records
                    if datetime.strptime(record["time"], "%Y-%m-%d %H:%M:%S") >= cutoff_t
                ]
            if not records:
                ax.set_title(f"{model} · {request_label} (no data)", fontsize=12)
                ax.text(0.5, 0.5, "No observations", ha="center", va="center",
                        transform=ax.transAxes, fontsize=11, color=GRAY)
                ax.set_ylabel(f"{request_label}\nSignature share (%)", fontsize=11)
                ax.grid(alpha=0.3)
                ax.set_ylim(-2, 105)
                ax.tick_params(labelsize=9)
                continue

            times = [datetime.strptime(record["time"], "%Y-%m-%d %H:%M:%S") for record in records]
            all_ids = set()
            for record in records:
                all_ids.update(record["counts"].keys())
            series = {
                sid: [record["counts"].get(sid, 0) / record["n"] * 100 for record in records]
                for sid in all_ids
            }

            # 当前 top3（最后一条记录）。
            last = records[-1]["counts"]
            top3 = [sid for sid, _ in sorted(last.items(), key=lambda item: -item[1])[:3]]

            def label(sid):
                i = int(sid)
                return f"#{sid} {vec_top2(states[i]['vec'])}" if i < len(states) else f"#{sid}"

            # 灰色：非 top3。线照画，但只有窗口峰值占比达标的才进 legend。
            peaks = {sid: max(series[sid]) for sid in all_ids}
            gray_ranked = sorted(
                (sid for sid in all_ids if sid not in top3),
                key=lambda sid: -peaks[sid],
            )
            labeled_gray = [
                sid for sid in gray_ranked if peaks[sid] >= LEGEND_SHARE_MIN
            ][:LEGEND_MAX_GRAY]
            n_omitted = len(gray_ranked) - len(labeled_gray)
            for sid in gray_ranked:
                ax.plot(times, series[sid], lw=1.1, alpha=0.45, color=GRAY,
                        marker="o", ms=2.5,
                        label=label(sid) if sid in labeled_gray else None)
            # top3 彩色粗线。
            for rank, sid in enumerate(top3):
                ax.plot(
                    times,
                    series[sid],
                    lw=2.6,
                    color=TOP_COLORS[rank],
                    marker="s" if rank == 0 else ("o" if rank == 1 else "^"),
                    ms=4.5,
                    label=label(sid),
                    zorder=5,
                )

            ax.set_ylabel(f"{request_label}\nSignature share (%)", fontsize=11)
            ax.set_title(
                f"{model} · {request_label} (latest: "
                + ", ".join(label(sid) for sid in top3) + ")",
                fontsize=12,
            )
            ax.grid(alpha=0.3)
            ax.set_ylim(-2, 105)
            ax.tick_params(labelsize=9)
            handles, legend_labels = ax.get_legend_handles_labels()
            if n_omitted > 0:
                from matplotlib.lines import Line2D
                handles.append(Line2D([0], [0], color=GRAY, lw=1.1, alpha=0.45))
                legend_labels.append(f"{n_omitted} other signatures")
            top_labels = [label(sid) for sid in top3]
            order = [legend_labels.index(item) for item in top_labels]
            order += [i for i in range(len(legend_labels)) if i not in order]
            ax.legend(
                [handles[i] for i in order],
                [legend_labels[i] for i in order],
                ncol=2,
                fontsize=8,
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
            )

    for ax in axes[-1]:
        ax.set_xlabel("Time (UTC+08:00)", fontsize=11)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate(rotation=40)
    fig.suptitle(
        "DeepSeek logprob signature shares",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"时间线已保存: {out}")


def print_alerts(result):
    for reason in result["reasons"]:
        print(f"[ALERT] {result['model']}/{result['request_kind']} {reason}",
              file=sys.stderr, flush=True)


def positive_int(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def live_data_dir(path):
    path = path.expanduser().resolve()
    archive = DEFAULT_DATA_DIR.parent / "data"
    if path == archive or archive in path.parents:
        raise ValueError("Choose a runtime directory outside the bundled historical data")
    return path


def main(argv=None):
    global DATA_DIR, MODELS, REQUEST_KINDS, SAMPLES_PER_KIND, WORKERS
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plot-only", action="store_true", help="plot stored observations offline")
    action.add_argument("--preflight-only", action="store_true", help="validate pinned input offline")
    action.add_argument("--plot", action="store_true", help="save a timeline after sampling")
    parser.add_argument("--model", action="append",
                        help="model ID, repeatable (default: deepseek-v4-pro and deepseek-v4-flash)")
    parser.add_argument("--mode", action="append", choices=ALL_REQUEST_KINDS,
                        help="request mode, repeatable (default: all four)")
    parser.add_argument("--samples", type=positive_int, default=100, help="valid samples per track")
    parser.add_argument("--workers", type=positive_int, default=5, help="concurrent requests per model")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="state and history directory")
    parser.add_argument("--output", type=Path, help="timeline PNG output path")
    parser.add_argument("--window-hours", type=positive_int, default=TIMELINE_WINDOW_H)
    parser.add_argument("--watch-pro-raw-zero", action="store_true",
                        help="use the historical Pro rules, including the raw signature #0 zero-count alert")
    args = parser.parse_args(argv)

    selected_models = tuple(dict.fromkeys(args.model or DEFAULT_MODELS))
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", model) for model in selected_models):
        parser.error("model IDs may only contain letters, digits, periods, underscores and hyphens")
    if len({model.casefold() for model in selected_models}) != len(selected_models):
        parser.error("model IDs resolve to conflicting state filenames")
    REQUEST_KINDS = tuple(kind for kind in ALL_REQUEST_KINDS if not args.mode or kind in args.mode)
    DATA_DIR = args.data_dir.expanduser().resolve()
    MODELS = {model: track_paths(DATA_DIR, model) for model in selected_models}
    if args.watch_pro_raw_zero and "deepseek-v4-pro" in MODELS:
        MODELS["deepseek-v4-pro"]["zero_watch"] = {"raw": 0}
    SAMPLES_PER_KIND, WORKERS = args.samples, args.workers
    output = args.output or (DEFAULT_DATA_DIR if args.plot_only else DATA_DIR) / "timeline_states.png"
    archive = DEFAULT_DATA_DIR.parent / "data"
    if (args.plot or args.plot_only) and (output.resolve() == archive or archive in output.resolve().parents):
        parser.error("choose a plot output outside the bundled historical data")

    try:
        if args.plot_only:
            plot_timeline(output, args.window_hours)
            return 0
        preflight()
        if args.preflight_only:
            print("Preflight complete", flush=True)
            return 0
        live_data_dir(DATA_DIR)
        if not API_KEY:
            raise ValueError("Set the DEEPSEEK_API_KEY environment variable")
        with monitor_lock(DATA_DIR / "monitor_audit.lock"):
            run_id = f"monitor-{uuid.uuid4()}"
            recorder = RequestStore(DATA_DIR / "request_audit.sqlite3")
            print(f"Collecting {len(MODELS) * len(REQUEST_KINDS) * SAMPLES_PER_KIND} valid samples "
                  f"(run {run_id})", flush=True)
            for model in MODELS:
                for result in run_model(model, recorder=recorder, run_id=run_id):
                    print_alerts(result)
        if args.plot:
            plot_timeline(output, args.window_hours)
    except Exception as exc:
        detail = str(exc).replace(API_KEY, "[REDACTED]") if API_KEY else str(exc)
        print(f"[ERROR] {detail}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

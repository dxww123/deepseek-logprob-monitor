"""Sample DeepSeek Harness Standard once per model and report cache anomalies."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import hourly_monitor as hm
from request_store import DEFAULT_DATA_DIR, RequestStore, atomic_write_json, monitor_lock

HERE = DEFAULT_DATA_DIR
KIND = "dsh_standard"
MODELS = [
    ("deepseek-v4-pro", "pro", "known_states_pro_dsh_standard.json"),
    ("deepseek-v4-flash", "flash", "known_states_flash_dsh_standard.json"),
]
STATE_F = HERE / "cache_probe_state.json"
HIST_F = HERE / "cache_probe_history.jsonl"
AUDIT_F = HERE / "request_audit.sqlite3"

FLOOR = 0.50
COLD_GAP_S = 2 * 3600   # 距上次运行超过 2h 视为冷启动
RENOTIFY_S = 30 * 60    # 持续 miss 时的追报间隔


def fetch_with_resample(model, max_attempts=3, *, recorder, run_id,
                        sample_id=None, on_attempt=None):
    """一个逻辑样本包含所有网络重试和最多三次语义补采。"""
    sample_id = sample_id or f"probe-sample-{uuid.uuid4()}"
    last = None
    for sample_attempt in range(1, max_attempts + 1):
        try:
            return hm.fetch_once(
                model, KIND, hm._new_dsh_session_id(), recorder=recorder,
                run_id=run_id, source="probe", sample_id=sample_id,
                on_attempt=on_attempt, sample_attempt=sample_attempt,
            )
        except hm.InvalidSampleResponse as e:
            last = e
    error = RuntimeError(f"[{model}] 连续 {max_attempts} 个无效样本: {last}")
    error.record = getattr(last, "record", None)
    raise error from last


def match_signature(vec, known_file):
    """只读匹配；未匹配不等于已确认新 signature，读失败也不能视为未匹配。"""
    result = {
        "signature_id": None, "signature_is_new": None,
        "signature_status": "invalid_sample" if vec is None else "state_unavailable",
        "signature_state_file": known_file, "signature_state_sha256": None,
    }
    if vec is None:
        return result
    try:
        content = (HERE / known_file).read_bytes()
        st = json.loads(content.decode("utf-8-sig"))
        states = st["states"]
        if not isinstance(states, list):
            raise ValueError("states must be a list")
        for state in states:
            if not isinstance(state, dict) or not isinstance(state.get("vec"), list):
                raise ValueError("invalid signature state")
        result["signature_state_sha256"] = hashlib.sha256(content).hexdigest()
        matched = hm.match_state(vec, states)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["signature_state_error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(
        signature_id=matched,
        signature_is_new=False if matched is not None else None,
        signature_status="matched" if matched is not None else "unmatched",
    )
    return result


def load_state():
    try:
        s = json.loads(STATE_F.read_text(encoding="utf-8"))
    except Exception:
        s = {}
    if "models" not in s:
        # 旧版单模型（flash）扁平状态迁移
        s = {"models": {"flash": {k: v for k, v in s.items()
                                  if k in ("last_rate", "last_epoch", "miss_streak", "last_sig")}}}
    return s


def _cache_rate(hit, total):
    if (isinstance(hit, (int, float)) and not isinstance(hit, bool)
            and isinstance(total, (int, float)) and not isinstance(total, bool)
            and math.isfinite(hit) and math.isfinite(total) and 0 <= hit <= total
            and total > 0):
        return hit / total
    return None


def _signature_label(rec):
    status = rec["signature_status"]
    if status == "matched":
        return f"#{rec['signature_id']}（匹配已有）"
    if status == "unmatched":
        return "UNMATCHED（未匹配已有签名，探针不分配新编号）"
    if status == "state_unavailable":
        return "UNKNOWN（签名状态库无法读取）"
    if status == "request_error":
        return "N/A（请求失败，无有效 A–Z 概率向量）"
    return "N/A（无有效 A–Z 概率向量）"


def record_attempt(record, model, short, known_file, now_str, state_all):
    """每个已落盘的物理请求单独判断缓存；无效响应也进入历史与告警。"""
    hit, total = record.get("cache_hit_tokens"), record.get("cache_prompt_tokens")
    rate = _cache_rate(hit, total)
    signature = match_signature(record.get("vector"), known_file)
    if record.get("status") == "error" and record.get("vector") is None:
        signature["signature_status"] = "request_error"
    sig = signature["signature_id"]
    if signature["signature_status"] == "unmatched":
        sig = -1
    st = state_all["models"].setdefault(short, {})
    prev_rate = st.get("last_rate")
    prev_epoch = st.get("last_epoch") or 0.0
    epoch = time.time()
    cold = (epoch - prev_epoch) > COLD_GAP_S
    miss = rate < FLOOR if rate is not None else None
    streak = st.get("miss_streak", 0)
    previous_streak = streak
    notify = None

    if rate is not None:
        if cold:
            # 真实 usage 超过两小时未观测，按冷启动建立新基线。
            streak = 1 if miss else 0
        elif miss:
            streak += 1
            if prev_rate is not None:
                if streak == 1:
                    notify = "first"
                elif epoch - (st.get("last_notify_epoch") or 0) >= RENOTIFY_S:
                    notify = "repeat"
        else:
            if streak > 0 and prev_rate is not None:
                notify = "recover"
            streak = 0

    rec = {
        "schema_version": 2,
        "time": now_str, "model": model, "request_kind": KIND,
        "sig": sig, "fp": record.get("fingerprint"),
        "hit": hit, "prompt": total,
        "rate": rate,
        "miss": miss, "streak": streak, "cold": cold, "notify": notify,
        "previous_streak": previous_streak,
        "audit_db": AUDIT_F.name,
        **{key: record.get(key) for key in (
            "attempt_id", "run_id", "source", "sample_id", "attempt_number", "sample_attempt",
            "started_at", "completed_at", "status", "fingerprint", "session_id",
            "response_id", "request_id", "duration_seconds", "ttft_seconds",
            "request_sha256", "usage", "cache_hit_tokens", "cache_prompt_tokens",
            "error_type", "error_message", "vector",
        )},
        **signature,
    }
    with open(HIST_F, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

    # 缺 usage 既不恢复、也不清空此前 miss；只更新实际尝试时间。
    st["last_attempt_epoch"] = epoch
    st["last_attempt_id"] = record.get("attempt_id")
    if rate is not None:
        st["last_rate"] = rate
        st["last_epoch"] = epoch
        st["miss_streak"] = streak
        st["last_sig"] = sig
    if notify:
        st["last_notify_epoch"] = epoch
    atomic_write_json(STATE_F, state_all)

    sig_s = _signature_label(rec)
    rate_s = f"{rate*100:.1f}%" if rate is not None else "n/a"
    print(f"[probe:{short}] {now_str} sig={sig_s} fp={rec['fp']} hit={hit}/{total} "
          f"rate={rate_s} status={rec['status']} attempt={rec['attempt_id']} "
          f"streak={streak}{' [COLD]' if cold else ''}", flush=True)
    return rec


def notify_attempt(short, rec):
    notify = rec["notify"]
    if not notify:
        return
    tag = "RECOVERY" if notify == "recover" else "ALERT"
    print(f"[{tag}] {short}/dsh_standard cache {notify}: {rec['rate']:.2%} "
          f"({rec['hit']}/{rec['prompt']}), streak={rec['streak']}, "
          f"previous_streak={rec['previous_streak']}, attempt={rec['attempt_id']}",
          file=sys.stderr, flush=True)


def run_model(model, short, known_file, now_str, state_all, *, recorder, run_id):
    observed = set()
    notifications = []

    def observe(record):
        attempt_id = record["attempt_id"]
        if attempt_id in observed:
            return
        observed.add(attempt_id)
        rec = record_attempt(record, model, short, known_file, now_str, state_all)
        recorder.finish_attempt(attempt_id, {
            key: value for key, value in rec.items() if key.startswith("signature_")
        })
        if rec["notify"]:
            notifications.append(rec)

    try:
        record = fetch_with_resample(
            model, recorder=recorder, run_id=run_id, on_attempt=observe,
        )
        observe(record)  # 回调正常执行过时不重复；兼容返回已落盘记录的调用方。
        return record
    except Exception as exc:
        if getattr(exc, "record", None):
            observe(exc.record)
        raise
    finally:
        # 最终采样失败也不能抹掉此前无效响应中的 miss 告警。
        for rec in notifications:
            notify_attempt(short, rec)


def main(argv=None):
    global HERE, STATE_F, HIST_F, AUDIT_F
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)

    try:
        HERE = hm.live_data_dir(args.data_dir)
        hm.DATA_DIR = HERE
        if not hm.API_KEY:
            raise ValueError("Set the DEEPSEEK_API_KEY environment variable")
        hm.preflight(models=[model for model, _, _ in MODELS], kinds=(KIND,))
        STATE_F = HERE / "cache_probe_state.json"
        HIST_F = HERE / "cache_probe_history.jsonl"
        AUDIT_F = HERE / "request_audit.sqlite3"
        with monitor_lock(HERE / "cache_probe.lock"):
            return probe_models()
    except Exception as exc:
        detail = str(exc).replace(hm.API_KEY, "[REDACTED]") if hm.API_KEY else str(exc)
        print(f"[ERROR] {detail}", file=sys.stderr, flush=True)
        return 1


def probe_models():
    now_str = datetime.now(hm.AUDIT_TZ).strftime("%Y-%m-%d %H:%M:%S")
    run_id = f"probe-{uuid.uuid4()}"
    recorder = RequestStore(AUDIT_F)
    state_all = load_state()
    failed = False
    for model, short, known_file in MODELS:
        try:
            run_model(model, short, known_file, now_str, state_all,
                      recorder=recorder, run_id=run_id)
        except Exception as exc:
            failed = True
            detail = str(exc).replace(hm.API_KEY, "[REDACTED]") if hm.API_KEY else str(exc)
            print(f"[ERROR] probe {short}: {detail}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

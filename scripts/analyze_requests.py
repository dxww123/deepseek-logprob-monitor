#!/usr/bin/env python3
"""Read-only, request-level monitor/probe forensics.

Examples (naive dates/times mean Asia/Shanghai):
  python analyze_requests.py --since 2026-09-30 --cache-miss
  python analyze_requests.py --model vision_exp --mode ptc --signature 239 --include-legacy
  python analyze_requests.py --attempt-id ATTEMPT_ID --json --templates
  python analyze_requests.py --status invalid --status error --json --limit 0

The SQLite attempt journal is authoritative. Legacy histories are optional (or
used automatically when the journal is absent), and cannot restore discarded
fingerprints, timestamps, responses, retries, or vectors. A legacy round's
majority fingerprint is NEVER substituted for a request fingerprint.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from request_store import DEFAULT_DATA_DIR

CHINA = timezone(timedelta(hours=8))
MODELS = {
    "pro": "deepseek-v4-pro", "flash": "deepseek-v4-flash",
    "vision_exp": "deepseek-v4-flash-vision-exp", "vexp": "deepseek-v4-flash-vision-exp",
}
MODES = {"minimal": "dsh_minimal", "min": "dsh_minimal",
         "standard": "dsh_standard", "std": "dsh_standard", "ptc": "dsh_ptc"}


def source_family(value):
    return {"hourly_monitor": "monitor", "cache_probe": "probe"}.get(value, value)


def parse_time(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=CHINA) if parsed.tzinfo is None else parsed


def cache_rate(record):
    hit, prompt = record.get("cache_hit_tokens"), record.get("prompt_tokens")
    if (not isinstance(hit, (int, float)) or isinstance(hit, bool)
            or not isinstance(prompt, (int, float)) or isinstance(prompt, bool)
            or not math.isfinite(hit) or not math.isfinite(prompt)
            or prompt <= 0 or hit < 0 or hit > prompt):
        return None
    return hit / prompt


def normalize_record(record):
    """Expose convenient aliases without discarding the original journal fields."""
    record = dict(record)
    for destination, source in (("prompt_tokens", "cache_prompt_tokens"),
                                ("http_request_id", "request_id"), ("vec", "vector"),
                                ("error", "error_message")):
        if destination not in record:
            record[destination] = record.get(source)
    for destination, source in (("elapsed_ms", "duration_seconds"), ("ttft_ms", "ttft_seconds")):
        if destination not in record:
            value = record.get(source)
            record[destination] = value * 1000 if isinstance(value, (int, float)) else None
    return record


def group_key(record):
    return (source_family(record.get("source")), record.get("run_id"),
            record.get("model"), record.get("request_kind"))


def in_scope(record, args):
    if args.source is not None and source_family(record.get("source")) != source_family(args.source):
        return False
    for name, field in (("model", "model"), ("mode", "request_kind"), ("run_id", "run_id")):
        value = getattr(args, name, None)
        if value is not None and record.get(field) != value:
            return False
    instant = record.get("started_at") or record.get("round_time")
    try:
        instant = parse_time(instant)
    except (ValueError, TypeError):
        instant = None
    if args.since is not None and (instant is None or instant < args.since):
        return False
    if args.until is not None and (instant is None or instant >= args.until):
        return False
    return True


def matches(record, args):
    if args.attempt_id and record.get("attempt_id") != args.attempt_id:
        return False
    for field in ("session_id", "response_id", "http_request_id", "request_sha256"):
        if getattr(args, field, None) and record.get(field) != getattr(args, field):
            return False
    if args.status and record.get("status") not in args.status:
        return False
    if args.signature is not None and record.get("signature_id") != args.signature:
        return False
    if args.new_signature and record.get("signature_is_new") is not True:
        return False
    if args.fingerprint and args.fingerprint not in {
            record.get("fingerprint"), *(record.get("fingerprints") or [])}:
        return False
    rate = cache_rate(record)
    if args.cache_miss and (rate is None or rate >= args.miss_threshold):
        return False
    if args.zero_cache and (rate is None or record.get("cache_hit_tokens") != 0):
        return False
    if args.unknown:
        unknown = {
            "fingerprint": not record.get("fingerprint"),
            "usage": rate is None,
            "signature": record.get("signature_id") is None,
        }
        if not all(unknown[name] for name in args.unknown):
            return False
    return True


def _has_audit_reference(record):
    try:
        if int(record.get("schema_version", 0)) >= 2:
            return True
    except (TypeError, ValueError):
        pass
    return any(record.get(key) for key in (
        "request_audit", "request_audit_ref", "request_audit_db", "audit_db",
        "audit_run_id", "attempt_id", "attempt_ids", "request_attempt_ids",
    ))


def _issue(coverage, message):
    coverage["issue_count"] += 1
    if len(coverage["issues"]) < 20:
        coverage["issues"].append(message)


def _jsonl(path, coverage):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not an object")
            except (ValueError, TypeError) as error:
                _issue(coverage, f"{path.name}:{line_number}: {error}")
                continue
            yield line_number, row


def _track_from_filename(path):
    name = path.stem.removeprefix("cluster_history_")
    short, separator, mode = name.partition("_dsh_")
    return MODELS.get(short, short), "dsh_" + mode if separator else "raw"


def _trusted_triples(row, requests):
    """Old zip-derived pairs are trusted only after independent reconciliation."""
    n = row.get("n")
    if not isinstance(n, int) or n != len(requests):
        return False
    if not all(isinstance(item, (list, tuple)) and len(item) == 3
               and isinstance(item[0], int) and not isinstance(item[0], bool)
               and item[0] >= 0 for item in requests):
        return False
    try:
        declared = Counter({int(key): int(count) for key, count in row["counts"].items()})
        observed = Counter(item[0] for item in requests)
        if sum(declared.values()) != n or observed != declared:
            return False
        if any(cache_rate({"cache_hit_tokens": item[-2], "prompt_tokens": item[-1]})
               is None for item in requests):
            return False
        return (sum(item[-2] for item in requests) == row["cache"]["hit"]
                and sum(item[-1] for item in requests) == row["cache"]["prompt"])
    except (KeyError, TypeError, ValueError):
        return False


def new_legacy_coverage():
    return {
        "enabled": False, "rounds": 0, "aggregated_valid_samples": 0,
        "represented_requests": 0, "unrepresented_valid_samples": 0,
        "aggregate_only_rounds": 0, "untrusted_signature_rounds": 0,
        "skipped_audited_rounds": 0, "probe_records": 0,
        "invalid_and_error_attempts": None, "issue_count": 0, "issues": [],
        "limitations": [
            "Legacy hourly fingerprints are round majorities; request fingerprints remain null.",
            "Legacy times are round start times, not request timestamps.",
            "Legacy retries, invalid/error attempts, full responses and vectors were not retained.",
            "Legacy probe fingerprints are 16-character prefixes, not full fingerprints.",
        ],
    }


def iter_legacy(data_dir, args, coverage):
    """Yield only actual preserved request fragments; do not expand aggregates."""
    coverage["enabled"] = True
    for path in sorted(Path(data_dir).glob("cluster_history_*.jsonl")):
        inferred_model, inferred_kind = _track_from_filename(path)
        for line, row in _jsonl(path, coverage):
            base = {
                "source": "hourly_monitor", "run_id": f"legacy:{path.name}:{line}",
                "model": row.get("model", inferred_model),
                "request_kind": row.get("request_kind", inferred_kind),
                "round_time": row.get("time"), "started_at": None, "completed_at": None,
                "round_fingerprint": row.get("fingerprint"), "fingerprint": None,
                "fingerprints": [], "signature_is_new": None, "vec": None,
                "status": "valid", "usage": None, "session_id": None,
                "response_id": None, "http_request_id": None, "elapsed_ms": None,
                "ttft_ms": None, "request_sha256": None, "attempt_number": None,
                "provenance": "legacy_hourly_request_fragment",
                "legacy_file": str(path.resolve()), "legacy_line": line,
                "request_timestamp_known": False,
            }
            if not in_scope(base, args):
                continue
            if _has_audit_reference(row):
                coverage["skipped_audited_rounds"] += 1
                continue
            coverage["rounds"] += 1
            n = row.get("n") if isinstance(row.get("n"), int) else 0
            coverage["aggregated_valid_samples"] += n
            cache = row.get("cache") or {}
            requests = cache.get("reqs") or []
            if not isinstance(requests, list):
                _issue(coverage, f"{path.name}:{line}: cache.reqs is not a list")
                requests = []
            if not requests:
                coverage["aggregate_only_rounds"] += 1
            trusted = _trusted_triples(row, requests) if requests else False
            if requests and not trusted:
                coverage["untrusted_signature_rounds"] += 1
            represented = 0
            for number, item in enumerate(requests, 1):
                if not isinstance(item, (list, tuple)) or len(item) not in (2, 3):
                    _issue(coverage, f"{path.name}:{line}: malformed request fragment {number}")
                    continue
                record = dict(base, attempt_id=f"{base['run_id']}:{number}",
                              sample_id=None, legacy_sample_index=number,
                              cache_hit_tokens=item[-2], prompt_tokens=item[-1],
                              signature_id=item[0] if trusted else None,
                              signature_link_verified=trusted)
                if len(item) == 3:
                    record["legacy_reported_signature_id"] = item[0]
                if trusted:
                    new_states = row.get("new_states")
                    new_in_round = item[0] in new_states if isinstance(new_states, list) else None
                    record["signature_new_in_round"] = new_in_round
                    # Match the journal's round-baseline meaning of "new".
                    # Legacy records cannot establish the first registering attempt.
                    record["signature_is_new"] = new_in_round
                    record["signature_first_observation"] = None
                represented += 1
                coverage["represented_requests"] += 1
                yield record
            coverage["unrepresented_valid_samples"] += max(0, n - represented)

    path = Path(data_dir) / "cache_probe_history.jsonl"
    if not path.exists():
        return
    for line, row in _jsonl(path, coverage):
        reported_sig = row.get("sig")
        record = {
            "source": "cache_probe", "run_id": f"legacy:{path.name}:{line}",
            "attempt_id": f"legacy:{path.name}:{line}:1", "sample_id": None,
            "attempt_number": None, "model": row.get("model"),
            "request_kind": row.get("request_kind", "dsh_standard"),
            "status": "valid", "round_time": row.get("time"),
            "started_at": None, "completed_at": None, "request_timestamp_known": False,
            "fingerprint": None, "fingerprints": [], "fingerprint_prefix": row.get("fp") or None,
            "signature_id": reported_sig if isinstance(reported_sig, int) and reported_sig >= 0 else None,
            "legacy_reported_signature_id": reported_sig,
            "signature_unmatched": reported_sig == -1, "signature_is_new": None,
            "cache_hit_tokens": row.get("hit"), "prompt_tokens": row.get("prompt"),
            "usage": None, "vec": None, "session_id": None, "response_id": None,
            "http_request_id": None, "request_sha256": None, "elapsed_ms": None, "ttft_ms": None,
            "provenance": "legacy_probe_request_fragment",
            "legacy_file": str(path.resolve()), "legacy_line": line,
        }
        if in_scope(record, args):
            if _has_audit_reference(row):
                coverage["skipped_audited_rounds"] += 1
                continue
            coverage["probe_records"] += 1
            coverage["represented_requests"] += 1
            yield record


class Summary:
    def __init__(self, threshold):
        self.threshold = threshold
        self.total = 0
        self.statuses = Counter()
        self.sources = Counter()
        self.unknowns = Counter()
        self.fingerprints = Counter()
        self.fp_groups = defaultdict(Counter)
        self.group_sizes = Counter()
        self.cache_observed = self.cache_misses = self.zero_cache = self.new_signatures = 0
        self.miss_new = self.miss_old = self.miss_unknown = 0
        self.hit_tokens = self.prompt_tokens = self.multi_fp = 0

    def add(self, record):
        self.total += 1
        self.statuses[record.get("status") or "unknown"] += 1
        self.sources[record.get("source") or "unknown"] += 1
        key = group_key(record)
        self.group_sizes[key] += 1
        fp = record.get("fingerprint")
        if fp:
            self.fingerprints[fp] += 1
            self.fp_groups[key][fp] += 1
        else:
            self.unknowns["fingerprint"] += 1
        if len(set(record.get("fingerprints") or [])) > 1:
            self.multi_fp += 1
        for field in ("signature_id", "signature_is_new", "started_at", "request_sha256",
                      "response_id", "http_request_id", "usage", "vec"):
            if record.get(field) is None:
                self.unknowns[field] += 1
        new = record.get("signature_is_new")
        self.new_signatures += new is True
        rate = cache_rate(record)
        if rate is None:
            self.unknowns["cache_usage"] += 1
            return
        self.cache_observed += 1
        self.hit_tokens += record["cache_hit_tokens"]
        self.prompt_tokens += record["prompt_tokens"]
        self.zero_cache += record["cache_hit_tokens"] == 0
        if rate < self.threshold:
            self.cache_misses += 1
            if new is True:
                self.miss_new += 1
            elif new is False:
                self.miss_old += 1
            else:
                self.miss_unknown += 1

    def variation_groups(self):
        groups = []
        for key, counts in sorted(self.fp_groups.items(), key=lambda item: str(item[0])):
            if len(counts) < 2:
                continue
            maximum = max(counts.values())
            modal = [fp for fp, count in counts.items() if count == maximum]
            minority = {fp: count for fp, count in counts.items() if count < maximum}
            groups.append(dict(zip(("source", "run_id", "model", "request_kind"), key),
                               fingerprints=dict(counts), modal_fingerprints=modal,
                               minority_fingerprints=minority,
                               missing_fingerprint=self.group_sizes[key] - sum(counts.values())))
        return groups

    def as_dict(self):
        return {
            "attempts": self.total, "statuses": dict(self.statuses), "sources": dict(self.sources),
            "unknowns": dict(self.unknowns), "fingerprints": dict(self.fingerprints),
            "fingerprint_variations": self.variation_groups(),
            "inconsistent_fingerprint_within_response": self.multi_fp,
            "cache_usage_known": self.cache_observed, "cache_misses": self.cache_misses,
            "zero_cache": self.zero_cache, "new_signature_attempts": self.new_signatures,
            "cache_miss_signature": {"new": self.miss_new, "not_new": self.miss_old,
                                     "unknown": self.miss_unknown},
            "cache_hit_tokens": self.hit_tokens, "prompt_tokens": self.prompt_tokens,
            "cache_hit_rate": self.hit_tokens / self.prompt_tokens if self.prompt_tokens else None,
        }


def analyze_records(records, args):
    """Stream the full scope; --limit limits displayed details, never statistics."""
    scope, selected = Summary(args.miss_threshold), Summary(args.miss_threshold)
    retained = []
    for record in records:
        record = normalize_record(record)
        if not in_scope(record, args):
            continue
        scope.add(record)
        if matches(record, args):
            selected.add(record)
            if args.limit == 0 or len(retained) < args.limit:
                retained.append(dict(record, cache_hit_rate=cache_rate(record)))
    for record in retained:
        counts = scope.fp_groups[group_key(record)]
        fp = record.get("fingerprint")
        record["minority_fingerprint_in_scope"] = (
            counts[fp] < max(counts.values()) if fp and counts else None
        )
        record["fingerprint_variation_in_scope"] = len(counts) > 1
    return {"scope_summary": scope.as_dict(), "selected_summary": selected.as_dict(),
            "records": retained, "records_omitted_by_limit": selected.total - len(retained)}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--db", type=Path, help="default: DATA_DIR/request_audit.sqlite3; opened read-only")
    parser.add_argument("--include-legacy", action="store_true", help="also read old JSONL request fragments")
    parser.add_argument("--legacy-only", action="store_true", help="read only old JSONL fragments")
    parser.add_argument("--since", type=parse_time)
    parser.add_argument("--until", type=parse_time, help="exclusive upper bound; naive values mean +08:00")
    parser.add_argument("--model", help="full model ID or pro/flash/vision_exp")
    parser.add_argument("--mode", "--request-kind", dest="mode", help="raw/minimal/standard/ptc or full request_kind")
    parser.add_argument("--source", choices=("monitor", "probe", "hourly_monitor", "cache_probe"),
                        help="monitor/probe; hourly_monitor/cache_probe are accepted aliases")
    parser.add_argument("--run-id")
    parser.add_argument("--attempt-id", "--id", dest="attempt_id")
    parser.add_argument("--session-id")
    parser.add_argument("--response-id")
    parser.add_argument("--http-request-id")
    parser.add_argument("--request-sha256")
    parser.add_argument("--status", action="append", choices=("started", "valid", "invalid", "error"))
    parser.add_argument("--signature", type=int, help="signature ID is local to model + mode; filter both when needed")
    parser.add_argument("--new-signature", action="store_true", help="signatures unseen in that run's baseline")
    parser.add_argument("--fingerprint", help="exact, full per-request fingerprint (not a round majority/prefix)")
    parser.add_argument("--unknown", action="append", choices=("fingerprint", "usage", "signature"))
    parser.add_argument("--cache-miss", action="store_true", help="known cache rate below --miss-threshold")
    parser.add_argument("--zero-cache", action="store_true", help="known positive prompt_tokens and zero hit tokens")
    parser.add_argument("--miss-threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=50, help="detail records to display; 0 = all; statistics never limited")
    parser.add_argument("--json", action="store_true", help="full records and structured summary")
    parser.add_argument("--templates", action="store_true", help="include deduplicated request templates in JSON")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if not 0 <= args.miss_threshold <= 1:
        parser.error("--miss-threshold must be between 0 and 1")
    if args.since and args.until and args.since > args.until:
        parser.error("--since must not be after --until")
    args.model = MODELS.get(args.model, args.model)
    args.mode = MODES.get(args.mode, args.mode)
    return args


def analyze(args):
    db = args.db or args.data_dir / "request_audit.sqlite3"
    warnings = []
    coverage = new_legacy_coverage()
    store = None
    if db.exists() and not args.legacy_only:
        from request_store import RequestStore
        store = RequestStore(db)
    elif not args.legacy_only:
        warnings.append("Request journal does not exist; falling back to incomplete legacy histories.")

    def records():
        if store is not None:
            # The store normalizes offsets and uses the same exclusive upper bound.
            # Filter source aliases after reading, so transitional journals with
            # either spelling remain discoverable and their raw source is retained.
            yield from store.iter_attempts(run_id=args.run_id,
                                           model=args.model, request_kind=args.mode,
                                           since=args.since.isoformat() if args.since else None,
                                           until=args.until.isoformat() if args.until else None)
        if args.include_legacy or args.legacy_only or store is None:
            yield from iter_legacy(args.data_dir, args, coverage)

    report = analyze_records(records(), args)
    report.update(database=str(db.resolve()), timezone="Asia/Shanghai", warnings=warnings,
                  legacy_coverage=coverage)
    if coverage["enabled"]:
        warnings.append("Legacy records are fragments, not complete attempts. Unknowns cannot be reconstructed.")
    if coverage["skipped_audited_rounds"] and store is None:
        warnings.append("Audited v2 histories were skipped; their request journal is required for request details.")
    if args.templates:
        report["templates"] = {
            sha: store.get_template(sha) if store else None
            for sha in sorted({record["request_sha256"] for record in report["records"]
                               if record.get("request_sha256")})
        }
    return report


def format_human(report):
    scope, selected = report["scope_summary"], report["selected_summary"]
    lines = [
        "逐请求分析（Asia/Shanghai；缓存阈值按每条请求判断）",
        f"范围内保存的请求/片段: {scope['attempts']}；筛选匹配: {selected['attempts']}",
        f"范围内状态: {json.dumps(scope['statuses'], ensure_ascii=False)}",
        f"范围内缓存: 已知 {scope['cache_usage_known']}，未知 {scope['unknowns'].get('cache_usage', 0)}，"
        f"低命中 {scope['cache_misses']}，零命中 {scope['zero_cache']}",
        f"范围内低命中对应新 signature: {scope['cache_miss_signature']['new']}；"
        f"非新: {scope['cache_miss_signature']['not_new']}；未知: {scope['cache_miss_signature']['unknown']}",
        "未知字段计数: " + json.dumps(scope["unknowns"], ensure_ascii=False),
    ]
    variations = scope["fingerprint_variations"]
    lines.append(f"轮内 fingerprint 多值组: {len(variations)}；"
                 f"同一响应内多 fingerprint: {scope['inconsistent_fingerprint_within_response']}")
    for item in variations:
        lines.append(f"  {item['source']} {item['run_id']} {item['model']}/{item['request_kind']}: "
                     f"{item['fingerprints']}；少数值={item['minority_fingerprints']}；"
                     f"未知={item['missing_fingerprint']}")
    for warning in report["warnings"]:
        lines.append("提示: " + warning)
    legacy = report["legacy_coverage"]
    if legacy["enabled"]:
        lines.append(f"旧历史: {legacy['rounds']} 轮，{legacy['represented_requests']} 条片段，"
                     f"另有 {legacy['unrepresented_valid_samples']} 个聚合有效样本无单请求记录；"
                     f"{legacy['untrusted_signature_rounds']} 轮 signature 对应关系不可验证。")
        lines.append("旧记录时间是轮次时间；round_fingerprint 是轮次众数；重试/无效/错误请求数量未知。")
        for issue in legacy["issues"]:
            lines.append("旧记录问题: " + issue)
    lines.append("")
    for record in report["records"]:
        instant = record.get("started_at") or f"轮次 {record.get('round_time')}（请求时间未知）"
        rate = record["cache_hit_rate"]
        rate_text = f"{rate:.4%}" if rate is not None else "未知"
        sig = record.get("signature_id")
        new = {True: "是", False: "否", None: "未知"}.get(record.get("signature_is_new"), "未知")
        fp = record.get("fingerprint") or "未知"
        lines.append(f"{instant}  {record.get('model')}/{record.get('request_kind')}  {record.get('status')}")
        lines.append(f"  id={record['attempt_id']}  signature={sig if sig is not None else '未知'} "
                     f"new={new}  cache={record.get('cache_hit_tokens')}/{record.get('prompt_tokens')} ({rate_text})")
        lines.append(f"  fp={fp}  少数fp={record.get('minority_fingerprint_in_scope')} "
                     f"response_id={record.get('response_id')}  http_request_id={record.get('http_request_id')}")
        if record.get("round_fingerprint"):
            lines.append(f"  round_fingerprint={record['round_fingerprint']}（不能归属到本请求）")
        if record.get("fingerprint_prefix"):
            lines.append(f"  fingerprint_prefix={record['fingerprint_prefix']}（旧探针截断值）")
        if record.get("invalid_reason") or record.get("error"):
            lines.append(f"  reason={record.get('invalid_reason') or record.get('error')}")
    if report["records_omitted_by_limit"]:
        lines.append(f"另有 {report['records_omitted_by_limit']} 条详情未展示；使用 --limit 0 查看全部。")
    return "\n".join(lines)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    report = analyze(args)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_human(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

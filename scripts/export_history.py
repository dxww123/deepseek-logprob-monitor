"""Export research measurements from a legacy monitor directory as public data."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import zlib

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FINGERPRINT = re.compile(
    r"(?:fp_)?[0-9a-f]{8,64}|fp_(?:[0-9a-f]{8,32}|(?:[0-9a-f]{5}|v4pro)_[0-9]{8})"
    r"_prod[0-9]{4}_fp[0-9]+_kvcache_[0-9]{8}", re.IGNORECASE
)
MODELS = {"deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp",
          "deepseek-chat", "deepseek-reasoner", "deepseek-flash"}
KINDS = {"raw", "dsh_minimal", "dsh_standard", "dsh_ptc"}
STATUS = {"started", "valid", "invalid", "error"}
SIGNATURE_STATUS = {"classified", "matched", "unmatched", "unmatched_at_run_start",
                    "state_unavailable", "invalid_sample", "request_error", "unclassified"}
EXPERIMENTS = (
    "deepseek-flash_logprob_raw", "deepseek-v4-pro_logprob_raw", "tmp_100_raw",
    "tmp_500_raw", "tmp_500_raw_flash", "tmp_1000_flash", "tmp_1000_flash_0825",
    "tmp_1000_pro_0825", "tmp_1000_track18", "tmp_vision_probe_50",
)
ATTEMPTS_PER_FILE = 200_000


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def fingerprint(value):
    if value == "":
        return value
    if isinstance(value, str) and FINGERPRINT.fullmatch(value):
        return value
    return None


def timestamp(value, *, utc=False):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    if utc and stamp.tzinfo is not None:
        return stamp.astimezone(timezone.utc).isoformat()
    return stamp.isoformat(sep=" ")


def vector(value):
    if isinstance(value, list) and len(value) == 26 and all(number(x) is not None for x in value):
        return value
    return None


def measurement_fields(row, fields):
    return {k: number(row[k]) for k in fields if k in row}


def bool_fields(row, fields):
    return {k: row[k] if type(row[k]) is bool else None for k in fields if k in row}


def enum_fields(row, fields):
    return {k: row[k] if isinstance(row[k], str) and row[k] in allowed else None
            for k, allowed in fields.items() if k in row}


def numeric_map(value, accept_key):
    return {key: val for key, val in value.items()
            if accept_key(key) and number(val) is not None}


def digit_key(key):
    return key.isascii() and key.isdecimal()


def letter_key(key):
    return len(key) == 1 and key in LETTERS


def common_fields(row, rounds):
    public = enum_fields(row, {"model": MODELS, "request_kind": KINDS, "source": {"monitor", "probe"}})
    for key in ("time", "started_at", "completed_at"):
        if key in row:
            public[key] = timestamp(row[key], utc=key != "time")
    run = row.get("run_id")
    if isinstance(run, str) and run:
        public["round_id"] = rounds.setdefault(run, len(rounds) + 1)
    return public


def cluster(row, rounds):
    public = {
        **common_fields(row, rounds),
        **measurement_fields(row, ("schema_version", "n", "main_share", "main_idx")),
        "fingerprint": fingerprint(row.get("fingerprint")),
        "counts": numeric_map(row["counts"], digit_key),
        "new_states": [i for i in row.get("new_states", []) if type(i) is int],
    }
    for key in ("fingerprint_counts", "all_attempt_fingerprint_counts", "attempt_status_counts"):
        if key in row:
            accepts = STATUS.__contains__ if key == "attempt_status_counts" else fingerprint
            public[key] = numeric_map(row[key], accepts)
    if isinstance(row.get("cache"), dict):
        cache = row["cache"]
        public["cache"] = measurement_fields(cache, ("hit", "prompt", "rate"))
        if "reqs" in cache:
            public["cache"]["reqs"] = [[number(i) for i in item]
                                       for item in cache["reqs"] if isinstance(item, list) and len(item) in (2, 3)]
    return public


def attempt(row, rounds):
    public = {
        **common_fields(row, rounds),
        **enum_fields(row, {"status": STATUS, "signature_status": SIGNATURE_STATUS,
                            "ttft_kind": {"first_content", "first_event", "unavailable",
                                          "first_content_token", "first_content_sse_observed",
                                          "not_observable_non_streaming"}}),
        **measurement_fields(row, ("signature_id", "attempt_number", "sample_attempt",
                                   "cache_hit_tokens", "cache_prompt_tokens", "cache_rate",
                                   "http_status", "duration_seconds", "ttft_seconds",
                                   "first_event_seconds", "headers_seconds")),
        **bool_fields(row, ("signature_is_new", "signature_first_observation",
                            "saw_tool_call", "retryable")),
    }
    if "fingerprint" in row:
        public["fingerprint"] = fingerprint(row["fingerprint"])
    if "fingerprints" in row:
        public["fingerprints"] = [fp for fp in row["fingerprints"] if fingerprint(fp)]
    if "vector" in row:
        public["vector"] = vector(row["vector"])
    if isinstance(row.get("usage"), dict):
        public["usage"] = measurement_fields(
            row["usage"], ("prompt_tokens", "completion_tokens", "total_tokens",
                           "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"))
    logprobs = row.get("logprobs")
    if (isinstance(logprobs, list) and logprobs and isinstance(logprobs[0], dict)
            and not row.get("saw_tool_call")):
        first = logprobs[0]
        top = first.get("top_logprobs")
        if isinstance(top, list):
            public["letter_logprobs"] = {
                item["token"]: item["logprob"] for item in top
                if isinstance(item, dict) and isinstance(item.get("token"), str)
                and letter_key(item["token"]) and number(item.get("logprob")) is not None
            }
        if isinstance(first.get("token"), str) and letter_key(first["token"]):
            public["first_letter"] = first["token"]
            public["first_letter_logprob"] = number(first.get("logprob"))
    return public


def probe(row, rounds):
    return {
        **attempt(row, rounds),
        **measurement_fields(row, ("sig", "hit", "prompt", "rate", "streak", "previous_streak",
                                   "elapsed_ms", "ttft_ms")),
        **bool_fields(row, ("miss", "cold")),
        **enum_fields(row, {"notify": {"first", "repeat", "recover"}}),
        "fp": fingerprint(row.get("fp")),
    }


def legacy(row, rounds):
    public = {
        **common_fields(row, rounds),
        **measurement_fields(row, ("count", "invalid", "max_delta")),
        **enum_fields(row, {"event": {"baseline"}}),
    }
    if "fingerprint" in row:
        public["fingerprint"] = fingerprint(row["fingerprint"])
    for key in ("counts", "probs"):
        if isinstance(row.get(key), dict):
            public[key] = numeric_map(row[key], lambda key: len(key) == 1 and key.isascii() and key.isalpha())
    if "changed" in row:
        if type(row["changed"]) is bool:
            public["changed"] = row["changed"]
        elif isinstance(row["changed"], dict):
            public["changed"] = numeric_map(row["changed"], letter_key)
    return public


def experiment(row):
    public = {}
    if "vec" in row:
        public["vec"] = vector(row["vec"])
    if "fp" in row:
        public["fp"] = fingerprint(row["fp"])
    if isinstance(row.get("probs"), dict):
        public["probs"] = numeric_map(row["probs"], letter_key)
    if isinstance(row.get("top1"), str) and letter_key(row["top1"]):
        public["top1"] = row["top1"]
    return public


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def dump(row):
    return json.dumps(row, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def describe(path, root, count, **facts):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"file": path.relative_to(root).as_posix(), "records": count,
            "sha256": digest, "bytes": path.stat().st_size, **facts}


def write_jsonl(path, root, records):
    count = 0
    first = last = None
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                               mtime=0, compresslevel=3) as file:
        for row in records:
            file.write((dump(row) + "\n").encode("ascii"))
            count += 1
            stamp = row.get("time") or row.get("started_at")
            if stamp:
                first = min(first, stamp) if first else stamp
                last = max(last, stamp) if last else stamp
    return describe(path, root, count, first=first, last=last)


def write_json(path, root, data, count):
    path.write_text(dump(data) + "\n", encoding="ascii")
    return describe(path, root, count)


def export_tracks(source, root, category, rounds):
    files = []
    for path in sorted(source.glob("cluster_history_*.jsonl")):
        files.append(write_jsonl(root / category / (path.name + ".gz"), root,
                                 (cluster(row, rounds) for row in read_jsonl(path))))
    for path in sorted(source.glob("known_states_*.json")):
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        states = [{"vec": vector(item["vec"]), "first_seen": timestamp(item.get("first_seen")),
                   "seen": number(item.get("seen"))} for item in raw["states"]]
        if any(item["vec"] is None for item in states):
            raise ValueError(f"Invalid probability vector in {path.name}")
        data = {"states": states, "total_seen": number(raw.get("total_seen"))}
        files.append(write_json(root / category / path.name, root, data, len(states)))
    return files


def export_attempts(db, root, rounds):
    stats = Counter()
    files = []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        if connection.execute("PRAGMA application_id").fetchone() != (0x44534D31,):
            raise ValueError("Unexpected audit database schema")
        expected = connection.execute("SELECT COUNT(*) FROM request_attempts").fetchone()[0]
        rows = connection.execute("SELECT document FROM request_attempts ORDER BY rowid")
        for index, first_row in enumerate(iter(rows.fetchone, None), 1):
            def records():
                batch = [first_row]
                remaining = ATTEMPTS_PER_FILE - 1
                while batch:
                    for (blob,) in batch:
                        record = json.loads(zlib.decompress(blob))
                        stats[record["status"]] += 1
                        yield attempt(record, rounds)
                    batch = rows.fetchmany(min(1000, remaining)) if remaining else []
                    remaining -= len(batch)
            path = root / "requests" / f"attempts-{index:03d}.jsonl.gz"
            metadata = write_jsonl(path, root, records())
            files.append(metadata)
            print(f"{path.name}: {metadata['records']:,} rows", flush=True)
        if sum(stats.values()) != expected:
            raise RuntimeError(f"Expected {expected} audit rows, exported {sum(stats.values())}")
    return files, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="legacy data directory")
    parser.add_argument("output", type=Path, help="new public dataset directory")
    args = parser.parse_args()
    source, root = args.source.resolve(), args.output.resolve()
    if root == source or source in root.parents:
        parser.error("output must be outside the source directory")
    required = ("history.jsonl", "logprob_history.jsonl", "cache_probe_history.jsonl",
                "request_audit.sqlite3")
    for name in required:
        if not (source / name).is_file():
            parser.error(f"missing source file {name}")
    root.mkdir(parents=True, exist_ok=False)
    for category in ("tracks", "pre-split", "legacy", "experiments", "requests"):
        (root / category).mkdir()
    rounds = {}
    files = export_tracks(source, root, "tracks", rounds)
    for backup in sorted(source.glob("backup_pre_state_split_*")):
        files.extend(export_tracks(backup, root, "pre-split", rounds))
    for name, transform, category in (("cache_probe_history", probe, "tracks"),
                                      ("logprob_history", legacy, "legacy"),
                                      ("history", legacy, "legacy")):
        files.append(write_jsonl(root / category / f"{name}.jsonl.gz", root,
                                 (transform(row, rounds) for row in read_jsonl(source / (name + ".jsonl")))))
    for name in EXPERIMENTS:
        path = source / (name + ".json")
        if path.is_file():
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
            files.append(write_jsonl(root / "experiments" / f"{name}.jsonl.gz", root,
                                     (experiment(row) for row in rows)))
    variants = source / "tmp_userid_test_result.json"
    if variants.is_file():
        groups = json.loads(variants.read_text(encoding="utf-8-sig"))["groups"]
        for key, label in (("A_noid", "no-id"), ("B_uid1", "variant-b"), ("C_uid2", "variant-c")):
            files.append(write_jsonl(root / "experiments" / f"identity-probe-{label}.jsonl.gz",
                                     root, ({"vec": vector(row)} for row in groups[key])))
    audit_files, status = export_attempts(source / "request_audit.sqlite3", root, rounds)
    files.extend(audit_files)
    (root / "manifest.json").write_text(json.dumps({"audit_status_counts": status, "files": files},
                                                    indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


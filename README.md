# DeepSeek Logprob Monitor

Track changes in the first-token distribution returned by the DeepSeek API. The monitor repeatedly requests one uppercase letter, groups A–Z probability vectors into exact signatures, and prints fingerprint, signature, and cache alerts to the console.

## Run locally

Python 3.11+ is required. Install the dependencies and set `DEEPSEEK_API_KEY` through your environment or secret manager.

```sh
python -m pip install -r requirements.txt
python scripts/hourly_monitor.py --preflight-only
python scripts/hourly_monitor.py --model deepseek-v4-flash --mode raw --samples 10
```

Each invocation runs one round. The default covers `deepseek-v4-pro` and `deepseek-v4-flash` across `raw`, `dsh_minimal`, `dsh_standard`, and `dsh_ptc`, with 100 valid samples per track. Repeat `--model` or `--mode` to select multiple values. Use `--samples` and `--workers` to set sample count and concurrency. Replacement samples and retries can add API calls. Harness-mode tool schemas are sent as part of the fixed request templates. A tool call response is rejected as a sample.

Normal summaries go to stdout. Alerts and errors go to stderr as `[ALERT]` and `[ERROR]`. A detected change is a successful observation. A failed collection exits nonzero and retains request audit evidence. A model that finishes before a later failure may already have committed its history.

### Alerts

- The majority fingerprint changes or an individual request returns a fingerprint absent from the previous round.
- Three or more new signatures appear on a track with an existing baseline.
- The previous dominant signature falls from at least 30% of samples to below 2%. With `--watch-pro-raw-zero`, Pro uses its historical rules and alerts when raw signature #0 goes from present to absent. This flag is intended for a baseline whose #0 is the signature of interest.
- A recent cache baseline of at least 50% falls below 5% for the round, or any request falls below 50%. The baseline expires after six hours.

`python scripts/cache_probe.py` runs a separate cache check using Harness Standard on both models. It reports a first miss, repeat misses at most every 30 minutes per model, and recovery. A gap over two hours starts a fresh baseline. Missing usage is recorded as unknown.

### Local state and charts

Both collectors use `runtime/` by default and accept `--data-dir` for another location. State, histories, and the local SQLite request journal are written there. Use `python scripts/analyze_requests.py --help` to inspect the journal. Runtime audit records contain request metadata and response details. The bundled public dataset was exported separately with a field allowlist.

```sh
python -m pip install matplotlib
python scripts/hourly_monitor.py --plot-only --data-dir data/tracks --window-hours 168
```

That command reads the bundled history offline and writes `runtime/timeline_states.png`. Use `--output` to choose another file or `--plot` to render after a live round.

See the reusable instructions in [SKILL.md](SKILL.md) and the archived measurements in [data/README.md](data/README.md). The Harness templates are pinned to commit `0a53fb55bea101816fa226bb964ae2bed71c343b` and carry their upstream MIT notices. [DeepSeek Harness source](https://github.com/deepseek-ai/deepseek-harness/tree/0a53fb55bea101816fa226bb964ae2bed71c343b)

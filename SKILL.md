---
name: deepseek-logprob-monitor
description: Monitor changes in DeepSeek first-token A–Z logprobs, backend fingerprints, signature shares, or prompt-cache behavior. Use to run a sampling round, investigate a console alert, or replay the bundled historical observations.
---

# DeepSeek logprob monitor

Run the commands from this skill's root directory. Use Python 3.11 or newer and install the Python packages in `requirements.txt`. Add Matplotlib to render timelines. The only credential for live requests is `DEEPSEEK_API_KEY` in the environment.

- Validate the pinned DeepSeek Harness request templates offline with `python scripts/hourly_monitor.py --preflight-only`.
- Sample one selected model and request mode with `python scripts/hourly_monitor.py --model deepseek-v4-flash --mode raw --samples 10`. Use the requested model, mode, and budget. The default round collects 800 valid samples across both models and all four modes. Retries and replacement samples can add API calls.
- Read `[ALERT]` lines on stderr for fingerprint changes, new signatures, dominant-signature drops, and cache anomalies. `[ERROR]` and a nonzero exit report an incomplete or failed run. Check the track history and local request journal before interpreting an alert.
- Use `python scripts/hourly_monitor.py --plot-only --data-dir data/tracks` to render the archived timeline offline. For the archive schema, timestamp conventions, and coverage, read [data/README.md](data/README.md).
- Use `python scripts/analyze_requests.py --help` to query the local runtime journal. Use `python scripts/cache_probe.py` for one Harness Standard sample per model with a separate cache baseline.

The first content token must be a single uppercase ASCII letter. The monitor converts the returned top logprobs to a 26-element probability vector in A–Z order and matches vectors by exact equality. Zero represents a letter outside the returned top list. Signature IDs belong to one model and request mode. Use a separate runtime directory when changing the prompt or request template. A fingerprint or signature change is evidence of changed API behavior. Attribution to routing, deployment, or weights requires corroboration.

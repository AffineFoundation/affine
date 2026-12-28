"""Prometheus /metrics scraper and aggregator for vLLM OpenAI servers.

Records KV cache utilization, running requests, waiting requests, preemptions,
and generation token counters so we can safely push concurrency past 384 toward
full KV saturation without preemptions.
"""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class ServerMetricsSample:
    """Single point-in-time scrape from one vLLM server's ``/metrics``."""

    ts: float
    gpu_id: int
    kv_cache_usage: float       # 0.0 .. 1.0
    requests_running: float
    requests_waiting: float
    preemptions_total: float
    generation_tokens_total: float
    prefix_cache_hit_rate: float = 0.0
    prefix_cache_hits: float = 0.0
    prefix_cache_queries: float = 0.0


def parse_prometheus_metrics(text: str, *, gpu_id: int, ts: float | None = None) -> ServerMetricsSample:
    """Parse key vLLM Prometheus metrics from plain-text exposition format.

    Supports both vLLM v0 (``vllm:gpu_cache_usage_perc``) and vLLM v1
    (``vllm:kv_cache_usage_perc``) metric names, plus prefix-cache hit rate/counters.
    """
    kv_usage = 0.0
    running = 0.0
    waiting = 0.0
    preemptions = 0.0
    gen_tokens = 0.0
    prefix_hit_rate = 0.0
    prefix_hits = 0.0
    prefix_queries = 0.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Format: metric_name{labels} value [timestamp]
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        try:
            value = float(parts[1])
        except ValueError:
            continue

        if name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
            kv_usage = max(kv_usage, value)
        elif name == "vllm:num_requests_running":
            running += value
        elif name == "vllm:num_requests_waiting":
            waiting += value
        elif name in ("vllm:num_preemptions_total", "vllm:num_preemptions"):
            preemptions += value
        elif name in ("vllm:generation_tokens_total", "vllm:generation_tokens"):
            gen_tokens += value
        elif name in ("vllm:prefix_cache_hit_rate", "vllm:gpu_prefix_cache_hit_rate"):
            prefix_hit_rate = max(prefix_hit_rate, value)
        elif name in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"):
            prefix_hits += value
        elif name in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"):
            prefix_queries += value

    if prefix_hit_rate == 0.0 and prefix_queries > 0.0:
        prefix_hit_rate = prefix_hits / prefix_queries

    return ServerMetricsSample(
        ts=time.time() if ts is None else ts,
        gpu_id=gpu_id,
        kv_cache_usage=kv_usage,
        requests_running=running,
        requests_waiting=waiting,
        preemptions_total=preemptions,
        generation_tokens_total=gen_tokens,
        prefix_cache_hit_rate=prefix_hit_rate,
        prefix_cache_hits=prefix_hits,
        prefix_cache_queries=prefix_queries,
    )


def fetch_metrics_text(url: str, timeout_s: float = 5.0) -> str:
    req = urllib.request.Request(url.rstrip("/") + "/metrics", method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - local server
        return resp.read().decode("utf-8", errors="replace")


class MetricsPoller:
    """Background poller that scrapes ``/metrics`` across all active vLLM servers."""

    def __init__(
        self,
        server_urls: Mapping[int, str],
        *,
        interval_s: float = 5.0,
        fetcher: Callable[[str, float], str] = fetch_metrics_text,
    ) -> None:
        self._urls = dict(server_urls)
        self._interval_s = max(0.2, interval_s)
        self._fetcher = fetcher
        self._lock = threading.Lock()
        self._samples: dict[int, list[ServerMetricsSample]] = {gpu: [] for gpu in self._urls}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="vllm-metrics-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def poll_once(self) -> dict[int, ServerMetricsSample]:
        out: dict[int, ServerMetricsSample] = {}
        now = time.time()
        for gpu_id, url in self._urls.items():
            try:
                text = self._fetcher(url, 3.0)
                sample = parse_prometheus_metrics(text, gpu_id=gpu_id, ts=now)
                out[gpu_id] = sample
                with self._lock:
                    self._samples.setdefault(gpu_id, []).append(sample)
            except Exception:  # noqa: BLE001 - metrics scrape must never abort eval
                pass
        return out

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self._interval_s)

    def latest(self, gpu_id: int) -> ServerMetricsSample | None:
        with self._lock:
            rows = self._samples.get(gpu_id)
            return rows[-1] if rows else None

    def preemptions_delta(self, gpu_id: int) -> float:
        with self._lock:
            rows = self._samples.get(gpu_id, [])
            if len(rows) < 2:
                return rows[-1].preemptions_total if rows else 0.0
            return max(0.0, rows[-1].preemptions_total - rows[0].preemptions_total)

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            per_gpu: dict[str, Any] = {}
            all_kv: list[float] = []
            all_running: list[float] = []
            all_waiting: list[float] = []
            all_prefix_rates: list[float] = []
            total_preemptions = 0.0

            for gpu_id, rows in sorted(self._samples.items()):
                if not rows:
                    per_gpu[str(gpu_id)] = {
                        "samples": 0,
                        "kv_cache_peak": 0.0,
                        "kv_cache_mean": 0.0,
                        "running_peak": 0.0,
                        "running_mean": 0.0,
                        "waiting_peak": 0.0,
                        "waiting_mean": 0.0,
                        "preemptions_delta": 0.0,
                        "prefix_cache_hit_rate_mean": 0.0,
                    }
                    continue
                kvs = [r.kv_cache_usage for r in rows]
                runs = [r.requests_running for r in rows]
                waits = [r.requests_waiting for r in rows]
                preempt = max(0.0, rows[-1].preemptions_total - rows[0].preemptions_total)
                dq = max(0.0, rows[-1].prefix_cache_queries - rows[0].prefix_cache_queries)
                dh = max(0.0, rows[-1].prefix_cache_hits - rows[0].prefix_cache_hits)
                if dq > 0.0:
                    p_rate = dh / dq
                else:
                    rates = [r.prefix_cache_hit_rate for r in rows]
                    p_rate = sum(rates) / len(rates)
                all_kv.extend(kvs)
                all_running.extend(runs)
                all_waiting.extend(waits)
                all_prefix_rates.append(p_rate)
                total_preemptions += preempt
                per_gpu[str(gpu_id)] = {
                    "samples": len(rows),
                    "kv_cache_peak": max(kvs),
                    "kv_cache_mean": sum(kvs) / len(kvs),
                    "running_peak": max(runs),
                    "running_mean": sum(runs) / len(runs),
                    "waiting_peak": max(waits),
                    "waiting_mean": sum(waits) / len(waits),
                    "preemptions_delta": preempt,
                    "prefix_cache_hit_rate_mean": p_rate,
                }

        return {
            "per_gpu": per_gpu,
            "aggregate": {
                "kv_cache_peak": max(all_kv) if all_kv else 0.0,
                "kv_cache_mean": (sum(all_kv) / len(all_kv)) if all_kv else 0.0,
                "running_peak": max(all_running) if all_running else 0.0,
                "running_mean": (sum(all_running) / len(all_running)) if all_running else 0.0,
                "waiting_peak": max(all_waiting) if all_waiting else 0.0,
                "waiting_mean": (sum(all_waiting) / len(all_waiting)) if all_waiting else 0.0,
                "preemptions_total_delta": total_preemptions,
                "prefix_cache_hit_rate_mean": (
                    sum(all_prefix_rates) / len(all_prefix_rates) if all_prefix_rates else 0.0
                ),
            },
        }

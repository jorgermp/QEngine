"""Prefill (PP) and TTFT metrics of server/metrics.py. No GPU, no engine, no model files.

  python3 -m pytest -q tests/test_metrics_pp.py

- qengine_prefill_seconds_total, qengine_prefill_busy_seconds_total and qengine_prefill_rows_total are exported as counters;
- the per-request pair and the per-call pair add up;
- a stats JSON without the new keys loads, and the new keys persist through save();
- the TTFT and prefill duration histograms are cumulative; _count = requests, _sum = seconds.
The rows of a call are computed in the scheduler (server/core/generator.py), which needs an engine: this test drives the
Metrics calls that it makes."""
import json
import os
import sys
import time
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))

_nv = types.ModuleType("pynvml")  # no NVML in this test (like tests/test_qetop_prefill.py)


def _no_nvml():
    raise RuntimeError("NVML disabled")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

from metrics import COUNTERS, Metrics  # noqa: E402

LE_BOUNDS = ("0.05", "0.1", "0.25", "0.5", "1.0", "2.5", "5.0", "10.0", "30.0", "60.0", "120.0", "300.0")


class FakeJob:
    """The job surface metrics.prefill_start/prefill_done read: ids, reused, slot, src."""

    def __init__(self, ntok, reused=0, slot=0, src=None):
        self.ids = list(range(ntok))
        self.reused = reused
        self.slot = slot
        self.src = src


def pval(out, name):
    """Value of a label-less Prometheus sample."""
    for line in out.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    raise AssertionError(f"{name} not exported")


def bucket_map(out, family):
    """le -> count of a histogram family."""
    b = {}
    for line in out.splitlines():
        if line.startswith(family + "_bucket{"):
            le = line.split('le="', 1)[1].split('"', 1)[0]
            b[le] = float(line.rsplit(" ", 1)[1])
    return b


@pytest.fixture()
def metrics(tmp_path):
    return Metrics(str(tmp_path / "stats.json"), served_name="test")


def fake_prefill(m, job, wall_s, queue_s=1.0):
    """One request through queued -> prefill_start -> prefill_done with a controlled prefill wall time (s) and queue
    wait (s): the observation windows t_p -> t_d and t_q -> t_d get exactly wall_s / wall_s + queue_s (+ microseconds)."""
    m.queued(job, "test")
    m.prefill_start(job)
    ref = time.time()
    with m.lock:
        j = m.jobs[id(job)]
        j["t_p"] = ref - wall_s
        j["t_q"] = ref - wall_s - queue_s
    m.prefill_done(job)


def test_new_families_exported_as_counters(metrics):
    out = metrics.prometheus()
    for name in ("qengine_prefill_seconds_total", "qengine_prefill_busy_seconds_total", "qengine_prefill_rows_total"):
        assert f"# TYPE {name} counter" in out, name
        assert f"# HELP {name} " in out, name
        assert pval(out, name) == 0


def test_two_fake_prefills(metrics):
    """4000 tok / 0.5 s + 1000 tok / 0.5 s: the per-request PP pair sums to 5000 tokens in ~1.0 s."""
    fake_prefill(metrics, FakeJob(4000), 0.5)
    fake_prefill(metrics, FakeJob(1000), 0.5)
    out = metrics.prometheus()
    assert pval(out, "qengine_prefill_seconds_total") == pytest.approx(1.0, abs=0.01)
    assert pval(out, "qengine_prefill_tokens_total") == 5000


def test_busy_rows_increment(metrics):
    """The per-call additions the scheduler's prefill branch makes (Metrics.prefill_busy): two calls, 4000 + 1000 rows,
    0.5 s each; negative inputs clamp (never negative)."""
    metrics.prefill_busy(0.5, 4000)
    metrics.prefill_busy(0.5, 1000)
    metrics.prefill_busy(-1.0, -5)
    out = metrics.prometheus()
    assert pval(out, "qengine_prefill_busy_seconds_total") == pytest.approx(1.0, abs=1e-9)
    assert pval(out, "qengine_prefill_rows_total") == 5000


def test_old_stats_json_loads(tmp_path):
    """A stats JSON written before this patch (no prefill_busy_s / prefill_rows keys) loads: they start at 0; the new
    keys persist through save() and come back on the next start."""
    assert "prefill_busy_s" in COUNTERS and "prefill_rows" in COUNTERS
    p = tmp_path / "stats.json"
    p.write_text(json.dumps({"requests": 10, "prefill_tokens": 123, "prefill_s": 4.5}))
    m = Metrics(str(p))
    assert m.base["prefill_busy_s"] == 0 and m.base["prefill_rows"] == 0
    assert m.base["prefill_tokens"] == 123 and m.base["prefill_s"] == 4.5
    out = m.prometheus()  # must not raise
    assert pval(out, "qengine_prefill_busy_seconds_total") == 0
    assert pval(out, "qengine_prefill_rows_total") == 0
    m.prefill_busy(2.0, 7)
    m.save()
    m2 = Metrics(str(p))
    assert m2.base["prefill_busy_s"] == 2.0
    assert m2.base["prefill_rows"] == 7


def test_histograms_p2(metrics):
    """P2: ttft (t_q -> t_d) and prefill duration (t_p -> t_d): cumulative buckets, _count = requests, _sum = seconds.
    Values kept away from the bucket bounds (microsecond drift cannot move a bucket)."""
    fake_prefill(metrics, FakeJob(100), 0.2, queue_s=0.2)  # prefill 0.2 s, ttft 0.4 s
    fake_prefill(metrics, FakeJob(200, slot=1), 0.7, queue_s=0.2)  # prefill 0.7 s, ttft 0.9 s
    fake_prefill(metrics, FakeJob(300, slot=2), 3.0, queue_s=0.5)  # prefill 3.0 s, ttft 3.5 s
    out = metrics.prometheus()
    for name in ("qengine_ttft_seconds", "qengine_prefill_duration_seconds"):
        assert f"# TYPE {name} histogram" in out, name
    tb = bucket_map(out, "qengine_ttft_seconds")
    pb = bucket_map(out, "qengine_prefill_duration_seconds")
    tseq = [tb[le] for le in LE_BOUNDS]
    pseq = [pb[le] for le in LE_BOUNDS]
    assert tseq == sorted(tseq), f"ttft buckets not cumulative: {tseq}"  # cumulative: never decreasing
    assert pseq == sorted(pseq), f"prefill duration buckets not cumulative: {pseq}"
    assert tb["+Inf"] == 3 and pb["+Inf"] == 3
    assert pval(out, "qengine_ttft_seconds_count") == 3  # _count = number of requests
    assert pval(out, "qengine_prefill_duration_seconds_count") == 3
    assert pval(out, "qengine_ttft_seconds_sum") == pytest.approx(0.4 + 0.9 + 3.5, abs=0.05)
    assert pval(out, "qengine_prefill_duration_seconds_sum") == pytest.approx(0.2 + 0.7 + 3.0, abs=0.05)
    assert tb["0.25"] == 0 and tb["0.5"] == 1 and tb["1.0"] == 2 and tb["5.0"] == 3
    assert pb["0.25"] == 1 and pb["0.5"] == 1 and pb["1.0"] == 2 and pb["5.0"] == 3


def test_reset_session_moves_busy_counters(tmp_path):
    """Dashboard reset: the busy counters move to the global totals (like every COUNTER); the P2 histograms are
    session scope and start over."""
    m = Metrics(str(tmp_path / "stats.json"))
    m.prefill_busy(1.5, 300)
    fake_prefill(m, FakeJob(50), 0.5)
    m.reset_session()
    out = m.prometheus()
    assert pval(out, "qengine_prefill_busy_seconds_total") == 0
    assert pval(out, "qengine_prefill_rows_total") == 0
    assert m.base["prefill_busy_s"] == 1.5 and m.base["prefill_rows"] == 300
    assert pval(out, "qengine_ttft_seconds_count") == 0

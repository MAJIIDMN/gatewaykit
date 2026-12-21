from gatewaykit.core.schemas import UsageRecord
from gatewaykit.metrics import Metrics
from tests.unit.test_api import A, client, post


def record(**kw) -> UsageRecord:
    base = dict(
        request_id="r1", ts=0.0, tenant="team-a", requested_model="auto", model="small",
        provider="cheap", upstream_model="c-1", prompt_tokens=10, completion_tokens=5,
        cost_usd=0.25, latency_ms=30.0, cache="miss", fallback_used=False, attempts=1, status=200,
    )  # fmt: skip
    return UsageRecord(**{**base, **kw})


def samples(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def test_counters_and_latency_histogram():
    m = Metrics()
    m.observe(record())
    m.observe(record(request_id="r2", cache="exact", cost_usd=0.0, latency_ms=2.0))
    m.observe(record(request_id="r3", status=503, fallback_used=True, latency_ms=700.0))
    s = samples(m.render({}))
    assert (
        s['gatewaykit_requests_total{tenant="team-a",model="small",status="200",cache="miss"}'] == 1
    )
    assert (
        s['gatewaykit_requests_total{tenant="team-a",model="small",status="200",cache="exact"}']
        == 1
    )
    assert s['gatewaykit_cost_usd_total{tenant="team-a",model="small"}'] == 0.5
    assert s['gatewaykit_tokens_total{tenant="team-a",kind="completion"}'] == 15
    assert s['gatewaykit_fallbacks_total{model="small"}'] == 1
    assert s['gatewaykit_request_duration_seconds_bucket{model="small",le="0.005"}'] == 1
    assert s['gatewaykit_request_duration_seconds_bucket{model="small",le="+Inf"}'] == 3
    assert s['gatewaykit_request_duration_seconds_count{model="small"}'] == 3


def test_label_values_are_escaped():
    m = Metrics()
    m.observe(record(tenant='we"ird\\team'))
    assert 'tenant="we\\"ird\\\\team"' in m.render({})


def test_metrics_endpoint_exposes_requests_and_breaker_state():
    c = client()
    post(c, "hi")
    r = c.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    s = samples(r.text)
    assert (
        s['gatewaykit_requests_total{tenant="team-a",model="small",status="200",cache="miss"}'] == 1
    )
    assert s['gatewaykit_breaker_state{provider="cheap",state="closed"}'] == 1
    assert s['gatewaykit_breaker_state{provider="cheap",state="open"}'] == 0
    assert "# TYPE gatewaykit_request_duration_seconds histogram" in r.text
    assert c.get("/metrics", headers=A).status_code == 200

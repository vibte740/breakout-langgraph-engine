from datetime import datetime, timezone

import pytest

from services.webhook_service import (
    WebhookService,
    build_redis_queue_envelope,
    clear_producer_idempotency_cache,
)


def test_build_redis_queue_envelope_deterministic_key_and_utc3():
    dt = datetime(2026, 12, 5, 0, 10, 0, tzinfo=timezone.utc)
    p = {
        "symbol": "SOL-USDT-SWAP",
        "side": "SHORT",
        "entry_price": 145.5,
        "close_ts": int(dt.timestamp() * 1000),
        "queue_ttl_sec": 240,
    }
    env1 = build_redis_queue_envelope(p, broker="okx", now_utc=dt)
    env2 = build_redis_queue_envelope(p, broker="okx", now_utc=dt)

    assert env1["queue_mode"] == "in-memory"
    assert env1["idempotency_key"] == env2["idempotency_key"]
    assert env1["idempotency_key"].startswith("lg:okx:SOL:SHORT:")
    assert env1["enqueued_at_utc3"].endswith("+03:00")
    assert env1["expires_at_utc3"].endswith("+03:00")
    assert env1["expires_at_ts"] > env1["enqueued_at_ts"]
    assert env1["setup_reference_price"] == 145.5
    assert env1["max_price_drift_pct"] > 0


@pytest.mark.asyncio
async def test_webhook_service_rejects_duplicate_idempotency_key(monkeypatch):
    clear_producer_idempotency_cache()
    async with WebhookService() as svc:
        svc.settings.webhook_url = "http://127.0.0.1:8082/webhook/okx"
        svc.settings.webhook_secret = "test_secret"

        sent_payloads = []

        async def _fake_post(url, json=None, headers=None, **kwargs):
            sent_payloads.append(json)

            class _Resp:
                status_code = 200
                text = '{"ok": true}'
                headers = {"content-type": "application/json"}

                def raise_for_status(self):
                    return None

                def json(self):
                    return {"ok": True, "order_id": "ord-1"}

            return _Resp()

        monkeypatch.setattr(svc._client, "post", _fake_post)
        monkeypatch.setenv("QDRANT_RAG_ENABLED", "false")

        base_payload = {
            "exchange": "okx",
            "symbol": "SOLUSDT",
            "side": "SHORT",
            "origin": "lg",
            "entry_price": 145.0,
            "stop_loss": 148.0,
            "tp1": 141.0,
            "sl_roi_pct": 10.0,
            "tp1_roi_pct": 12.0,
            "close_ts": 1764893400000,
        }
        r1 = await svc.send_signal(dict(base_payload))
        assert r1["success"] is True
        assert len(sent_payloads) == 1
        assert sent_payloads[0]["queue_mode"] == "in-memory"
        assert sent_payloads[0]["idempotency_key"].startswith("lg:okx:SOL:SHORT:")

        # Duplicate submission with identical candle bucket / idempotency key is rejected cleanly
        r2 = await svc.send_signal(dict(base_payload))
        assert r2["success"] is False
        assert r2["error"] == "duplicate_signal_id"
        assert len(sent_payloads) == 1
    clear_producer_idempotency_cache()


@pytest.fixture(autouse=True)
def _brain_allows_both_sides(monkeypatch):
    """Hermetic brain: live strategy_brain.sqlite may currently disable SHORT."""
    from services.strategy_brain_db import StrategyBrainDB

    monkeypatch.setattr(
        StrategyBrainDB,
        "is_strategy_allowed_for_entry",
        lambda self, strategy_id=None, side=None: (True, "OK"),
    )
    yield

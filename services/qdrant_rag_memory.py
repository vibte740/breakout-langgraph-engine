"""Qdrant Vector RAG memory for LangGraph trades, lessons and log archives.

CPU-only: FastEmbed ``BAAI/bge-small-en-v1.5`` (with a deterministic hashed
embedding fallback for offline tests).  Everything is idempotent via UUID5
keys so the startup backfill can run on every boot without duplicates.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
import uuid
from typing import Any

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        VectorParams,
    )
except Exception:  # pragma: no cover - optional dependency at import time
    QdrantClient = None  # type: ignore[assignment]
    Distance = FieldCondition = Filter = MatchValue = PointStruct = VectorParams = None  # type: ignore

logger = logging.getLogger(__name__)

TRADE_COLLECTION = "trade_outcomes_memory"
LESSONS_COLLECTION = "strategy_lessons_memory"
LOGS_COLLECTION = "engine_logs_archive"
EMBED_DIM = 384
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Historical veto threshold: only repeated, highly-similar failure patterns
# (cosine similarity >= this value with negative expectancy) may block a trade.
RAG_VETO_MIN_SIMILARITY = 0.85
_NAMESPACE = uuid.UUID("f3f0c5e8-8f7a-4a8b-9c1d-2e3f4a5b6c7d")
_LOG_BATCH_CHARS = 3500


def _f(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _norm_symbol(value: Any) -> str:
    raw = str(value or "").strip().upper()
    raw = raw.replace("-USDT-SWAP", "USDT").replace("-USDT", "USDT")
    return raw.replace("/USDT:USDT", "USDT").replace("/", "").replace(":USDT", "")


def _atr_bucket(atr_pct: float) -> str:
    if atr_pct >= 2.0:
        return "high"
    if atr_pct >= 1.0:
        return "mid"
    return "low"


def _regime_key(change_1h: float, atr_pct: float, side: str) -> str:
    if change_1h >= 2.0:
        return f"pump_{side.lower()}"
    if change_1h <= -2.0:
        return f"dump_{side.lower()}"
    if atr_pct >= 1.5:
        return f"high_atr_{side.lower()}"
    return f"normal_{side.lower()}"


class _HashedEmbedder:
    """Deterministic 384-d hashing embedder used when FastEmbed is unavailable."""

    def embed(self, texts: list[str]):
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vals = []
            for idx in range(EMBED_DIM):
                byte = digest[idx % len(digest)]
                vals.append(((byte / 255.0) * 2.0) - 1.0)
            norm = sum(v * v for v in vals) ** 0.5 or 1.0
            yield [v / norm for v in vals]


def resolve_ingest_state_path() -> Path:
    env = os.getenv("QDRANT_INGEST_STATE_PATH", "").strip()
    if env:
        return Path(env)
    for candidate in (Path("/app/data"), Path("data")):
        if candidate.exists() and os.access(candidate, os.W_OK):
            return candidate / "qdrant_ingest_state.json"
    return Path("data/qdrant_ingest_state.json")


class QdrantRAGMemory:
    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        embedder: Any | None = None,
        embedding_model: str | None = None,
        cache_dir: str | Path | None = None,
        dim: int = EMBED_DIM,
    ) -> None:
        self.url = url or os.getenv("QDRANT_URL", "http://qdrant-trade-memory:6333")
        self.api_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
        self.embedding_model = embedding_model or os.getenv(
            "QDRANT_EMBEDDING_MODEL", DEFAULT_EMBED_MODEL
        )
        self.cache_dir = str(cache_dir or os.getenv("QDRANT_CACHE_DIR", "/app/data/hf_cache"))
        self.dim = int(dim)
        self._client = client
        self._embedder = embedder
        self._ensured = False
        self.veto_min_similarity = float(
            os.getenv("QDRANT_RAG_VETO_MIN_SIMILARITY", RAG_VETO_MIN_SIMILARITY)
            or RAG_VETO_MIN_SIMILARITY
        )

    # ------------------------------------------------------------------
    # connection / embeddings
    # ------------------------------------------------------------------
    def client(self) -> Any:
        if self._client is None:
            if QdrantClient is None:
                raise RuntimeError("qdrant-client is not installed")
            self._client = QdrantClient(url=self.url, api_key=self.api_key or None, timeout=10.0)
        return self._client

    def embedder(self) -> Any:
        if self._embedder is not None:
            return self._embedder
        try:
            from fastembed import TextEmbedding

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self._embedder = TextEmbedding(
                model_name=self.embedding_model,
                cache_dir=self.cache_dir,
            )
        except Exception as exc:
            logger.warning("FastEmbed unavailable (%s); using hashed embeddings", exc)
            self._embedder = _HashedEmbedder()
        return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = list(self.embedder().embed(texts))
        out: list[list[float]] = []
        for vector in vectors:
            values = [float(x) for x in vector]
            if len(values) != self.dim:
                self.dim = len(values)
            out.append(values)
        return out

    def ensure_collections(self) -> None:
        if self._ensured:
            return
        client = self.client()
        existing = {
            c.name for c in client.get_collections().collections
        }
        for name in (TRADE_COLLECTION, LESSONS_COLLECTION, LOGS_COLLECTION):
            if name not in existing:
                client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )
        self._ensured = True

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------
    @staticmethod
    def trade_point_id(trade: dict[str, Any]) -> str:
        mode_raw = str(trade.get("mode") or "live").strip().upper()
        prefix = "DEMO|" if mode_raw == "DEMO" else ""
        key = (
            f"{prefix}{trade.get('broker')}|{trade.get('entry_order_id')}|"
            f"{trade.get('exit_order_id')}|{trade.get('symbol')}|{trade.get('side')}"
        )
        return str(uuid.uuid5(_NAMESPACE, key))

    def upsert_trade(self, trade: dict[str, Any]) -> str | None:
        if str(trade.get("side") or "").strip().upper() in {"", "-", "NONE", "N/A"}:
            return None
        raw_mode = str(trade.get("mode") or "live").strip().lower()
        if raw_mode not in {"live", "demo"}:
            return None
        mode_label = "DEMO" if raw_mode == "demo" else "LIVE"
        self.ensure_collections()
        side = str(trade.get("side") or "").upper()
        symbol = _norm_symbol(trade.get("symbol"))
        change_1h = _f(trade.get("change_1h_pct"))
        atr_pct = _f(trade.get("atr_pct", trade.get("atr_pct_15m")))
        regime = str(trade.get("market_regime_15m") or _regime_key(change_1h, atr_pct, side))
        supertrend_1d = str(trade.get("supertrend_1d") or "neutral").lower()
        atr_bucket = _atr_bucket(atr_pct)
        pnl = _f(trade.get("net_realized_pnl", trade.get("net_pnl", trade.get("realized_pnl"))))
        roi = _f(trade.get("roi_pct"))
        margin_usdt = _f(trade.get("margin_usdt"), 6.0)
        reason = str(trade.get("exit_reason") or "Manual")
        narrative = (
            f"{mode_label} {side} {symbol} on {str(trade.get('broker') or '').upper()} "
            f"entry={_f(trade.get('entry_price')):.8g} exit={_f(trade.get('exit_price')):.8g} "
            f"margin={margin_usdt:.2f} USDT net_pnl={pnl:+.4f} USDT roi={roi:+.2f}% exit={reason} "
            f"regime={regime} st_1d={supertrend_1d} change_1h={change_1h:+.2f}% atr={atr_pct:.2f}% "
            f"strategy={trade.get('strategy') or trade.get('source') or 'LANGGRAPH'}"
        )
        payload = {
            "kind": "trade",
            "mode": mode_label,
            "broker": str(trade.get("broker") or "").lower(),
            "symbol": symbol,
            "side": side,
            "strategy": str(trade.get("strategy") or trade.get("source") or "LANGGRAPH"),
            "leverage": _f(trade.get("leverage"), 5.0),
            "margin_usdt": margin_usdt,
            "entry_price": _f(trade.get("entry_price")),
            "exit_price": _f(trade.get("exit_price")),
            "net_pnl": pnl,
            "roi_pct": roi,
            "exit_reason": reason,
            "market_regime_15m": regime,
            "supertrend_1d": supertrend_1d,
            "atr_bucket": atr_bucket,
            "change_1h_pct": change_1h,
            "atr_pct": atr_pct,
            "entry_order_id": str(trade.get("entry_order_id") or ""),
            "exit_order_id": str(trade.get("exit_order_id") or ""),
            "trade_id": str(trade.get("exit_order_id") or trade.get("entry_order_id") or ""),
            "timestamp": int(_f(trade.get("time_ms", trade.get("timestamp")), time.time() * 1000)),
            "narrative": narrative,
        }
        point_id = self.trade_point_id({**trade, "mode": mode_label})
        vector = self._embed([narrative])[0]
        self.client().upsert(
            collection_name=TRADE_COLLECTION,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)],
            wait=True,
        )
        return point_id

    def backfill_trades(
        self,
        db_path: str | Path,
        limit: int | None = None,
        *,
        include_demo: bool = True,
    ) -> int:
        path = Path(db_path)
        if not path.is_file():
            return 0
        count = 0
        try:
            conn = sqlite3.connect(str(path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            if include_demo:
                q = (
                    "SELECT payload_json, mode FROM closed_trades "
                    "WHERE LOWER(mode) IN ('live', 'demo') "
                    "ORDER BY time_ms ASC"
                )
            else:
                q = (
                    "SELECT payload_json, mode FROM closed_trades WHERE LOWER(mode)='live' "
                    "ORDER BY time_ms ASC"
                )
            rows = conn.execute(q).fetchall()
            conn.close()
            for row in rows:
                try:
                    trade = json.loads(row["payload_json"])
                except Exception:
                    continue
                if isinstance(trade, dict):
                    trade.setdefault("mode", row["mode"] or "live")
                if self.upsert_trade(trade):
                    count += 1
                if limit and count >= limit:
                    break
        except Exception as exc:
            logger.warning("Qdrant trade backfill failed: %s", exc)
        return count

    def backfill_from_trade_journal(self, db_path: str | Path | None = None) -> int:
        """Incremental sync from the live trade journal (idempotent UUIDs)."""
        candidates = []
        if db_path:
            candidates.append(Path(db_path))
        candidates.extend(
            [
                Path(os.getenv("TRADE_JOURNAL_DB", "") or "/app/logs/trading.db"),
                Path("/root/tv-webhook-receiver/logs/trading.db"),
                Path("logs/trading.db"),
            ]
        )
        for path in candidates:
            if path and path.is_file():
                return self.backfill_trades(path)
        return 0

    def record_lesson(self, lesson: dict[str, Any]) -> str:
        self.ensure_collections()
        text = str(
            lesson.get("narrative")
            or lesson.get("diagnosis_summary")
            or lesson.get("lesson")
            or ""
        ).strip()
        if not text:
            text = json.dumps(lesson, default=str)
        point_id = str(
            uuid.uuid5(_NAMESPACE, "lesson|" + hashlib.sha256(text.encode()).hexdigest())
        )
        payload = {
            **{k: v for k, v in lesson.items() if isinstance(v, (str, int, float, bool, type(None), list, dict))},
            "kind": "lesson",
            "narrative": text,
            "timestamp": int(_f(lesson.get("timestamp"), time.time() * 1000)),
        }
        self.client().upsert(
            collection_name=LESSONS_COLLECTION,
            points=[PointStruct(id=point_id, vector=self._embed([text])[0], payload=payload)],
            wait=True,
        )
        return point_id

    def _load_ingest_state(self) -> dict[str, Any]:
        path = resolve_ingest_state_path()
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_ingest_state(self, state: dict[str, Any]) -> None:
        path = resolve_ingest_state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception as exc:
            logger.debug("Qdrant ingest state write failed: %s", exc)

    def ingest_log_file(self, path: str | Path, source: str | None = None) -> int:
        """Incrementally index new bytes of a log file using offset+hash state."""
        p = Path(path)
        if not p.is_file():
            return 0
        self.ensure_collections()
        key = str(p.resolve())
        state = self._load_ingest_state()
        info = state.get(key) or {"offset": 0}
        offset = int(info.get("offset") or 0)
        size = p.stat().st_size
        if offset > size:
            offset = 0
        digest = str(info.get("prefix_hash") or "")
        if offset and digest:
            with p.open("rb") as fh:
                prefix = fh.read(min(offset, 65536))
            if hashlib.sha256(prefix).hexdigest() != digest:
                offset = 0
        count = 0
        with p.open("rb") as fh:
            fh.seek(offset)
            data = fh.read()
            new_offset = fh.tell()
        if not data:
            return 0
        text = data.decode("utf-8", errors="ignore")
        chunks: list[str] = []
        buf = ""
        for line in text.splitlines(keepends=True):
            if len(buf) + len(line) > _LOG_BATCH_CHARS and buf:
                chunks.append(buf)
                buf = ""
            buf += line
        if buf:
            chunks.append(buf)
        for idx, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            point_id = str(
                uuid.uuid5(
                    _NAMESPACE,
                    f"log|{key}|{offset}|{idx}|{hashlib.sha256(chunk.encode()).hexdigest()}",
                )
            )
            payload = {
                "kind": "log_chunk",
                "source": source or p.name,
                "path": key,
                "offset": offset,
                "chunk_index": idx,
                "narrative": chunk[:4000],
                "ingested_at": int(time.time() * 1000),
            }
            self.client().upsert(
                collection_name=LOGS_COLLECTION,
                points=[PointStruct(id=point_id, vector=self._embed([chunk])[0], payload=payload)],
                wait=True,
            )
            count += 1
        with p.open("rb") as fh:
            prefix = fh.read(min(new_offset, 65536))
        state[key] = {
            "offset": new_offset,
            "prefix_hash": hashlib.sha256(prefix).hexdigest(),
            "source": source or p.name,
            "updated_at": time.time(),
        }
        self._save_ingest_state(state)
        return count

    def ingest_runtime_logs(self, paths: list[str | Path] | None = None) -> int:
        default_paths = [
            Path("/app/logs/live_bot_status.txt"),
            Path("/app/logs/live_guardian_state.json"),
            Path("/app/data/strategy_evolution_history.jsonl"),
            Path("logs/live_bot_status.txt"),
            Path("logs/live_guardian_state.json"),
            Path("data/strategy_evolution_history.jsonl"),
        ]
        seen: set[str] = set()
        total = 0
        for item in (paths or default_paths):
            p = Path(item)
            key = str(p.resolve()) if p.exists() else str(p)
            if key in seen:
                continue
            seen.add(key)
            total += self.ingest_log_file(p)
        return total

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------
    def _query(self, collection: str, text: str, *, limit: int, query_filter: Any = None) -> list[dict[str, Any]]:
        try:
            self.ensure_collections()
            response = self.client().query_points(
                collection_name=collection,
                query=self._embed([text])[0],
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
            out: list[dict[str, Any]] = []
            for point in list(getattr(response, "points", []) or []):
                payload = getattr(point, "payload", None) or {}
                try:
                    score = float(getattr(point, "score", None))
                except (TypeError, ValueError):
                    score = 0.0
                out.append({"payload": payload, "score": score})
            return out
        except Exception as exc:
            logger.warning("Qdrant query failed (%s): %s", collection, exc)
            return []

    def retrieve_similar_experiences(
        self,
        candidate: dict[str, Any],
        *,
        mode_filter: str | None = None,
        min_similarity: float | None = None,
    ) -> dict[str, Any]:
        side = str(candidate.get("side") or "").upper()
        symbol = _norm_symbol(candidate.get("symbol"))
        change_1h = _f(candidate.get("change_1h_pct"))
        atr_pct = _f(candidate.get("atr_pct"))
        regime = str(
            candidate.get("market_regime_15m")
            or _regime_key(change_1h, atr_pct, side)
        )
        atr_bucket = str(candidate.get("atr_bucket") or _atr_bucket(atr_pct))
        query = (
            f"{side} {symbol} strategy={candidate.get('strategy') or 'LANGGRAPH'} "
            f"regime={regime} change_1h={change_1h:+.2f}% atr={atr_pct:.2f}% "
            f"15m_bias={candidate.get('bias_15m') or 'neutral'} "
            f"1h_bias={candidate.get('bias_1h') or 'neutral'}"
        )
        trade_filter = None
        if Filter is not None:
            must_conds = [
                FieldCondition(key="side", match=MatchValue(value=side)),
                FieldCondition(key="atr_bucket", match=MatchValue(value=atr_bucket)),
            ]
            if mode_filter and str(mode_filter).strip().upper() in {"LIVE", "DEMO"}:
                must_conds.append(
                    FieldCondition(
                        key="mode",
                        match=MatchValue(value=str(mode_filter).strip().upper()),
                    )
                )
            trade_filter = Filter(
                must=must_conds,
                should=[
                    FieldCondition(key="symbol", match=MatchValue(value=symbol)),
                    FieldCondition(key="market_regime_15m", match=MatchValue(value=regime)),
                ],
            )
        trades = self._query(TRADE_COLLECTION, query, limit=8, query_filter=trade_filter)
        lessons = self._query(LESSONS_COLLECTION, query, limit=3)
        logs = self._query(LOGS_COLLECTION, query, limit=2)
        trade_payloads = [p["payload"] for p in trades]
        lesson_payloads = [p["payload"] for p in lessons]
        log_payloads = [p["payload"] for p in logs]
        trade_scores = [float(p.get("score") or 0.0) for p in trades]
        max_similarity = max(trade_scores) if trade_scores else 0.0
        similarity_threshold = float(
            min_similarity if min_similarity is not None else self.veto_min_similarity
        )

        # Mode weighting: LIVE outcomes carry 1.5x weight, DEMO practice outcomes 1.0x.
        weighted_pairs: list[tuple[float, float]] = []
        live_matches = 0
        demo_matches = 0
        for t in trade_payloads:
            t_mode = str(t.get("mode") or "LIVE").strip().upper()
            w = 1.0 if t_mode == "DEMO" else 1.5
            if t_mode == "DEMO":
                demo_matches += 1
            else:
                live_matches += 1
            weighted_pairs.append((w, _f(t.get("net_pnl"))))

        total_w = sum(w for w, _ in weighted_pairs)
        win_w = sum(w for w, pnl in weighted_pairs if pnl > 0)
        wins = [pnl for _, pnl in weighted_pairs if pnl > 0]
        losses = [pnl for _, pnl in weighted_pairs if pnl < 0]
        win_rate = (win_w / total_w) if total_w > 0 else 0.0
        avg_pnl = (sum(w * pnl for w, pnl in weighted_pairs) / total_w) if total_w > 0 else 0.0
        historical_loss_ids = [
            str(t.get("trade_id") or t.get("exit_order_id") or "")
            for t in trade_payloads
            if _f(t.get("net_pnl")) < 0 and (t.get("trade_id") or t.get("exit_order_id"))
        ]
        rag_risk_veto = bool(weighted_pairs) and (
            max_similarity >= similarity_threshold
            and (win_rate < 0.35 or avg_pnl < -0.15)
        )
        veto_reasons: list[str] = []
        if rag_risk_veto:
            if win_rate < 0.35:
                veto_reasons.append(f"historical_win_rate={win_rate:.2%} < 35%")
            if avg_pnl < -0.15:
                veto_reasons.append(f"avg_net_pnl={avg_pnl:+.4f} < -0.15 USDT")
            veto_reasons.append(
                f"max_similarity={max_similarity:.3f} >= {similarity_threshold:.2f}"
            )
        warnings = [
            str(x.get("narrative") or x.get("lesson") or "")
            for x in lesson_payloads
            if str(x.get("narrative") or x.get("lesson") or "").strip()
        ]
        warnings += [
            f"Similar [{t.get('mode', 'LIVE')}] {side} {symbol} hit {t.get('exit_reason')} at {_f(t.get('roi_pct')):+.2f}% ROI"
            for t in trade_payloads
            if _f(t.get("net_pnl")) < 0
        ][:3]
        lessons_text = [str(x.get("narrative") or "") for x in lesson_payloads if x.get("narrative")]
        block = (
            "QDRANT RAG MEMORY\n"
            f"- historical_win_rate_similar: {win_rate:.2%} ({len(wins)}W/{len(losses)}L, live={live_matches}x1.5, demo={demo_matches}x1.0)\n"
            f"- avg_pnl_similar: {avg_pnl:+.4f} USDT\n"
            f"- matching_failure_warnings: {json.dumps(warnings[:5])}\n"
            f"- relevant_lessons: {json.dumps(lessons_text[:3])}\n"
            f"- log_anomalies: {json.dumps([str(x.get('narrative') or '')[:300] for x in log_payloads])}\n"
        )
        return {
            "historical_win_rate_similar": round(win_rate, 4),
            "avg_pnl_similar": round(avg_pnl, 6),
            "live_matches": live_matches,
            "demo_matches": demo_matches,
            "matching_failure_warnings": warnings[:5],
            "relevant_lessons": lessons_text[:3],
            "log_anomalies": [str(x.get("narrative") or "")[:500] for x in log_payloads],
            "rag_risk_veto": rag_risk_veto,
            "veto_reasons": veto_reasons,
            "max_similarity": round(max_similarity, 4),
            "veto_min_similarity": round(similarity_threshold, 4),
            "matching_historical_loss_ids": historical_loss_ids[:5],
            "atr_bucket": atr_bucket,
            "trades": trade_payloads,
            "lessons": lesson_payloads,
            "context_block": block,
        }

    def get_recent_demo_performance(
        self,
        *,
        regime: str | None = None,
        side: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Aggregate recent DEMO practice trade outcomes from Qdrant for Live Graduation."""
        try:
            self.ensure_collections()
            total = int(self.client().count(collection_name=TRADE_COLLECTION, exact=True).count or 0)
            if total <= 0:
                return {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "net_pnl": 0.0, "trades": []}
            scroll_filter = None
            if Filter is not None:
                conds = [FieldCondition(key="mode", match=MatchValue(value="DEMO"))]
                if side and str(side).strip().upper() in {"LONG", "SHORT"}:
                    conds.append(FieldCondition(key="side", match=MatchValue(value=str(side).strip().upper())))
                if regime:
                    conds.append(FieldCondition(key="market_regime_15m", match=MatchValue(value=str(regime))))
                scroll_filter = Filter(must=conds)
            points, _ = self.client().scroll(
                collection_name=TRADE_COLLECTION,
                scroll_filter=scroll_filter,
                limit=min(total, 1000),
                with_payload=True,
            )
            payloads = [p.payload or {} for p in points]
            # Defensive filter in case fake/minimal test clients ignore scroll_filter
            filtered: list[dict[str, Any]] = []
            for p in payloads:
                if str(p.get("mode") or "").strip().upper() != "DEMO":
                    continue
                if side and str(p.get("side") or "").strip().upper() != str(side).strip().upper():
                    continue
                if regime and str(p.get("market_regime_15m") or "") != str(regime):
                    continue
                filtered.append(p)
            filtered.sort(key=lambda x: int(_f(x.get("timestamp"))), reverse=True)
            recent = filtered[: max(1, int(limit))]
            pnls = [_f(t.get("net_pnl")) for t in recent]
            wins = sum(1 for v in pnls if v > 0)
            losses = sum(1 for v in pnls if v < 0)
            return {
                "count": len(recent),
                "wins": wins,
                "losses": losses,
                "win_rate": round(wins / len(recent), 4) if recent else 0.0,
                "net_pnl": round(sum(pnls), 6),
                "trades": recent,
            }
        except Exception as exc:
            logger.warning("Qdrant recent DEMO performance query failed: %s", exc)
            return {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "net_pnl": 0.0, "trades": []}

    def symbol_expectancy_scores(self, days: int = 7) -> dict[str, float]:
        """Aggregate net Qdrant PnL by symbol for universe prioritisation."""
        try:
            self.ensure_collections()
            cutoff_ms = int((time.time() - max(1, int(days)) * 86400) * 1000)
            total = int(self.client().count(collection_name=TRADE_COLLECTION, exact=True).count or 0)
            if total <= 0:
                return {}
            points, _ = self.client().scroll(
                collection_name=TRADE_COLLECTION,
                limit=min(total, 2000),
                with_payload=True,
            )
            buckets: dict[str, list[float]] = {}
            for point in points:
                payload = point.payload or {}
                if int(_f(payload.get("timestamp"))) < cutoff_ms:
                    continue
                sym = _norm_symbol(payload.get("symbol"))
                if sym:
                    buckets.setdefault(sym, []).append(_f(payload.get("net_pnl")))
            return {
                sym: round(sum(vals) / len(vals), 6)
                for sym, vals in buckets.items()
                if vals
            }
        except Exception as exc:
            logger.warning("Qdrant symbol expectancy query failed: %s", exc)
            return {}

    def count_points(self) -> dict[str, int]:
        self.ensure_collections()
        out: dict[str, int] = {}
        for name in (TRADE_COLLECTION, LESSONS_COLLECTION, LOGS_COLLECTION):
            try:
                out[name] = int(self.client().count(collection_name=name, exact=True).count)
            except Exception:
                out[name] = -1
        return out


_memory: QdrantRAGMemory | None = None


def get_qdrant_rag_memory() -> QdrantRAGMemory:
    global _memory
    if _memory is None:
        _memory = QdrantRAGMemory()
    return _memory


def close_qdrant_rag_memory() -> None:
    global _memory
    if _memory is not None and _memory._client is not None:
        try:
            _memory._client.close()
        except Exception:
            pass
    _memory = None


__all__ = [
    "EMBED_DIM",
    "LESSONS_COLLECTION",
    "LOGS_COLLECTION",
    "QdrantRAGMemory",
    "TRADE_COLLECTION",
    "close_qdrant_rag_memory",
    "get_qdrant_rag_memory",
]

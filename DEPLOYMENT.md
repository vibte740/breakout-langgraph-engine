# Breakout LangGraph Engine — Deployment, Fixes & Architecture

## Overview
This document summarizes the root-cause fixes, multi-exchange demo integration, DeepSeek LLM configuration, database connectivity, and verification results for `breakout-engine` and `supertrend-scanner`.

---

## 1. Root Causes Fixed

| Issue | Root Cause | Fix Applied |
| :--- | :--- | :--- |
| **`NameError: name 'FeedbackConfigSchema' is not defined`** | `pydantic==2.8.2` pinned in `requirements.txt` was incompatible with unpinned `langchain-core` (`0.3.86`) and `langsmith` (`0.16.4`). | Updated `requirements.txt` to `pydantic>=2.10,<3.0` and `pydantic-settings>=2.6,<3.0`. |
| **`ImportError: cannot import name 'Command' from 'langgraph.types'`** | `langgraph==0.2.34` predates `langgraph.types.Command` used in `graph/nodes.py`. | Updated `requirements.txt` to `langgraph>=0.2.60,<0.4`. |
| **`AttributeError: 'Connection' object has no attribute 'is_alive'`** | `langgraph-checkpoint-sqlite==2.0.11` calls `self.conn.is_alive()`, which was removed in `aiosqlite==0.22.1`. | Pinned `aiosqlite==0.20.0` in `requirements.txt`. |
| **`AsyncSqliteSaver` context manager misuse** | `AsyncSqliteSaver.from_conn_string(db_path)` returns an `@asynccontextmanager`, not a raw saver instance. | Managed the saver lifecycle via `contextlib.AsyncExitStack` in `BreakoutEngine.initialize()` and closed it in `BreakoutEngine.stop()` (`graph/workflow.py`). |
| **SQLite mount & log permissions** | `./breakout_checkpoints.sqlite` did not exist on host, so Docker created an empty `root:root` directory; container runs as `USER trader` (UID `1000`). | Replaced the file bind mount with `./data:/app/data` (`CHECKPOINT_DB=/app/data/breakout_checkpoints.sqlite`), routed logs to `logs/breakout_engine.log`, and set UID `1000` ownership on `./data` and `./logs`. |
| **`PermissionError` on `/root/crypto-market-scanner/.env`** | Non-root `trader` user cannot `stat()` files under `/root` (`0700`). | Guarded `_resolve_env_files()` in `config/settings.py` against `OSError` and injected runtime env vars via `docker-compose.yml` `env_file: .env`. |
| **Swap symbol resolution & session cleanup** | `MarketService` matched spot `BTC/USDT` before perpetual `BTC/USDT:USDT` in `swap` mode, and didn't close CCXT sessions on stop. | Prioritized `:USDT` contracts in `swap`/`future` mode with cross-exchange fallback in `services/market_service.py`, and called `close_market_service()` in `BreakoutEngine.stop()`. |

---

## 2. Multi-Exchange Demo Support (Binance, Bybit, OKX)

Both `breakout-engine` (`services/market_service.py`) and `supertrend-scanner` (`supertrend_scanner.py`) initialize async CCXT clients for all enabled exchanges (`ENABLED_EXCHANGES=binance,bybit,okx`) in demo/sandbox mode:
- **Binance Demo**: `set_sandbox_mode(True)` with `BINANCE_DEMO_API_KEY` / `BINANCE_DEMO_API_SECRET`.
- **Bybit Demo**: `set_sandbox_mode(True)` with URL rewrite (`testnet` -> `demo` -> `api-demo.bybit.com`), `fetchCurrencies=False`, and `BYBIT_DEMO_API_KEY` / `BYBIT_DEMO_API_SECRET`.
- **OKX Demo**: `set_sandbox_mode(True)`, `x-simulated-trading: 1` header, `OKX_DEMO_API_KEY` / `OKX_DEMO_API_SECRET` / `OKX_DEMO_PASSPHRASE`.

---

## 3. DeepSeek LLM & Webhook Configuration

- **AI Gatekeeper LLM**: Configured via `DEEPSEEK_API_BASE=https://api.deepseek.com`, `DEEPSEEK_MODEL=deepseek-chat`, and `DEEPSEEK_API_KEY` (stored in `.env`, excluded from git). Requests use a 15s timeout with exact HTTP status/body error logging and deterministic fallback approval.
- **Webhook Target**: Configured via `WEBHOOK_URL=https://185-176-254-221.sslip.io/webhook/all`.

---

## 4. Database Connectivity

Both containers mount:
- `trade_database:/data` -> `/data/trade.db` (`live_symbol_whitelist`, 48 enabled symbols).
- `/root/crypto-market-scanner/data:/scanner_data:ro` -> `/scanner_data/momentum.db` (read-only access, 19 tables).
- `./data:/app/data` (`breakout-engine`) -> `/app/data/breakout_checkpoints.sqlite` (LangGraph SQLite checkpointer).

---

## 5. Verification Commands

```bash
# Build images
cd /root/breakout_langgraph_engine && docker compose build

# Dry-run test mode (1 cycle)
docker compose run --rm breakout-engine python main.py test --cycles 1

# Start services
docker compose up -d

# Check status and logs
docker compose ps
docker compose logs --tail 50 breakout-engine
docker compose logs --tail 50 supertrend-scanner
```

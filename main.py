#!/usr/bin/env python3
"""Breakout LangGraph Engine - Main Entry Point.

Production-ready low-latency hybrid breakout trading engine.
Runs hourly trending scanner + continuous 20-coin monitor loop.
"""
import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from loguru import logger as loguru_logger

from config.settings import get_settings, Settings
from graph.workflow import (
    create_engine,
    BreakoutEngine,
    resolve_heartbeat_path,
    write_heartbeat,
    is_heartbeat_fresh,
)

# Configure logging
def setup_logging(level: str = "INFO") -> None:
    """Configure structured logging (stdlib + loguru)."""
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "breakout_engine.log"
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file),
        ],
    )

    # Route loguru (gate_logger + watchdog structured errors) to stdout & log file
    loguru_logger.remove()
    loguru_format = "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function} | {message}"
    loguru_logger.add(sys.stdout, level=level.upper(), format=loguru_format)
    loguru_logger.add(
        str(log_file),
        level=level.upper(),
        format=loguru_format,
        rotation="25 MB",
        retention=5,
        enqueue=True,
    )
    
    # Reduce noise from libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("ccxt").setLevel(logging.WARNING)
    logging.getLogger("langgraph").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


class EngineRunner:
    """Manages engine lifecycle and signal handling."""
    
    def __init__(self, engine: BreakoutEngine):
        self.engine = engine
        self._shutdown = False
        self._task: asyncio.Task | None = None
    
    async def start(self, monitor_interval: int | None = None, max_cycles: int | None = None):
        """Start the engine with signal handling."""
        loop = asyncio.get_running_loop()
        
        # Register signal handlers
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._signal_handler, sig)
        
        logging.info("Starting Breakout LangGraph Engine")
        logging.info(
            "LLM_MODE=DETERMINISTIC_FIRST_EMERGENCY_ONLY | entries=deterministic "
            "(USE_LLM_FOR_ENTRIES=false) | daily_cap=$0.25/30 calls"
        )
        logging.info(f"Settings: exchange={get_settings().exchange_id}, "
                     f"market={get_settings().exchange_market_type}, "
                     f"model={get_settings().deepseek_model}, "
                     f"subagent_model={get_settings().subagent_model}, "
                     f"supervisor_head_model={get_settings().core_decision_model}, "
                     f"tick_interval={get_settings().tick_trigger_interval_seconds}s")

        # Liveness heartbeat & recovery notification on restart
        hb_path = resolve_heartbeat_path()
        had_prior_heartbeat = hb_path.exists()
        try:
            write_heartbeat(hb_path)
        except Exception as hb_err:
            loguru_logger.warning("Startup heartbeat write failed: {err}", err=str(hb_err))

        if had_prior_heartbeat:
            try:
                from services.telegram_service import get_telegram_service
                tg_svc = await get_telegram_service()
                await tg_svc.send_html_messages(
                    ["🔄 Auto-Heal: breakout-langgraph-engine restarted and resumed scanning"]
                )
            except Exception as tg_err:
                loguru_logger.warning("Startup recovery Telegram alert failed: {err}", err=str(tg_err))
        
        # Operator control bot: /stop halts trading + flattens all positions,
        # /resume restarts scanning. It must stay alive while trading is halted,
        # so it runs alongside the engine rather than inside the cycle loop.
        control_bot = None
        try:
            from services.telegram_control_bot import get_telegram_control_bot

            control_bot = await get_telegram_control_bot()
            await control_bot.start()
        except Exception as bot_err:
            control_bot = None
            loguru_logger.warning("TELEGRAM_CONTROL_START_FAILED | {err}", err=str(bot_err))

        try:
            while not self._shutdown:
                try:
                    await self.engine.run_continuous(
                        monitor_interval=monitor_interval,
                        max_cycles=max_cycles,
                    )
                    break  # Normal completion (e.g. max_cycles reached)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    loguru_logger.opt(exception=True).error(
                        "WATCHDOG_RECOVER | EngineRunner caught unhandled error: {err}; restarting loop in 5s",
                        err=str(e),
                    )
                    if max_cycles is not None:
                        break
                    await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            logging.info("Engine cancelled")
        finally:
            if control_bot is not None:
                try:
                    await control_bot.stop()
                except Exception as bot_stop_err:
                    loguru_logger.warning(
                        "TELEGRAM_CONTROL_STOP_FAILED | {err}", err=str(bot_stop_err)
                    )
            await self.engine.stop()
            logging.info("Engine stopped")
    
    def _signal_handler(self, sig: signal.Signals):
        """Handle shutdown signals gracefully."""
        logging.info(f"Received signal {sig.name}, initiating shutdown...")
        self._shutdown = True
        asyncio.create_task(self.engine.stop())
    
    async def stop(self):
        """Stop the engine."""
        await self.engine.stop()


async def run_single_scan(args: argparse.Namespace) -> None:
    """Run a single hourly scan and exit."""
    settings = get_settings()
    engine = await create_engine(use_memory=args.memory)
    
    symbols = args.symbols.split(",") if args.symbols else None
    state = await engine.run_hourly_scan(initial_symbols=symbols)
    
    print(f"\n=== Hourly Scan Complete ===")
    print(f"Symbols: {len(state['symbols'])}")
    print(f"Market Data: {len([v for v in state['market_data'].values() if v])}")
    print(f"Breakouts: {len([v for v in state['breakout_signals'].values() if v])}")
    print(f"AI Decisions: {len([v for v in state['ai_decisions'].values() if v])}")
    print(f"Trades: {len([v for v in state['trade_decisions'].values() if v])}")
    
    for sym, decision in state.get("trade_decisions", {}).items():
        if decision:
            print(f"  {sym}: {decision.status.upper()} - {decision.direction} "
                  f"entry={decision.entry_price:.4f} SL={decision.stop_loss:.4f} "
                  f"TP={decision.take_profit:.4f} qty={decision.quantity:.6f}")


async def run_monitor_loop(args: argparse.Namespace) -> None:
    """Run continuous monitoring loop."""
    settings = get_settings()
    engine = await create_engine(
        checkpoint_db=None if args.memory else settings.checkpoint_db,
        use_memory=args.memory,
    )
    internal_runner = None
    try:
        from services.internal_control_server import start_internal_control_server

        internal_runner = await start_internal_control_server(
            webhook_secret=getattr(settings, "webhook_secret", None),
        )
    except Exception as exc:
        logging.warning("Internal control server failed to start: %s", exc)

    from services.strategy_d_scalper import is_strategy_d_exclusive_enabled

    exclusive_d = is_strategy_d_exclusive_enabled(settings)

    parallel_scalp_task = None
    try:
        if exclusive_d:
            logging.info("PARALLEL_SCALP_DISABLED | strategy_d_exclusive=True")
        elif bool(getattr(settings, "parallel_scalp_enabled", False)):
            from graph.parallel_scalp_graph import run_parallel_scalp_forever

            parallel_scalp_task = asyncio.create_task(
                run_parallel_scalp_forever(
                    tick_seconds=float(
                        getattr(settings, "parallel_scalp_tick_seconds", 30.0) or 30.0
                    ),
                ),
                name="parallel-scalp-graph",
            )
            logging.info("Parallel scalp graph scheduler started")
    except Exception as exc:
        logging.warning("Parallel scalp graph failed to start: %s", exc)

    ccxt_scheduler = None
    try:
        if exclusive_d or not bool(getattr(settings, "ccxt_universe_scheduler_enabled", True)):
            logging.info("CCXT_UNIVERSE_SCHEDULER_DISABLED | strategy_d_exclusive=%s", exclusive_d)
        else:
            from services.ccxt_universe_scheduler import get_ccxt_universe_scheduler

            ccxt_scheduler = get_ccxt_universe_scheduler()
            await ccxt_scheduler.start()
    except Exception as exc:
        logging.warning("CCXT universe scheduler failed to start: %s", exc)

    runner = EngineRunner(engine)
    try:
        await runner.start(
            monitor_interval=args.interval,
            max_cycles=args.max_cycles,
        )
    finally:
        if parallel_scalp_task is not None:
            parallel_scalp_task.cancel()
            try:
                await parallel_scalp_task
            except (asyncio.CancelledError, Exception):
                pass
        if ccxt_scheduler is not None:
            try:
                await ccxt_scheduler.stop()
            except Exception:
                pass
        if internal_runner is not None:
            try:
                await internal_runner.cleanup()
            except Exception:
                pass


async def run_test_mode(args: argparse.Namespace) -> None:
    """Run in test mode with mock data."""
    logging.info("TEST MODE - Using MemorySaver")
    engine = await create_engine(use_memory=True)
    
    # Use mock symbols for testing (no API calls needed)
    mock_symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]
    
    # Run initial scan with mock symbols
    await engine.run_hourly_scan(initial_symbols=mock_symbols)
    
    # Run a few cycles
    for i in range(args.cycles or 3):
        logging.info(f"\n=== Test Cycle {i+1} ===")
        state = await engine.run_monitor_cycle()
        
        print(f"Symbols: {len(state['symbols'])}")
        print(f"Breakouts: {len([v for v in state['breakout_signals'].values() if v])}")
        for sym, sig in state.get("breakout_signals", {}).items():
            if sig:
                print(f"  {sym}: {sig.direction} @ {sig.entry_price:.4f} "
                      f"RR={sig.risk_reward:.2f} confirmed={sig.confirmed}")
        
        # Stop engine to prevent infinite loop in test mode
        await engine.stop()
        
        await asyncio.sleep(1)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Breakout LangGraph Trading Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Run single hourly scan")
    scan_parser.add_argument("--symbols", type=str, help="Comma-separated symbols (default: auto)")
    scan_parser.add_argument("--memory", action="store_true", help="Use in-memory checkpointer")
    
    # Monitor command
    monitor_parser = subparsers.add_parser("monitor", help="Run continuous monitor loop")
    monitor_parser.add_argument("--interval", type=int, default=20, help="Monitor interval (seconds)")
    monitor_parser.add_argument("--max-cycles", type=int, help="Max cycles (default: infinite)")
    monitor_parser.add_argument("--memory", action="store_true", help="Use in-memory checkpointer")
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Run test cycles with mock data")
    test_parser.add_argument("--cycles", type=int, default=3, help="Number of test cycles")
    
    # Global options
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    return parser.parse_args()


async def main() -> int:
    """Main entry point."""
    # Liveness heartbeat FIRST: write it before any heavy init so the Docker
    # healthcheck (and the panel pulse) sees a fresh engine from second zero
    # of every boot instead of flapping unhealthy during ccxt/market warmup.
    try:
        from graph.workflow import write_heartbeat

        write_heartbeat()
    except Exception:
        pass
    args = parse_args()
    setup_logging(args.log_level)
    
    # Validate required settings
    settings = get_settings()
    missing = []
    if not settings.deepseek_api_key:
        missing.append("DEEPSEEK_API_KEY")
    if not settings.webhook_url:
        missing.append("WEBHOOK_URL")
    if not settings.has_any_exchange_credentials():
        missing.append("EXCHANGE_API_KEY/SECRET (or BINANCE/BYBIT/OKX demo keys)")
    
    if missing and args.command != "test":
        logging.error(f"Missing required environment variables: {', '.join(missing)}")
        logging.error("Copy .env.example to .env and configure")
        return 1
    
    try:
        if args.command == "scan":
            await run_single_scan(args)
        elif args.command == "monitor":
            await run_monitor_loop(args)
        elif args.command == "test":
            await run_test_mode(args)
        else:
            logging.error(f"Unknown command: {args.command}")
            return 1
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
        return 130
    except Exception as e:
        logging.exception(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
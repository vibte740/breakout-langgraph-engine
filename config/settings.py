"""Configuration management using Pydantic BaseSettings."""
from functools import lru_cache
from pathlib import Path
from typing import Literal
import os

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_env_files() -> tuple[Path, ...]:
    """Resolve readable env files in priority order (later overrides earlier)."""
    root_dir = Path(__file__).resolve().parents[1]
    candidates = [
        Path("/app/scanner.env"),
        Path("/root/crypto-market-scanner/.env"),
        root_dir / ".env",
    ]
    readable: list[Path] = []
    for p in candidates:
        try:
            if p.exists() and os.access(p, os.R_OK):
                readable.append(p)
        except OSError:
            continue
    return tuple(readable) or (root_dir / ".env",)


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=_resolve_env_files(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Exchange Configuration
    exchange_id: str = Field(default="bybit", description="CCXT exchange ID")
    exchange_api_key: str = Field(default="", description="Exchange API key")
    exchange_api_secret: str = Field(default="", description="Exchange API secret")
    exchange_password: str = Field(default="", description="Exchange password (if needed)")
    exchange_sandbox: bool = Field(default=False, description="Use sandbox/testnet")
    exchange_market_type: Literal["spot", "swap", "future", "option"] = Field(
        default="swap", description="Market type: spot or swap (perpetual)"
    )

    # OpenRouter Configuration
    openrouter_api_key: str = Field(
        default="",
        description="OpenRouter API key (falls back to HERMES_CUSTOM_*_API_KEY)"
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", description="OpenRouter base URL"
    )
    openrouter_model: str = Field(
        default="anthropic/claude-3.5-sonnet", description="Model for AI gatekeeper"
    )
    openrouter_timeout: float = Field(default=5.0, description="LLM request timeout (seconds)")

    # Webhook Configuration
    webhook_url: str = Field(default="", description="External trading bot webhook URL")
    webhook_secret: str = Field(default="", description="Webhook HMAC secret")
    webhook_timeout: float = Field(default=3.0, description="Webhook request timeout (seconds)")
    webhook_max_retries: int = Field(default=3, description="Max webhook retry attempts")
    webhook_retry_delay: float = Field(default=0.5, description="Base retry delay (seconds)")

    # Risk Parameters
    risk_per_trade_pct: float = Field(default=1.0, description="Risk per trade as % of equity")
    atr_period: int = Field(default=14, description="ATR calculation period")
    atr_multiplier_sl: float = Field(default=1.5, description="ATR multiplier for Stop Loss")
    atr_multiplier_tp: float = Field(default=3.0, description="ATR multiplier for Take Profit")
    min_risk_reward: float = Field(default=2.0, description="Minimum risk:reward ratio")
    breakout_lookback: int = Field(default=20, description="Donchian channel lookback period")
    volume_spike_multiplier: float = Field(default=2.0, description="Volume spike threshold multiplier")
    max_concurrent_positions: int = Field(default=5, description="Max concurrent open positions")

    # Scanner Configuration
    scan_interval_minutes: int = Field(default=60, description="Hourly trending scan interval")
    monitor_interval_seconds: int = Field(default=60, description="Monitor loop interval")
    iteration_seconds: int = Field(default=60, description="Per-coin loop iteration interval (seconds)")
    per_coin_max_concurrency: int = Field(default=5, description="Max concurrent per-coin LangGraph evaluations")
    webhook_cooldown_seconds: int = Field(default=900, description="Cooldown per coin thread_id between webhook dispatches")
    default_leverage: int = Field(default=5, description="Default perpetual leverage")
    margin_mode: str = Field(default="isolated", description="Perpetual margin mode (isolated/cross)")
    top_trending_limit: int = Field(default=20, description="Number of trending coins to monitor")
    min_24h_volume_usd: float = Field(default=5_000_000, description="Minimum 24h volume in USD")
    min_market_cap_usd: float = Field(default=500_000_000.0, description="Minimum coin market cap in USD ($500M)")

    # Timeframes
    primary_timeframe: str = Field(default="15m", description="Primary analysis timeframe")
    confirmation_timeframe: str = Field(default="1h", description="Confirmation timeframe")

    # Persistence
    checkpoint_db: str = Field(default="breakout_checkpoints.sqlite", description="SQLite checkpoint database")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    # Supertrend Scanner Configuration
    super_trend_period: int = Field(default=10, description="Supertrend ATR period")
    super_trend_multiplier: float = Field(default=3.0, description="Supertrend multiplier")
    super_trend_timeframe: str = Field(default="15m", description="Supertrend timeframe")
    super_trend_tp1_pct: float = Field(default=0.12, description="TP1 percentage (12%)")
    super_trend_tp2_pct: float = Field(default=0.16, description="TP2 percentage (16%)")
    super_trend_sl_pct: float = Field(default=0.075, description="SL percentage (7.5%)")
    super_trend_scan_interval: int = Field(default=300, description="Supertrend scan interval seconds")

    # Multi-Exchange Demo Configuration (Binance, Bybit, OKX)
    enabled_exchanges: str = Field(
        default="binance,bybit,okx",
        description="Comma-separated enabled exchanges",
    )
    demo_only: bool = Field(default=True, description="Enforce demo/sandbox trading")

    binance_demo_enabled: bool = Field(default=True)
    binance_demo_api_key: str = Field(default="")
    binance_demo_api_secret: str = Field(default="")
    binance_demo_futures_base_url: str = Field(default="https://testnet.binancefuture.com")
    binance_demo_base_url: str = Field(default="https://demo-fapi.binance.com")

    bybit_demo_enabled: bool = Field(default=True)
    bybit_demo_execution_enabled: bool = Field(default=True)
    bybit_demo_api_key: str = Field(default="")
    bybit_demo_api_secret: str = Field(default="")
    bybit_demo_base_url: str = Field(default="https://api-demo.bybit.com")

    okx_demo_enabled: bool = Field(default=True)
    okx_demo_execution_enabled: bool = Field(default=True)
    okx_demo_api_key: str = Field(default="")
    okx_demo_api_secret: str = Field(default="")
    okx_demo_passphrase: str = Field(default="")
    okx_demo_base_url: str = Field(default="https://www.okx.com")

    # Telegram & Database Paths
    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")
    trade_db_path: str = Field(default="/data/trade.db")
    scanner_db_path: str = Field(default="/scanner_data/momentum.db")

    @model_validator(mode="after")
    def resolve_openrouter_key(self) -> "Settings":
        """Fall back to Hermes 9router API keys if OpenRouter key not set."""
        if not self.openrouter_api_key:
            # Try Hermes 9router environment variables in priority order
            for env_var in [
                "HERMES_CUSTOM_185_176_254_221_20128_API_KEY",
                "HERMES_CUSTOM_127_0_0_1_20129_API_KEY",
                "HERMES_CUSTOM_127_0_0_1_20128_API_KEY",
            ]:
                value = os.getenv(env_var)
                if value and value != "***":
                    self.openrouter_api_key = value
                    break
        return self

    @field_validator("risk_per_trade_pct", "atr_multiplier_sl", "atr_multiplier_tp", "min_risk_reward")
    @classmethod
    def validate_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Must be positive")
        return v

    @field_validator("breakout_lookback", "atr_period", "top_trending_limit")
    @classmethod
    def validate_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Must be positive integer")
        return v

    @field_validator("exchange_market_type")
    @classmethod
    def validate_market_type(cls, v: str) -> str:
        if v not in ("spot", "swap", "future", "option"):
            raise ValueError("Invalid market type")
        return v

    def get_enabled_exchanges(self) -> list[str]:
        """Return ordered list of enabled exchange IDs."""
        raw = [x.strip().lower() for x in self.enabled_exchanges.split(",") if x.strip()]
        flags = {
            "binance": self.binance_demo_enabled,
            "bybit": self.bybit_demo_enabled,
            "okx": self.okx_demo_enabled,
        }
        return [ex for ex in raw if flags.get(ex, True)]

    def has_any_exchange_credentials(self) -> bool:
        """Check whether legacy single-exchange or any demo exchange credentials exist."""
        if self.exchange_api_key and self.exchange_api_secret:
            return True
        return any([
            bool(self.binance_demo_api_key and self.binance_demo_api_secret),
            bool(self.bybit_demo_api_key and self.bybit_demo_api_secret),
            bool(self.okx_demo_api_key and self.okx_demo_api_secret and self.okx_demo_passphrase),
        ])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export for convenience
settings = get_settings()
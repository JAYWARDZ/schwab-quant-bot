from datetime import datetime, timezone
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from schwab_bot.config import (
    AccountMode,
    BotConfig,
    TradingStage,
    VenueClass,
    classify_venue,
    commission_for_venue,
)
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)


def test_venue_classification_and_schwab_commissions():
    for exch in ("NASDAQ", "NYSE", "ARCA", "AMEX", "IEX", "BATS", "TXSE"):
        assert classify_venue(exch) == VenueClass.NATIONAL_EXCHANGE
        assert commission_for_venue(exch) == 0.0
    for otc in ("OTC", "OTCQX", "OTCQB", "PINK", None, ""):
        assert commission_for_venue(otc) == 6.95


def test_venue_classification_distinguishes_otc_and_unknown():
    assert classify_venue("nasdaq") == VenueClass.NATIONAL_EXCHANGE
    assert classify_venue("OTCQX") == VenueClass.OTC
    assert classify_venue("pink") == VenueClass.OTC
    assert classify_venue(None) == VenueClass.UNKNOWN
    assert classify_venue("") == VenueClass.UNKNOWN
    assert classify_venue("SOMETHING_ELSE") == VenueClass.UNKNOWN
    assert commission_for_venue("SOMETHING_ELSE") == 6.95


def test_bot_config_spec_defaults_and_invariants():
    cfg = BotConfig()
    assert cfg.stage == TradingStage.BACKTEST
    assert cfg.mode == AccountMode.OPTION_A_CASH_T1
    assert cfg.max_price == 8.00
    assert cfg.primary_min_price == 6.00
    assert cfg.target_slots == 10
    assert cfg.min_slot_notional == 200.0
    assert cfg.pdt_unlock_floor == 25500.0
    assert cfg.pdt_hard_floor == 25000.0
    assert cfg.max_leverage == 1.0
    assert cfg.daily_max_loss_pct == 0.02
    assert cfg.max_spread_pct == 0.015
    assert cfg.min_reward_to_cost_ratio == 2.5
    assert cfg.max_quote_age_ms == 5000
    assert cfg.max_active_symbols == 50
    assert cfg.eod_flat_et == "15:55"
    assert cfg.max_exit_slippage_pct == 0.005
    assert cfg.schwab_max_req_per_min == 100


def test_bot_config_rejects_unsafe_invariants():
    with pytest.raises(ValidationError):
        BotConfig(max_leverage=1.5)
    with pytest.raises(ValidationError):
        BotConfig(pdt_unlock_floor=24999.99)
    with pytest.raises(ValidationError):
        BotConfig(schwab_max_req_per_min=121)


def _sample_event(
    event_type: DecisionEventType,
    *,
    symbol: str = "XYZ",
    strategy: str = "vwap_pullback",
    passed: bool = True,
    venue: str = "NASDAQ",
    venue_commission: float = 0.0,
) -> TradeExplanation:
    return TradeExplanation(
        ts_utc=datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc),
        symbol=symbol,
        venue=venue,
        strategy=strategy,
        params_hash="abc123",
        event_type=event_type,
        shares=30,
        limit_price=6.85,
        reason_summary="Price pulled back to VWAP ($6.84) with 2.4x RVOL and EMA9 > EMA21",
        indicators={"vwap": 6.84, "rvol": 2.4, "ema9": 6.91, "ema21": 6.80},
        cost_check=CostCheckSnapshot(
            bid=6.83,
            ask=6.85,
            spread_dollars=0.02,
            spread_pct=0.0029,
            venue_commission=venue_commission,
            round_trip_cost=0.60,
            expected_gross_profit=5.10,
            reward_to_cost_ratio=8.5,
            passed=passed,
        ),
        mode=AccountMode.OPTION_A_CASH_T1,
        settled_cash=1794.50,
        slot_label="3/10",
        weekly_net_pnl=42.10,
    )


def test_plain_english_narrative_and_persistent_store(tmp_path: Path):
    store = ExplanationStore(tmp_path / "exp.db", tmp_path / "exp.jsonl")
    ev = _sample_event(DecisionEventType.ENTRY_FILLED)
    saved = store.record(ev)
    assert "BUY 30 sh XYZ @ $6.85" in saved.narrative
    assert "NASDAQ" in saved.narrative and "8.5x" in saved.narrative and "Slot 3/10" in saved.narrative
    loaded = store.query(symbol="XYZ")
    assert len(loaded) == 1 and loaded[0].narrative == saved.narrative
    assert (tmp_path / "exp.jsonl").read_text().strip() != ""


def test_all_event_types_render_distinct_narratives_and_store_queries(tmp_path: Path):
    db_path = tmp_path / "exp.db"
    jsonl_path = tmp_path / "exp.jsonl"
    store = ExplanationStore(db_path, jsonl_path)

    narratives: dict[DecisionEventType, str] = {}
    for idx, event_type in enumerate(DecisionEventType):
        passed = not event_type.name.startswith("SKIPPED_")
        venue = "OTCQX" if event_type == DecisionEventType.SKIPPED_COST_GATE else "NASDAQ"
        comm = 6.95 if venue == "OTCQX" else 0.0
        ev = _sample_event(
            event_type,
            symbol="XYZ" if idx % 2 == 0 else "ABCD",
            strategy="vwap_pullback" if idx < 4 else "orb_breakout",
            passed=passed,
            venue=venue,
            venue_commission=comm,
        )
        narratives[event_type] = format_plain_english_narrative(ev)
        assert "Slot 3/10" in narratives[event_type]
        assert "OPTION_A_CASH_T1" in narratives[event_type]
        assert "8.5x" in narratives[event_type]
        assert "0.29%" in narratives[event_type] or "spread" in narratives[event_type].lower()
        store.record(ev)

    assert len(set(narratives.values())) == len(DecisionEventType)

    reopened = ExplanationStore(db_path, jsonl_path)
    assert len(reopened.query(limit=200)) == len(DecisionEventType)
    assert len(reopened.query(symbol="XYZ")) == 4
    assert len(reopened.query(strategy="orb_breakout")) == 4
    assert len(reopened.query(symbol="XYZ", strategy="orb_breakout", limit=1)) == 1


def test_gitignore_excludes_secrets_tokens_databases_and_data_dir():
    project_root = Path(__file__).resolve().parents[1]
    gitignore_path = project_root / ".gitignore"
    assert gitignore_path.exists()
    patterns = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert {".env", "*.db", "*.jsonl", "*.parquet", "schwab_token.json", "*_token.json", "data/"} <= patterns

    import shutil
    import subprocess

    if shutil.which("git") is not None:
        in_repo = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if in_repo.returncode == 0 and in_repo.stdout.strip() == "true":
            sample_paths = [
                "schwab_token.json",
                "custom_token.json",
                "data/schwab_token.json",
                ".env",
                "paper.db",
                "bars.parquet",
            ]
            check = subprocess.run(
                ["git", "check-ignore", *sample_paths],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=False,
            )
            ignored = set(check.stdout.splitlines())
            assert set(sample_paths) <= ignored


def test_load_dotenv_file_parses_safely_without_clobbering_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from schwab_bot.config import load_dotenv_file

    missing = load_dotenv_file(tmp_path / "does_not_exist.env")
    assert missing == {}

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "   ",
                "POLYGON_API_KEY=poly_from_file",
                "export DATABENTO_API_KEY='db_from_file'",
                'SCHWAB_CALLBACK_URL="https://127.0.0.1:8182"',
                "EMPTY_KEY=",
                "MALFORMED_LINE_WITHOUT_EQUALS",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("POLYGON_API_KEY", "already_in_env")
    monkeypatch.setenv("DATABENTO_API_KEY", "cleanup_sentinel")
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.setenv("SCHWAB_CALLBACK_URL", "cleanup_sentinel")
    monkeypatch.delenv("SCHWAB_CALLBACK_URL", raising=False)
    monkeypatch.setenv("EMPTY_KEY", "cleanup_sentinel")
    monkeypatch.delenv("EMPTY_KEY", raising=False)

    loaded = load_dotenv_file(env_file)
    assert loaded["DATABENTO_API_KEY"] == "db_from_file"
    assert loaded["SCHWAB_CALLBACK_URL"] == "https://127.0.0.1:8182"
    assert "POLYGON_API_KEY" not in loaded
    assert os.environ["POLYGON_API_KEY"] == "already_in_env"
    assert os.environ["DATABENTO_API_KEY"] == "db_from_file"
    assert os.environ["SCHWAB_CALLBACK_URL"] == "https://127.0.0.1:8182"

    loaded_override = load_dotenv_file(env_file, override=True)
    assert loaded_override["POLYGON_API_KEY"] == "poly_from_file"
    assert os.environ["POLYGON_API_KEY"] == "poly_from_file"


def test_cli_main_autoloads_dotenv_only_when_invoked_as_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys
    from schwab_bot.cli import main

    env_file = tmp_path / "custom.env"
    env_file.write_text("TEST_DOTENV_MARKER=loaded_by_cli\n", encoding="utf-8")
    monkeypatch.setenv("SCHWAB_BOT_ENV_FILE", str(env_file))
    monkeypatch.delenv("SCHWAB_BOT_DISABLE_DOTENV", raising=False)
    monkeypatch.setenv("TEST_DOTENV_MARKER", "cleanup_sentinel")
    monkeypatch.delenv("TEST_DOTENV_MARKER", raising=False)

    # Explicit argv (test calls) must NOT auto-load .env
    rc_explicit = main(["scan", "--source", "synthetic", "--data-dir", str(tmp_path / "d1")])
    assert rc_explicit == 0
    assert "TEST_DOTENV_MARKER" not in os.environ

    # Process invocation (argv=None) DOES auto-load SCHWAB_BOT_ENV_FILE
    monkeypatch.setattr(
        sys,
        "argv",
        ["bot", "scan", "--source", "synthetic", "--data-dir", str(tmp_path / "d2")],
    )
    rc_proc = main(None)
    assert rc_proc == 0
    assert os.environ.get("TEST_DOTENV_MARKER") == "loaded_by_cli"


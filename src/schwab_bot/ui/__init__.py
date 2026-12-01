"""Local Streamlit/Plotly interactive explainer dashboard and pure viewmodels."""

from schwab_bot.ui.viewmodels import (
    build_graduation_checklist,
    build_paper_ops_snapshot,
    build_scanner_rows,
    build_strategy_chart_figure,
    build_sweep_comparison_rows,
    build_watchlist_rows,
    build_weekly_return_figure,
)

__all__ = [
    "build_graduation_checklist",
    "build_paper_ops_snapshot",
    "build_scanner_rows",
    "build_strategy_chart_figure",
    "build_sweep_comparison_rows",
    "build_watchlist_rows",
    "build_weekly_return_figure",
]

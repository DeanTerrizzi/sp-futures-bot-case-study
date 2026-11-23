"""Performance statistics and an HTML report."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(trades: pd.DataFrame, start_equity: float) -> dict:
    t = trades[trades["taken"].astype(bool)] if len(trades) else trades
    out = {"signals": len(trades), "trades": len(t)}
    if len(t) == 0:
        return out
    pnl = t["pnl"].astype(float)
    eq = start_equity + pnl.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[start_equity], eq.values]))[1:]
    dd = eq.values - peak
    days = pd.to_datetime(t["exit_time"].astype(str), utc=True).dt.tz_convert("America/New_York").dt.date
    daily = pnl.groupby(days.values).sum()
    gross_win, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    out.update({
        "net_pnl": pnl.sum(),
        "return_pct": pnl.sum() / start_equity * 100,
        "win_rate": (pnl > 0).mean() * 100,
        "avg_r": t["r_multiple"].mean(),
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else float("inf"),
        "max_drawdown": dd.min(),
        "max_drawdown_pct": (dd / peak).min() * 100,
        "sharpe": daily.mean() / daily.std() * np.sqrt(252) if len(daily) > 2 and daily.std() > 0 else float("nan"),
        "trading_days": len(daily),
        "final_equity": eq.iloc[-1],
    })
    return out


def by_strategy(trades: pd.DataFrame, col: str = "strategy") -> pd.DataFrame:
    """Per strategy (or per `col`, e.g. "window": overnight vs. day)."""
    if not len(trades):
        return pd.DataFrame()
    g = trades.groupby(col)
    t = trades[trades["taken"].astype(bool)].groupby(col)
    return pd.DataFrame({
        "signals": g.size(), "all_signals_avgR": g["r_multiple"].mean().round(3),
        "all_signals_win%": (g["r_multiple"].apply(lambda r: (r > 0).mean()) * 100).round(1),
        "taken": t.size(), "taken_avgR": t["r_multiple"].mean().round(3), "taken_pnl": t["pnl"].sum().round(2),
    }).fillna(0)


def format_summary(s: dict, title: str) -> str:
    if s.get("trades", 0) == 0:
        return f"== {title} ==\n  signals: {s.get('signals', 0)}   trades taken: 0"
    return (f"== {title} ==\n"
            f"  signals tracked : {s['signals']}    trades taken: {s['trades']}  over {s['trading_days']} days\n"
            f"  net P&L         : ${s['net_pnl']:+,.2f}  ({s['return_pct']:+.2f}%)   final equity ${s['final_equity']:,.2f}\n"
            f"  win rate        : {s['win_rate']:.1f}%    avg trade {s['avg_r']:+.3f}R    profit factor {s['profit_factor']:.2f}\n"
            f"  max drawdown    : ${s['max_drawdown']:,.2f}  ({s['max_drawdown_pct']:.2f}%)    Sharpe (daily) {s['sharpe']:.2f}")


def _svg_curve(curves: dict[str, list[float]], w=760, h=260) -> str:
    vals = [v for c in curves.values() for v in c]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1
    colors = ["var(--a)", "var(--b)"]
    parts = []
    for k, (name, c) in enumerate(curves.items()):
        if len(c) < 2:
            continue
        pts = " ".join(f"{j / (len(c) - 1) * w:.1f},{h - (v - lo) / span * h:.1f}" for j, v in enumerate(c))
        parts.append(f'<polyline fill="none" stroke="{colors[k % 2]}" stroke-width="2" points="{pts}"/>')
    legend = " ".join(f'<span style="color:{colors[k % 2]}">&#9632; {html.escape(n)}</span>'
                      for k, n in enumerate(curves))
    return (f'<p>{legend}</p><svg viewBox="0 0 {w} {h}" width="100%" preserveAspectRatio="none" '
            f'style="max-height:300px">{"".join(parts)}</svg><p class="muted">${lo:,.0f} – ${hi:,.0f}</p>')


def write_html(path: str | Path, sections: list[tuple[str, dict, pd.DataFrame, pd.DataFrame]], start_equity: float) -> Path:
    """sections: (title, summary, by_strategy_df, trades_df)"""
    curves = {}
    body = []
    for title, s, strat, trades in sections:
        t = trades[trades["taken"].astype(bool)] if len(trades) else trades
        curves[title] = [start_equity] + list(start_equity + t["pnl"].cumsum()) if len(t) else [start_equity]
        rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{v:,.2f}</td></tr>" if isinstance(v, float)
                       else f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>" for k, v in s.items())
        body.append(f"<h2>{html.escape(title)}</h2><table>{rows}</table>"
                    f"<h3>By strategy</h3>{strat.to_html(border=0) if len(strat) else ''}")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MES Bot Report</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--a:#2563eb;--b:#d97706}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--muted:#999;--line:#333;--a:#60a5fa;--b:#fbbf24}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:820px;margin:auto;padding:16px}}
table{{border-collapse:collapse;margin:8px 0;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.muted{{color:var(--muted);font-size:13px}}div.scroll{{overflow-x:auto}}
</style></head><body><h1>MES Bot Report</h1>
<p class="muted">Backtest/paper results are simulated with assumed slippage and commissions. Past performance does not predict future results.</p>
<h2>Equity</h2>{_svg_curve(curves)}<div class="scroll">{''.join(body)}</div></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)
    return path

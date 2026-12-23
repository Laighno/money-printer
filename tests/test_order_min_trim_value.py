"""Orders below ``min_order_value`` are skipped; full exits are not.

2026-11-02: the live account (国金, 万1 with a ¥5 minimum per fill) averaged
¥3.8k per fill over 6/1-10/30, so the ¥5 minimum was ~13bp per side and the
largest trading cost. The rank 30-100 "减半仓" rule produced 445 orders at a
¥1.85k median. Small partial sells now hold instead; full exits (清仓) still
go out.

2026-12-23: that first cut only gated partial sells, so 12/22-23 still had
21 small fills (17 below ¥5k; ¥105 commission vs ¥8.2 at pure 万1). The same
floor now also gates 买入/加仓. Full exits remain ungated because selling the
position is the risk decision, not an optional rebalance.
"""

from __future__ import annotations

import pandas as pd
import pytest


def _recs(codes_excess: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"code": c, "name": c, "predicted_excess": ex}
         for c, ex in codes_excess.items()]
    )


def _scored(ranked: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"code": c, "name": c, "_rank": r} for c, r in ranked.items()]
    )


@pytest.fixture()
def account():
    return {
        "total_assets": 150000.0,
        "cash_available": 25000.0,
        "market_value": 125000.0,
        "target_position_pct": 0.85,
        "hard_single_weight": 0.40,
        "rebalance_tolerance": 0.02,
    }


def _run(monkeypatch, account, holdings, recs, ranked, closes):
    from scripts import daily_report
    monkeypatch.setattr(daily_report, "_latest_closes", lambda codes: closes)
    return daily_report.generate_order_list(holdings, account, recs, _scored(ranked))


def test_small_half_trim_is_skipped(monkeypatch, account):
    """Rank 30-100 with half the position worth < ¥5k: hold, no order."""
    holdings = [{"code": "000009", "shares": 600, "avg_cost": 10.0, "name": "x"}]
    orders, _ = _run(monkeypatch, account, holdings, _recs({"000001": 5.0}),
                     {"000001": 1, "000009": 50}, {"000001": 10.0, "000009": 10.0})
    assert not [o for o in orders if o["code"] == "000009"]


def test_large_half_trim_still_emitted(monkeypatch, account):
    """Half of a ¥12k position (~¥5.9k) clears the threshold."""
    holdings = [{"code": "000009", "shares": 1200, "avg_cost": 10.0, "name": "x"}]
    orders, _ = _run(monkeypatch, account, holdings, _recs({"000001": 5.0}),
                     {"000001": 1, "000009": 50}, {"000001": 10.0, "000009": 10.0})
    trims = [o for o in orders if o["code"] == "000009"]
    assert len(trims) == 1 and trims[0]["action"] == "减仓"
    assert trims[0]["shares"] == 600


def test_small_full_exit_not_gated(monkeypatch, account):
    """Rank > 100 clears the position however small it is."""
    holdings = [{"code": "000009", "shares": 100, "avg_cost": 10.0, "name": "x"}]
    orders, _ = _run(monkeypatch, account, holdings, _recs({"000001": 5.0}),
                     {"000001": 1, "000009": 300}, {"000001": 10.0, "000009": 10.0})
    exits = [o for o in orders if o["code"] == "000009"]
    assert len(exits) == 1 and exits[0]["action"] == "清仓"


def test_small_overweight_trim_skipped(monkeypatch, account):
    """Pass-1 trim of a top-N name by < ¥5k is skipped."""
    # Target = hard cap 0.40 × 150k = 60k; hold 64k -> ~¥4k trim (> 2% tolerance).
    holdings = [{"code": "000001", "shares": 6400, "avg_cost": 10.0, "name": "a"}]
    orders, _ = _run(monkeypatch, account, holdings,
                     _recs({"000001": 3.0, "000002": 3.0}),
                     {"000001": 1, "000002": 2}, {"000001": 10.0, "000002": 10.0})
    assert not [o for o in orders if o["code"] == "000001" and o["cost"] < 0]


def test_small_new_buy_is_skipped(monkeypatch, account):
    """A new position below ¥5k is skipped — the 12/23 extension."""
    account = dict(account, total_assets=30000.0, cash_available=30000.0,
                   market_value=0.0)
    orders, _ = _run(monkeypatch, account, [], _recs({"000001": 3.0, "000002": 3.0,
                                                      "000003": 3.0, "000004": 3.0,
                                                      "000005": 3.0, "000006": 3.0}),
                     {f"00000{i}": i for i in range(1, 7)},
                     {f"00000{i}": 10.0 for i in range(1, 7)})
    assert not [o for o in orders if o["cost"] > 0]


def test_large_buy_is_still_emitted(monkeypatch, account):
    """A large new position clears the floor and is still bought."""
    orders, _ = _run(monkeypatch, account, [], _recs({"000001": 3.0}),
                     {"000001": 1}, {"000001": 10.0})
    buys = [o for o in orders if o["cost"] > 0]
    assert len(buys) == 1
    assert buys[0]["cost"] >= 5000


def test_budget_scaled_buy_below_floor_is_skipped(monkeypatch):
    """A buy shrunk below ¥5k by the cash budget must not leak out either."""
    account = {
        "total_assets": 100000.0,
        "cash_available": 4500.0,
        "market_value": 0.0,
        "target_position_pct": 0.85,
        "hard_single_weight": 0.40,
        "rebalance_tolerance": 0.02,
    }
    orders, _ = _run(monkeypatch, account, [], _recs({"000001": 3.0}),
                     {"000001": 1}, {"000001": 10.0})
    assert not [o for o in orders if o["cost"] > 0]


def test_threshold_overridable(monkeypatch, account):
    """min_trim_value=0 (legacy alias) restores the old behaviour."""
    account = dict(account, min_trim_value=0)
    holdings = [{"code": "000009", "shares": 600, "avg_cost": 10.0, "name": "x"}]
    orders, _ = _run(monkeypatch, account, holdings, _recs({"000001": 5.0}),
                     {"000001": 1, "000009": 50}, {"000001": 10.0, "000009": 10.0})
    assert [o for o in orders if o["code"] == "000009"]

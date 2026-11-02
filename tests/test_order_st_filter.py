"""ST / 退市整理 names are never bought, and held ones are cleared.

2026-11-02: 联创光电 (600363) became ST联光 on 9/30. Nothing in the order
path looked at the name, so from 10/8 the model ranked it #1/800 and the plan
kept emitting 加仓 while the stock sat at -70%.
"""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture()
def account():
    return {
        "total_assets": 150000.0,
        "cash_available": 50000.0,
        "market_value": 100000.0,
        "target_position_pct": 0.85,
        "hard_single_weight": 0.40,
        "rebalance_tolerance": 0.02,
    }


def _run(monkeypatch, account, holdings, recs, ranked):
    from scripts import daily_report
    codes = {h["code"] for h in holdings} | {r["code"] for r in recs}
    monkeypatch.setattr(daily_report, "_latest_closes",
                        lambda _: {c: 10.0 for c in codes})
    scored = pd.DataFrame([{"code": c, "_rank": r} for c, r in ranked.items()])
    return daily_report.generate_order_list(holdings, account, pd.DataFrame(recs), scored)


@pytest.mark.parametrize("name,expected", [
    ("ST联光", True), ("*ST金科", True), ("S*ST前锋", True), ("退市海越", True),
    ("联创光电", False), ("TCL科技", False), ("", False), (None, False),
])
def test_is_st_name(name, expected):
    from scripts.daily_report import _is_st_name
    assert _is_st_name(name) is expected


def test_st_rec_is_not_bought(monkeypatch, account):
    recs = [{"code": "600363", "name": "ST联光", "predicted_excess": 8.0},
            {"code": "000001", "name": "平安银行", "predicted_excess": 3.0}]
    orders, _ = _run(monkeypatch, account, [], recs, {"600363": 1, "000001": 2})
    assert not [o for o in orders if o["code"] == "600363"]
    assert [o for o in orders if o["code"] == "000001" and o["cost"] > 0]


def test_held_st_in_top_n_is_cleared(monkeypatch, account):
    """The 10/8 case: held ST name ranked #1 must be sold, not topped up."""
    holdings = [{"code": "600363", "name": "ST联光", "shares": 600, "avg_cost": 29.74}]
    recs = [{"code": "600363", "name": "联创光电", "predicted_excess": 8.0}]
    orders, _ = _run(monkeypatch, account, holdings, recs, {"600363": 1})
    mine = [o for o in orders if o["code"] == "600363"]
    assert len(mine) == 1
    assert mine[0]["action"] == "清仓" and mine[0]["shares"] == 600


def test_held_st_without_rank_is_cleared(monkeypatch, account):
    """Dropped from the index (rank None) must not mean silent hold."""
    holdings = [{"code": "600363", "name": "ST联光", "shares": 600, "avg_cost": 29.74}]
    recs = [{"code": "000001", "name": "平安银行", "predicted_excess": 3.0}]
    orders, _ = _run(monkeypatch, account, holdings, recs, {"000001": 1})
    mine = [o for o in orders if o["code"] == "600363"]
    assert len(mine) == 1 and mine[0]["action"] == "清仓"


def test_small_st_exit_not_gated_by_min_trim(monkeypatch, account):
    holdings = [{"code": "600363", "name": "ST联光", "shares": 100, "avg_cost": 29.74}]
    recs = [{"code": "000001", "name": "平安银行", "predicted_excess": 3.0}]
    orders, _ = _run(monkeypatch, account, holdings, recs, {"000001": 1, "600363": 50})
    assert [o for o in orders if o["code"] == "600363" and o["action"] == "清仓"]

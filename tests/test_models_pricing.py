"""Exact spend arithmetic (plan 6.4).

Expected values are derived by hand from the published per-1M-token rates
(1 USD/Mtok == 1000 nano-USD per token), not from the implementation.
"""

from __future__ import annotations

import itertools
from decimal import Decimal
from pathlib import Path

import pytest

from dungeon_gourmet.config import PriceTable
from dungeon_gourmet.models.base import Usage
from dungeon_gourmet.models.pricing import (
    PricingError,
    cost_nanousd,
    load_price,
    reservation_nanousd,
    usd,
    usd_to_nanousd,
)


@pytest.fixture(scope="module")
def luna() -> PriceTable:
    return load_price("gpt-6-luna")


def _table(**rates: str) -> PriceTable:
    base = {
        "input_per_mtok": "0",
        "cached_input_per_mtok": "0",
        "cache_write_30m_per_mtok": "0",
        "output_per_mtok": "0",
    }
    base.update(rates)
    return PriceTable(model="t", checked_date="2026-11-26", source_url="test", **{k: Decimal(v) for k, v in base.items()})


def test_luna_rates_are_exact_decimals_with_provenance(luna: PriceTable) -> None:
    assert luna.input_per_mtok == Decimal("0.10")
    assert luna.cached_input_per_mtok == Decimal("0.01")
    assert luna.cache_write_30m_per_mtok == Decimal("0.125")
    assert luna.output_per_mtok == Decimal("0.50")
    assert all(
        isinstance(v, Decimal)
        for v in (luna.input_per_mtok, luna.cached_input_per_mtok, luna.cache_write_30m_per_mtok, luna.output_per_mtok)
    )
    assert luna.checked_date == "2026-11-26"
    assert luna.source_url == "https://developers.openai.com/api/docs/models/gpt-6-luna"


def test_mock_entry_is_marked_synthetic(luna: PriceTable) -> None:
    mock = load_price("mock")
    assert "synthetic" in mock.source_url
    assert (mock.input_per_mtok, mock.cached_input_per_mtok, mock.cache_write_30m_per_mtok, mock.output_per_mtok) == (
        luna.input_per_mtok,
        luna.cached_input_per_mtok,
        luna.cache_write_30m_per_mtok,
        luna.output_per_mtok,
    )


def test_unknown_model_has_no_price() -> None:
    with pytest.raises(PricingError, match="no price entry"):
        load_price("gpt-6-luna-mini")


def test_pricing_file_resolves_from_another_working_directory(monkeypatch) -> None:
    monkeypatch.chdir(Path(__file__).parent)  # no configs/ here: falls back to the repo root
    assert not Path("configs/pricing.yaml").exists()
    assert load_price("gpt-6-luna").input_per_mtok == Decimal("0.10")


def test_reservation_matches_plan_figure(luna: PriceTable) -> None:
    # 16384 * $0.10/M + 2048 * $0.50/M = $0.0016384 + $0.001024 = $0.0026624
    n = reservation_nanousd(16384, 2048, luna)
    assert n == 2_662_400
    assert isinstance(n, int)
    assert usd(n) == Decimal("0.0026624")


def test_cost_mixes_uncached_cached_and_output(luna: PriceTable) -> None:
    usage = Usage(input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=250, total_tokens=1300)
    # 800 uncached * 100 + 200 cached * 10 + 300 output * 500
    assert cost_nanousd(usage, luna) == 80_000 + 2_000 + 150_000


def test_reasoning_tokens_are_not_charged_twice(luna: PriceTable) -> None:
    costs = {
        cost_nanousd(Usage(input_tokens=500, output_tokens=400, reasoning_tokens=r), luna) for r in (0, 1, 200, 400)
    }
    assert costs == {500 * 100 + 400 * 500}


def test_cache_write_tokens_use_the_write_rate(luna: PriceTable) -> None:
    usage = Usage(input_tokens=1000, cached_input_tokens=100, cache_write_tokens=400, output_tokens=0)
    # 500 uncached * 100 + 100 cached * 10 + 400 written * 125
    assert cost_nanousd(usage, luna) == 50_000 + 1_000 + 50_000


def test_fractional_nanousd_rounds_up_but_exact_amounts_do_not() -> None:
    table = _table(input_per_mtok="0.0015")  # 1.5 nano-USD per input token
    assert cost_nanousd(Usage(input_tokens=2), table) == 3
    assert cost_nanousd(Usage(input_tokens=3), table) == 5  # 4.5 -> 5
    assert cost_nanousd(Usage(input_tokens=1), _table(output_per_mtok="0.0000001")) == 0
    assert cost_nanousd(Usage(output_tokens=1), _table(output_per_mtok="0.0000001")) == 1  # 1e-4 -> 1
    assert reservation_nanousd(3, 0, table) == 5


def test_reservation_bounds_every_cache_free_usage_within_caps(luna: PriceTable) -> None:
    cap_in, cap_out = 16384, 2048
    reservation = reservation_nanousd(cap_in, cap_out, luna)
    assert cost_nanousd(Usage(input_tokens=cap_in, output_tokens=cap_out), luna) == reservation
    for inp, cached, out in itertools.product((0, 1, 4000, cap_in), (0, 1, 3000), (0, 7, cap_out)):
        if cached > inp:
            continue
        usage = Usage(input_tokens=inp, cached_input_tokens=cached, output_tokens=out, reasoning_tokens=out)
        assert cost_nanousd(usage, luna) <= reservation


def test_many_small_costs_sum_exactly(luna: PriceTable) -> None:
    # 10,000 one-token cached reads: 10 nano-USD each, exactly $0.0001 in total.
    total = sum(cost_nanousd(Usage(input_tokens=1, cached_input_tokens=1), luna) for _ in range(10_000))
    assert total == 100_000
    assert usd(total) == Decimal("0.0001")


@pytest.mark.parametrize(
    "usage",
    [
        Usage(input_tokens=10, cached_input_tokens=11),
        Usage(input_tokens=10, cached_input_tokens=5, cache_write_tokens=6),
        Usage(input_tokens=10, output_tokens=5, reasoning_tokens=6),
        Usage(input_tokens=-1),
    ],
)
def test_inconsistent_usage_is_rejected_not_underpriced(luna: PriceTable, usage: Usage) -> None:
    with pytest.raises(PricingError):
        cost_nanousd(usage, luna)


def test_usd_cap_conversion_is_exact_and_never_rounds_up() -> None:
    assert usd_to_nanousd(Decimal("75.00")) == 75_000_000_000
    assert usd_to_nanousd("1") == 1_000_000_000
    assert usd_to_nanousd(Decimal("0.0000000019")) == 1
    assert usd(usd_to_nanousd(Decimal("5.00"))) == Decimal("5")
    with pytest.raises(PricingError):
        usd_to_nanousd(0.1)  # type: ignore[arg-type]
    with pytest.raises(PricingError):
        usd_to_nanousd(Decimal("-1"))

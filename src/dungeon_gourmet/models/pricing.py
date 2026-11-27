"""Exact monetary arithmetic for the spend ledger (plan section 6.4).

Research rules implemented here:

* Money is integer **nano-USD** (1 USD = 10**9 nano-USD).  Rates are exact
  ``Decimal`` values loaded from ``configs/pricing.yaml``; no floating-point
  value ever enters a cost computation.
* Cost of one response = uncached input x input rate + cached input x cached
  rate + cache-write input x cache-write rate + output x output rate.
  ``output_tokens`` already includes reasoning tokens, so reasoning is **not**
  added a second time.
* Fractions of a nano-USD are rounded **up** (ceiling), so the ledger never
  understates a charge.
* A pre-attempt reservation prices the full working-input cap at the ordinary
  input rate plus the full output cap at the output rate.  For 16,384 input /
  2,048 output tokens at the checked Luna rates this is 2,662,400 nano-USD
  ($0.0026624).  This is a hard upper bound only under the configured
  ``explicit_no_breakpoints`` cache mode (no cache writes); see
  ``reservation_nanousd``.
"""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

from ..config import PriceTable, load_pricing
from .base import Usage

NANO_PER_USD = 10**9
TOKENS_PER_MTOK = 10**6
# USD per 1M tokens -> nano-USD per token: x 10**9 / 10**6.
_RATE_SCALE = Decimal(NANO_PER_USD) / Decimal(TOKENS_PER_MTOK)

DEFAULT_PRICING_PATH = "configs/pricing.yaml"


class PricingError(ValueError):
    """Missing price entry or usage that cannot be priced consistently."""


def _resolve_pricing_path(pricing_path: str | Path) -> Path:
    """Resolve a relative path against the CWD first, then the repository root."""
    p = Path(pricing_path)
    if p.is_absolute() or p.exists():
        return p
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / p
    return candidate if candidate.exists() else p


def load_price(model_name: str, pricing_path: str | Path = DEFAULT_PRICING_PATH) -> PriceTable:
    """Price table for ``model_name`` with its checked date and source URL."""
    path = _resolve_pricing_path(pricing_path)
    if not path.exists():
        raise PricingError(f"pricing file not found: {pricing_path}")
    pricing = load_pricing(path)
    try:
        table = pricing.models[model_name]
    except KeyError:
        raise PricingError(
            f"no price entry for model {model_name!r} in {path} (available: {sorted(pricing.models)})"
        ) from None
    if table.model != model_name:
        raise PricingError(f"price entry key {model_name!r} names a different model {table.model!r}")
    for field in ("input_per_mtok", "cached_input_per_mtok", "cache_write_30m_per_mtok", "output_per_mtok"):
        if getattr(table, field) < 0:
            raise PricingError(f"negative price {field} for {model_name!r}")
    return table


def _ceil_int(amount: Decimal) -> int:
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def exact_cost_nanousd(usage: Usage, price: PriceTable) -> Decimal:
    """Unrounded cost in nano-USD (exact Decimal)."""
    counts = {
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": usage.cached_input_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
    }
    negative = sorted(k for k, v in counts.items() if v < 0)
    if negative:
        raise PricingError(f"negative token counts in usage: {negative}")
    if usage.cached_input_tokens + usage.cache_write_tokens > usage.input_tokens:
        raise PricingError(
            "inconsistent usage: cached + cache-write input tokens exceed input_tokens "
            f"({usage.cached_input_tokens} + {usage.cache_write_tokens} > {usage.input_tokens})"
        )
    if usage.reasoning_tokens > usage.output_tokens:
        raise PricingError(
            "inconsistent usage: reasoning_tokens exceed output_tokens, which already include reasoning"
        )
    per_mtok_total = (
        Decimal(usage.uncached_input_tokens) * price.input_per_mtok
        + Decimal(usage.cached_input_tokens) * price.cached_input_per_mtok
        + Decimal(usage.cache_write_tokens) * price.cache_write_30m_per_mtok
        + Decimal(usage.output_tokens) * price.output_per_mtok
        # reasoning_tokens deliberately absent: already part of output_tokens.
    )
    return per_mtok_total * _RATE_SCALE


def cost_nanousd(usage: Usage, price: PriceTable) -> int:
    """Billed cost of one response in integer nano-USD, rounded up."""
    return _ceil_int(exact_cost_nanousd(usage, price))


def reservation_nanousd(max_input_tokens: int, max_output_tokens: int, price: PriceTable) -> int:
    """Worst-case reservation for one physical attempt, in integer nano-USD.

    Prices the full input cap at the ordinary (uncached) input rate and the
    full output cap at the output rate, as the plan specifies.  Cached reads are
    cheaper than ordinary input, so this bounds every attempt that has no
    cache writes.  A cache write costs more than ordinary input; under the
    configured zero-breakpoint mode none should occur, and a non-zero
    ``cache_write_tokens`` in returned usage is a protocol mismatch to surface.
    """
    if max_input_tokens < 0 or max_output_tokens < 0:
        raise PricingError("token caps must be non-negative")
    total = (
        Decimal(max_input_tokens) * price.input_per_mtok + Decimal(max_output_tokens) * price.output_per_mtok
    ) * _RATE_SCALE
    return _ceil_int(total)


def usd(nanousd: int) -> Decimal:
    """Exact USD value of an integer nano-USD amount."""
    return Decimal(int(nanousd)) / Decimal(NANO_PER_USD)


def usd_to_nanousd(amount: Decimal | str | int) -> int:
    """Convert a USD cap (e.g. ``LimitsConfig.study_usd_cap``) to nano-USD.

    Rounds *down* so a converted cap is never larger than configured.  Floats
    are rejected because they cannot represent most decimal amounts exactly.
    """
    if isinstance(amount, float):
        raise PricingError("USD amounts must be Decimal, str or int, not float")
    value = Decimal(str(amount)) if not isinstance(amount, Decimal) else amount
    if value < 0:
        raise PricingError("USD amount must be non-negative")
    return int((value * NANO_PER_USD).to_integral_value(rounding=ROUND_FLOOR))

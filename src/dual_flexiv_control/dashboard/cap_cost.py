"""Standard API token charges for one DFC model request, in USD."""

from __future__ import annotations

from typing import NamedTuple

# USD per million tokens, checked 2026-12-16.
# https://developers.openai.com/api/docs/models/gpt-6.3-astra
# https://developers.openai.com/api/docs/models/gpt-6.2-astra
# https://developers.openai.com/api/docs/models/gpt-6-astra
# https://developers.openai.com/api/docs/guides/prompt-caching
# https://platform.claude.com/docs/en/about-claude/pricing
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching
_ASTRA = {  # ordinary input, cache read, output
    "gpt-6.3-astra": (8, 0.40, 40),
    "gpt-6.2-astra": (8, 0.40, 40),
    "gpt-6-astra": (10, 1, 50),
}


class CostSummary(NamedTuple):
    usd: float | None = None
    partial: bool = True
    calls: int = 0
    priced: int = 0

    @property
    def label(self) -> str:
        if self.usd is None:
            return "Unavailable"
        amount = "<$0.0001" if self.usd < 0.0001 else f"${self.usd:,.4f}"
        return amount + (" · partial" if self.partial else "")


def _tokens(data, key, default=None):
    if not isinstance(data, dict):
        raise TypeError
    value = data.get(key, default)
    if type(value) is not int or value < 0:
        raise ValueError
    return value


def _writes(data, total_key, split_key, short_key, long_key):
    """DFC uses the default short lifetime unless the provider reports a split."""
    split = data.get(split_key)
    if split is None:
        return _tokens(data, total_key, 0), 0, total_key not in data
    short = _tokens(split, short_key)
    long = _tokens(split, long_key)
    if _tokens(data, total_key, short + long) != short + long:
        raise ValueError
    return short, long, False


def estimate_usd(model: str, usage: dict) -> tuple[float | None, bool]:
    """Return unrounded cost and whether the usage breakdown is incomplete.

    Missing cache counts leave unclassified input at the ordinary rate. Skip
    unpriceable requests when summing a run, and flag the resulting subtotal.
    """
    if not isinstance(model, str):
        return None, True
    provider, _, name = model.rpartition(":")
    try:
        inputs = _tokens(usage, "input_tokens")
        outputs = _tokens(usage, "output_tokens")
        if provider in ("", "openai") and name in _ASTRA:
            details = usage.get("input_tokens_details", {})
            reads = _tokens(details, "cached_tokens", 0)
            short, long, partial = _writes(details, "cache_write_tokens", "cache_write_tokens_details",
                                           "ttl_30m_tokens", "ttl_12h_tokens")
            partial = partial or "cached_tokens" not in details
            # Responses includes both cache buckets in input_tokens. The long
            # context threshold applies to the whole request, including hits.
            ordinary = inputs - reads - short - long
            if ordinary < 0:
                return None, True
            base, read, output = _ASTRA[name]
            if inputs > 272_000:
                base, read, output = base * 2, read * 2, output * 1.5
            cost = base * (ordinary + 1.25 * short + 2.5 * long) + read * reads + output * outputs
        elif provider in ("", "anthropic") and name == "claude-opus-5-5":
            # Messages excludes both cache buckets from input_tokens.
            reads = _tokens(usage, "cache_read_input_tokens", 0)
            short, long, partial = _writes(usage, "cache_creation_input_tokens", "cache_creation",
                                           "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
            partial = partial or "cache_read_input_tokens" not in usage
            cost = 4 * inputs + 0.20 * reads + 5 * short + 8 * long + 20 * outputs
        else:
            return None, True
        return (cost / 1_000_000, partial) if cost else (None, True)
    except (ValueError, TypeError, OverflowError):
        return None, True

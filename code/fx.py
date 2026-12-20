"""Exact dated foreign-exchange conversion for financial event normalization."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TypeAlias

from loader import DatasetBundle, ExchangeRate, LoaderError


RateKey: TypeAlias = tuple[date, str, str]
RateTable: TypeAlias = dict[RateKey, Decimal]


def build_rate_table(rates: tuple[ExchangeRate, ...] | list[ExchangeRate]) -> RateTable:
    """Build an exact-date, exact-direction rate lookup from loaded records."""
    table: RateTable = {}
    for rate in rates:
        key = (rate.rate_date, rate.from_currency, rate.to_currency)
        if key in table:
            raise LoaderError(f"Duplicate exchange rate key: {key}")
        table[key] = rate.rate
    return table


def rate_table_from_bundle(bundle: DatasetBundle) -> RateTable:
    """Build the FX lookup from a validated dataset bundle."""
    return build_rate_table(bundle.exchange_rates)


def convert(
    amount: Decimal,
    from_currency: str,
    to_currency: str,
    settlement_date: date,
    rates: RateTable,
) -> Decimal:
    """Convert using only an exact dated and directed exchange-rate record."""
    if from_currency == to_currency:
        return amount

    key = (settlement_date, from_currency, to_currency)
    try:
        rate = rates[key]
    except KeyError as exc:
        raise LoaderError(
            "Missing exact exchange rate for "
            f"{from_currency}->{to_currency} on {settlement_date.isoformat()}"
        ) from exc
    return amount * rate


def _smoke_test(root: Path) -> None:
    from loader import load_dataset

    bundle = load_dataset(root)
    rates = rate_table_from_bundle(bundle)

    identity_amount = Decimal("123.45")
    assert convert(identity_amount, "USD", "USD", date(2099, 1, 1), rates) == identity_amount

    foreign_event = next(
        event
        for event in bundle.financial_events
        if event.amount is not None
        and event.settlement_date is not None
        and event.currency != bundle.indexes.profiles_by_user_id[event.user_id].home_currency
        and (event.settlement_date, event.currency, bundle.indexes.profiles_by_user_id[event.user_id].home_currency) in rates
    )
    home_currency = bundle.indexes.profiles_by_user_id[foreign_event.user_id].home_currency
    converted = convert(
        foreign_event.amount,
        foreign_event.currency,
        home_currency,
        foreign_event.settlement_date,
        rates,
    )
    expected = foreign_event.amount * rates[
        (foreign_event.settlement_date, foreign_event.currency, home_currency)
    ]
    assert converted == expected

    missing_date = date(2099, 1, 1)
    try:
        convert(Decimal("1"), foreign_event.currency, home_currency, missing_date, rates)
    except LoaderError as exc:
        assert "Missing exact exchange rate" in str(exc)
    else:
        raise AssertionError("Missing exact exchange rate did not raise LoaderError")

    print(f"identity: {identity_amount} USD -> USD")
    print(
        "foreign: "
        f"{foreign_event.event_id} {foreign_event.amount} {foreign_event.currency} "
        f"-> {converted} {home_currency} on {foreign_event.settlement_date}"
    )
    print(f"missing-date failure: confirmed ({missing_date})")


if __name__ == "__main__":
    _smoke_test(Path(__file__).resolve().parents[1])

"""Reusable 90-day cash-flow forecasting and safety checks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Iterable, TypeAlias

from events import EventState, NormalizedEvent, RecurringTemplate
from loader import Profile, Request


FORECAST_DAYS = 90


@dataclass(frozen=True)
class Payment:
    date: date
    amount: Decimal


@dataclass(frozen=True)
class PaymentSchedule:
    payments: tuple[Payment, ...] = ()

    @classmethod
    def none(cls) -> "PaymentSchedule":
        return cls(())


@dataclass(frozen=True)
class SpendingChange:
    event_id: str
    action: str
    amount: Decimal | None = None


@dataclass(frozen=True)
class ScheduledCashEvent:
    event_id: str
    date: date
    amount: Decimal
    direction: str
    category: str
    recurring_template_id: str | None = None


@dataclass(frozen=True)
class FinancialState:
    profile: Profile
    request_date: date
    minimum_balance: Decimal
    starting_balance_after_reservations: Decimal
    reserved_pending_debits: Decimal
    dated_events: dict[date, tuple[ScheduledCashEvent, ...]]
    recurring_events: dict[date, tuple[ScheduledCashEvent, ...]]
    recurring_templates: tuple[RecurringTemplate, ...]
    horizon_end: date


@dataclass(frozen=True)
class SimulationResult:
    start: date
    end: date
    balances: dict[date, Decimal]
    minimum_balance_reached: Decimal
    minimum_balance_date: date
    event_ledger: tuple[ScheduledCashEvent, ...]
    payments: tuple[Payment, ...]

    @property
    def is_safe(self) -> bool:
        return all(balance >= Decimal("0") for balance in self.balances.values())


def _date_range(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def _event_date(event: NormalizedEvent) -> date | None:
    return event.original.settlement_date or event.normalization_date or event.original.event_date


def _signed_amount(event: NormalizedEvent) -> Decimal | None:
    if event.amount is None:
        return None
    return -event.amount if event.original.direction == "debit" else event.amount


def _change_for_template(template: RecurringTemplate, changes: tuple[SpendingChange, ...]) -> SpendingChange | None:
    for change in changes:
        if change.event_id in template.event_ids:
            return change
    return None


def _apply_change(amount: Decimal, change: SpendingChange | None) -> Decimal:
    if change is None:
        return amount
    if change.action == "stop":
        return Decimal("0")
    if change.action == "reduce_to" and change.amount is not None:
        return min(amount, max(Decimal("0"), change.amount))
    return amount


def build_financial_state(
    profile: Profile,
    ledger: EventState,
    templates: list[RecurringTemplate] | tuple[RecurringTemplate, ...],
    request_date: date,
) -> FinancialState:
    horizon_end = request_date + timedelta(days=FORECAST_DAYS - 1)
    pending_reservation = Decimal("0")
    dated_events: dict[date, list[ScheduledCashEvent]] = defaultdict(list)

    confirmed_salary_dates: list[date] = []
    for event in ledger.cash_flow_events:
        original = event.original
        if original.status in {"pending", "scheduled"} and original.direction == "debit":
            if event.amount is not None:
                pending_reservation += event.amount
            continue
        event_date = _event_date(event)
        signed_amount = _signed_amount(event)
        if original.status == "scheduled" and original.category == "salary" and original.direction == "credit" and event_date is not None:
            confirmed_salary_dates.append(event_date)
        if event_date is None or signed_amount is None or not request_date <= event_date <= horizon_end:
            continue
        dated_events[event_date].append(
            ScheduledCashEvent(
                event_id=event.event_id,
                date=event_date,
                amount=signed_amount,
                direction=original.direction,
                category=original.category,
            )
        )

    recurring_events: dict[date, list[ScheduledCashEvent]] = defaultdict(list)
    usable_templates = tuple(template for template in templates if template.user_id == profile.user_id)
    recent_amounts: dict[tuple[str, str, str], list[tuple[date, Decimal]]] = defaultdict(list)
    for event in ledger.cash_flow_events:
        original = event.original
        event_date = _event_date(event)
        if (
            original.status == "settled"
            and event.amount is not None
            and event_date is not None
            and original.direction in {"credit", "debit"}
        ):
            recent_amounts[(original.user_id, original.category, original.direction)].append(
                (event_date, event.amount)
            )
    for amounts in recent_amounts.values():
        amounts.sort(key=lambda item: item[0])

    known_cash_event_keys = {
        (event.date, event.category, event.direction)
        for events in dated_events.values()
        for event in events
    }

    for template in usable_templates:
        if not template.event_dates or template.median_interval_days <= 0:
            continue

        if template.category == "salary":
            if not confirmed_salary_dates:
                continue
            anchor_date = max(confirmed_salary_dates)
            recent = recent_amounts.get((template.user_id, "salary", "credit"), ())
            confirmed_amount = next(
                (event.amount for events in dated_events.values() for event in events
                 if event.category == "salary" and event.direction == "credit" and event.date == anchor_date),
                None,
            )
            projected_amount = confirmed_amount if confirmed_amount is not None else (recent[-1][1] if recent else max(template.amounts))
            projected_date = anchor_date + timedelta(days=template.median_interval_days)
            signed_amount = projected_amount
            while projected_date <= horizon_end:
                if (
                    projected_date >= request_date
                    and (projected_date, "salary", "credit") not in known_cash_event_keys
                ):
                    recurring_events[projected_date].append(
                        ScheduledCashEvent(
                            event_id=template.event_ids[-1],
                            date=projected_date,
                            amount=signed_amount,
                            direction="credit",
                            category="salary",
                            recurring_template_id=template.event_ids[-1],
                        )
                    )
                projected_date += timedelta(days=template.median_interval_days)
            continue

        recent = recent_amounts.get((template.user_id, template.category, template.direction), ())
        recent_window = recent[-6:]
        projected_amount = max(
            (amount for _, amount in recent_window),
            default=max(template.amounts),
        )
        projected_date = template.event_dates[-1] + timedelta(days=template.median_interval_days)
        signed_amount = projected_amount if template.direction == "credit" else -projected_amount
        while projected_date <= horizon_end:
            if (
                projected_date >= request_date
                and (projected_date, template.category, template.direction) not in known_cash_event_keys
            ):
                recurring_events[projected_date].append(
                    ScheduledCashEvent(
                        event_id=template.event_ids[-1],
                        date=projected_date,
                        amount=signed_amount,
                        direction=template.direction,
                        category=template.category,
                        recurring_template_id=template.event_ids[-1],
                    )
                )
            projected_date += timedelta(days=template.median_interval_days)

    return FinancialState(
        profile=profile,
        request_date=request_date,
        minimum_balance=profile.minimum_balance_to_keep,
        starting_balance_after_reservations=profile.current_available_balance - pending_reservation,
        reserved_pending_debits=pending_reservation,
        dated_events={key: tuple(value) for key, value in dated_events.items()},
        recurring_events={key: tuple(value) for key, value in recurring_events.items()},
        recurring_templates=usable_templates,
        horizon_end=horizon_end,
    )


def _payments_by_date(schedule: PaymentSchedule) -> dict[date, tuple[Payment, ...]]:
    grouped: dict[date, list[Payment]] = defaultdict(list)
    for payment in schedule.payments:
        grouped[payment.date].append(payment)
    return {key: tuple(value) for key, value in grouped.items()}


def simulate(
    state: FinancialState,
    start: date,
    schedule: PaymentSchedule,
    changes: tuple[SpendingChange, ...] = (),
) -> SimulationResult:
    if start != state.request_date:
        raise ValueError("simulation must start at the state's request_date")
    payments_by_date = _payments_by_date(schedule)
    balances: dict[date, Decimal] = {}
    ledger: list[ScheduledCashEvent] = []
    balance = state.starting_balance_after_reservations

    template_changes = {
        template.event_ids[-1]: _change_for_template(template, changes)
        for template in state.recurring_templates
    }
    for current_date in _date_range(start, state.horizon_end):
        for event in state.dated_events.get(current_date, ()):
            balance += event.amount
            ledger.append(event)
        for event in state.recurring_events.get(current_date, ()):
            change = template_changes.get(event.recurring_template_id or "")
            amount = _apply_change(abs(event.amount), change)
            applied = amount if event.amount >= 0 else -amount
            applied_event = ScheduledCashEvent(
                event_id=event.event_id,
                date=event.date,
                amount=applied,
                direction=event.direction,
                category=event.category,
                recurring_template_id=event.recurring_template_id,
            )
            balance += applied
            ledger.append(applied_event)
        for payment in payments_by_date.get(current_date, ()):
            balance -= payment.amount
            ledger.append(ScheduledCashEvent("payment", current_date, -payment.amount, "debit", "request"))
        balances[current_date] = balance

    minimum_date, minimum_value = min(balances.items(), key=lambda item: (item[1], item[0]))
    return SimulationResult(
        start=start,
        end=state.horizon_end,
        balances=balances,
        minimum_balance_reached=minimum_value,
        minimum_balance_date=minimum_date,
        event_ledger=tuple(ledger),
        payments=schedule.payments,
    )


def is_safe(simulation: SimulationResult, minimum_balance: Decimal) -> bool:
    return all(balance >= minimum_balance for balance in simulation.balances.values())


def max_safe_today(state: FinancialState, request: Request) -> Decimal:
    upper_bound = max(Decimal("0"), request.requested_amount)
    baseline = simulate(state, request.request_date, PaymentSchedule.none())
    if not is_safe(baseline, state.minimum_balance):
        return Decimal("0")
    available = baseline.balances[request.request_date] - state.minimum_balance
    return min(upper_bound, max(Decimal("0"), available))


def earliest_safe_full_payment(state: FinancialState, request: Request) -> date | None:
    for payment_date in _date_range(request.request_date, state.horizon_end):
        result = simulate(
            state,
            request.request_date,
            PaymentSchedule((Payment(payment_date, request.requested_amount),)),
        )
        if is_safe(result, state.minimum_balance):
            return payment_date
    return None
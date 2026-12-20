"""Validation for serialized Buy or Wait prediction rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from typing import Iterable, Mapping, Sequence

from loader import (
    OUTPUT_COLUMNS,
    FinancialEvent,
    PaymentOption,
    Profile,
    Request,
    parse_date,
    parse_decimal,
)


class ValidationError(ValueError):
    """Raised when prediction rows violate the output contract."""


AFFORDABILITY_STATUSES = frozenset(
    {"affordable_now", "affordable_with_plan", "affordable_later", "not_affordable"}
)
PAYMENT_METHODS = frozenset(
    {"full_payment", "partial_payment", "installments", "wait", "not_recommended"}
)
FLEXIBLE_EVENT_STATES = frozenset({"stoppable", "reducible", "reducible_or_stoppable"})


@dataclass(frozen=True)
class OutputRow:
    request_id: str
    amount_safe_to_pay: Decimal
    affordability_status: str
    recommended_payment_method: str
    payment_plan: str
    earliest_date_for_full_payment: date | None
    spending_changes_needed: str
    decision_explanation: str


@dataclass(frozen=True)
class _PlannedPayment:
    date: date
    amount: Decimal


def _error(row_number: int, message: str) -> ValidationError:
    return ValidationError(f"output row {row_number}: {message}")


def _decimal(value: object, field: str, row_number: int) -> Decimal:
    if isinstance(value, Decimal):
        result = value
    else:
        try:
            result = Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            raise _error(row_number, f"invalid decimal in {field}: {value!r}") from None
    if not result.is_finite():
        raise _error(row_number, f"{field} must be finite")
    return result


def _output_row(value: OutputRow | Mapping[str, object], row_number: int) -> OutputRow:
    if isinstance(value, OutputRow):
        return value
    if tuple(value) != OUTPUT_COLUMNS:
        raise _error(row_number, f"columns must exactly match {OUTPUT_COLUMNS}")
    missing = [column for column in OUTPUT_COLUMNS if column not in value]
    if missing:
        raise _error(row_number, f"missing columns: {missing}")
    earliest_raw = str(value["earliest_date_for_full_payment"]).strip()
    earliest = None
    if earliest_raw:
        try:
            earliest = parse_date(earliest_raw, "earliest_date_for_full_payment", "output", str(row_number + 1))
        except ValueError as exc:
            raise _error(row_number, str(exc)) from exc
    return OutputRow(
        request_id=str(value["request_id"]).strip(),
        amount_safe_to_pay=_decimal(value["amount_safe_to_pay"], "amount_safe_to_pay", row_number),
        affordability_status=str(value["affordability_status"]).strip(),
        recommended_payment_method=str(value["recommended_payment_method"]).strip(),
        payment_plan=str(value["payment_plan"]).strip(),
        earliest_date_for_full_payment=earliest,
        spending_changes_needed=str(value["spending_changes_needed"]).strip(),
        decision_explanation=str(value["decision_explanation"]).strip(),
    )


def _parse_plan(plan: str, row_number: int) -> tuple[_PlannedPayment, ...]:
    if plan == "none":
        return ()
    if not plan:
        raise _error(row_number, "payment_plan cannot be empty; use 'none'")
    payments: list[_PlannedPayment] = []
    for item in plan.split("|"):
        if item.count(":") != 1:
            raise _error(row_number, f"invalid payment plan item: {item!r}")
        date_text, amount_text = item.split(":")
        try:
            payment_date = parse_date(date_text, "payment_plan date", "output", str(row_number + 1))
        except ValueError as exc:
            raise _error(row_number, str(exc)) from exc
        amount = _decimal(amount_text, "payment_plan amount", row_number)
        if amount <= 0:
            raise _error(row_number, "payment plan amounts must be positive")
        if payments and payment_date < payments[-1].date:
            raise _error(row_number, "payment_plan must be chronological")
        payments.append(_PlannedPayment(payment_date, amount))
    return tuple(payments)


def _parse_changes(value: str, row_number: int) -> tuple[tuple[str, str, Decimal | None], ...]:
    if value == "none":
        return ()
    if not value:
        raise _error(row_number, "spending_changes_needed cannot be empty; use 'none'")
    changes: list[tuple[str, str, Decimal | None]] = []
    seen_ids: set[str] = set()
    for item in value.split("|"):
        parts = item.split(":")
        if len(parts) == 2 and parts[0] == "stop":
            event_id = parts[1].strip()
            if not event_id:
                raise _error(row_number, f"invalid spending change: {item!r}")
            action, amount = "stop", None
        elif len(parts) == 3 and parts[0] == "reduce_to":
            event_id = parts[1].strip()
            if not event_id:
                raise _error(row_number, f"invalid spending change: {item!r}")
            amount = _decimal(parts[2], "spending change amount", row_number)
            if amount < 0:
                raise _error(row_number, "reduction amounts cannot be negative")
            action = "reduce_to"
        else:
            raise _error(row_number, f"invalid spending change: {item!r}")
        if event_id in seen_ids:
            raise _error(row_number, f"duplicate spending change for event {event_id}")
        seen_ids.add(event_id)
        changes.append((event_id, action, amount))
    if len(changes) > 3:
        raise _error(row_number, "at most three spending changes are allowed")
    return tuple(changes)


def _validate_changes(
    changes: tuple[tuple[str, str, Decimal | None], ...],
    request: Request,
    profiles: Mapping[str, Profile],
    events_by_id: Mapping[str, FinancialEvent],
    row_number: int,
) -> None:
    profile = profiles.get(request.user_id)
    if profile is None:
        raise _error(row_number, f"request references unknown profile {request.user_id}")
    for event_id, action, amount in changes:
        event = events_by_id.get(event_id)
        if event is None:
            raise _error(row_number, f"unknown spending-change event {event_id}")
        if event.user_id != request.user_id:
            raise _error(row_number, f"spending-change event {event_id} belongs to another user")
        if event.flexibility not in FLEXIBLE_EVENT_STATES:
            raise _error(row_number, f"event {event_id} is not flexible")
        if event.category in profile.expense_categories_to_protect:
            raise _error(row_number, f"event {event_id} is in a protected category")
        if event.direction != "debit" or event.amount is None:
            raise _error(row_number, f"event {event_id} is not an amount-bearing debit")
        if action == "stop" and event.flexibility not in {"stoppable", "reducible_or_stoppable"}:
            raise _error(row_number, f"event {event_id} cannot be stopped")
        if action == "reduce_to":
            if event.flexibility not in {"reducible", "reducible_or_stoppable"}:
                raise _error(row_number, f"event {event_id} cannot be reduced")
            if amount is None:
                raise _error(row_number, f"reduction for event {event_id} requires an amount")
            if event.currency == profile.home_currency and amount >= abs(event.amount):
                raise _error(row_number, f"reduction for event {event_id} must be below its current amount")
            if event.minimum_allowed_amount is not None and amount < event.minimum_allowed_amount:
                raise _error(row_number, f"reduction for event {event_id} is below its minimum")


def _matching_installment_option(
    request: Request,
    payments: tuple[_PlannedPayment, ...],
    options: Mapping[str, Sequence[PaymentOption]],
) -> PaymentOption | None:
    for option in options.get(request.request_id, ()):
        if option.payment_method != "installments" or len(payments) != option.number_of_payments:
            continue
        if any(payment.amount != option.payment_amount for payment in payments):
            continue
        if payments[0].date != option.first_payment_date:
            continue
        frequency = option.payment_frequency_days or 0
        if all(
            later.date - earlier.date == timedelta(days=frequency)
            for earlier, later in zip(payments, payments[1:])
        ):
            return option
    return None


def _validate_row(
    row: OutputRow,
    request: Request,
    options: Mapping[str, Sequence[PaymentOption]],
    profiles: Mapping[str, Profile],
    events_by_id: Mapping[str, FinancialEvent],
    row_number: int,
) -> None:
    if not row.request_id:
        raise _error(row_number, "request_id is required")
    if row.amount_safe_to_pay < 0 or row.amount_safe_to_pay > request.requested_amount:
        raise _error(row_number, "amount_safe_to_pay is outside request bounds")
    if row.affordability_status not in AFFORDABILITY_STATUSES:
        raise _error(row_number, f"invalid affordability_status {row.affordability_status!r}")
    if row.recommended_payment_method not in PAYMENT_METHODS:
        raise _error(row_number, f"invalid recommended_payment_method {row.recommended_payment_method!r}")
    if not row.decision_explanation:
        raise _error(row_number, "decision_explanation is required")

    payments = _parse_plan(row.payment_plan, row_number)
    if payments and (payments[0].date < request.request_date or payments[-1].date > request.desired_completion_date):
        raise _error(row_number, "payment_plan is outside the request window")
    changes = _parse_changes(row.spending_changes_needed, row_number)
    _validate_changes(changes, request, profiles, events_by_id, row_number)

    method = row.recommended_payment_method
    status = row.affordability_status
    if method == "not_recommended":
        if status != "not_affordable" or payments or changes:
            raise _error(row_number, "not_recommended requires not_affordable, no plan, and no changes")
    elif method == "full_payment":
        if len(payments) != 1 or payments[0] != _PlannedPayment(request.request_date, request.requested_amount):
            raise _error(row_number, "full_payment must pay the requested amount on request_date")
        expected_status = "affordable_with_plan" if changes else "affordable_now"
        if status != expected_status:
            raise _error(row_number, f"full_payment requires {expected_status}")
    elif method == "partial_payment":
        if status != "affordable_with_plan" or len(payments) != 2:
            raise _error(row_number, "partial_payment requires a two-payment affordable_with_plan")
        if not request.allows_partial_payment or payments[0].date != request.request_date:
            raise _error(row_number, "partial payment is not allowed for this request")
        if payments[0].amount != row.amount_safe_to_pay or not 0 < payments[0].amount < request.requested_amount:
            raise _error(row_number, "partial payment first amount must equal amount_safe_to_pay and be partial")
        if payments[1].amount != request.requested_amount - payments[0].amount:
            raise _error(row_number, "partial payment amounts do not add to requested amount")
        if row.earliest_date_for_full_payment != payments[1].date:
            raise _error(row_number, "partial payment completion date must equal earliest full-payment date")
    elif method == "installments":
        if status != "affordable_with_plan" or _matching_installment_option(request, payments, options) is None:
            raise _error(row_number, "installment plan does not exactly match a supplied option")
    elif method == "wait":
        if status != "affordable_later" or len(payments) != 1:
            raise _error(row_number, "wait requires one affordable_later full payment")
        if payments[0].amount != request.requested_amount or payments[0].date <= request.request_date:
            raise _error(row_number, "wait must pay the full amount after request_date")
        if row.earliest_date_for_full_payment != payments[0].date:
            raise _error(row_number, "wait date must equal earliest full-payment date")

    if status == "affordable_now" and row.earliest_date_for_full_payment != request.request_date:
        raise _error(row_number, "affordable_now requires earliest date equal to request_date")
    if status == "not_affordable" and row.earliest_date_for_full_payment is not None:
        raise _error(row_number, "not_affordable cannot provide an earliest safe date")
    if method not in {"partial_payment", "wait"} and status == "affordable_later" and row.earliest_date_for_full_payment is None:
        raise _error(row_number, "affordable_later requires an earliest safe date")


def validate_output(
    rows: Sequence[OutputRow | Mapping[str, object]],
    requests: Sequence[Request],
    options: Mapping[str, Sequence[PaymentOption]] | Iterable[PaymentOption],
    profiles: Mapping[str, Profile],
    events: Iterable[FinancialEvent] = (),
) -> None:
    """Validate evaluation output without reading or using sample predictions."""
    if isinstance(options, Mapping):
        options_by_request = options
    else:
        grouped: dict[str, list[PaymentOption]] = {}
        for option in options:
            grouped.setdefault(option.request_id, []).append(option)
        options_by_request = grouped
    request_by_id = {request.request_id: request for request in requests}
    if len(request_by_id) != len(requests):
        raise ValidationError("evaluation requests contain duplicate request IDs")
    if len(rows) != len(requests):
        raise ValidationError(f"expected {len(requests)} output rows, found {len(rows)}")
    events_by_id = {event.event_id: event for event in events}
    seen: set[str] = set()
    for row_number, raw_row in enumerate(rows, start=1):
        row = _output_row(raw_row, row_number)
        if row.request_id in seen:
            raise _error(row_number, f"duplicate request_id {row.request_id}")
        seen.add(row.request_id)
        request = request_by_id.get(row.request_id)
        if request is None:
            raise _error(row_number, f"request_id {row.request_id} is not an evaluation request")
        _validate_row(row, request, options_by_request, profiles, events_by_id, row_number)
    missing = set(request_by_id) - seen
    if missing:
        raise ValidationError(f"missing evaluation request IDs: {sorted(missing)[:5]}")


def _smoke_test(root: Path) -> None:
    from loader import load_dataset

    started = perf_counter()
    bundle = load_dataset(root)
    rows = [
        OutputRow(
            request_id=request.request_id,
            amount_safe_to_pay=Decimal("0"),
            affordability_status="not_affordable",
            recommended_payment_method="not_recommended",
            payment_plan="none",
            earliest_date_for_full_payment=None,
            spending_changes_needed="none",
            decision_explanation="No safe plan is available within the forecast window.",
        )
        for request in bundle.requests
    ]
    validate_output(rows, bundle.requests, bundle.payment_options, bundle.indexes.profiles_by_user_id, bundle.financial_events)
    try:
        validate_output(rows[:-1] + [rows[0]], bundle.requests, bundle.payment_options, bundle.indexes.profiles_by_user_id, bundle.financial_events)
    except ValidationError:
        pass
    else:
        raise AssertionError("duplicate request IDs were accepted")
    sample_only = rows[0].__class__(**{**rows[0].__dict__, "request_id": bundle.sample_requests[0].request_id})
    try:
        validate_output([sample_only] + rows[1:], bundle.requests, bundle.payment_options, bundle.indexes.profiles_by_user_id, bundle.financial_events)
    except ValidationError:
        pass
    else:
        raise AssertionError("sample request was accepted as evaluation output")
    print(f"validated_evaluation_rows={len(rows)}")
    print(f"validator_smoke_elapsed_seconds={perf_counter() - started:.6f}")


if __name__ == "__main__":
    _smoke_test(Path(__file__).resolve().parents[1])
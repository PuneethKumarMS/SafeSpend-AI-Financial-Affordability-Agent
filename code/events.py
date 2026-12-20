"""Financial-event normalization, cash-state classification, and recurrence evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from statistics import median
from typing import Any, Mapping, Protocol

from fx import RateTable, convert
from loader import FinancialEvent, LoaderError, Profile


ELIGIBLE_FLEXIBILITIES = frozenset({"stoppable", "reducible", "reducible_or_stoppable"})


class EvidenceStore(Protocol):
    """Optional evidence interface; evidence cannot override deterministic rules."""

    def confirms_distinct_events(self, first_event_id: str, second_event_id: str) -> bool:
        ...


@dataclass(frozen=True)
class NormalizedEvent:
    original: FinancialEvent
    amount: Decimal | None
    normalization_date: date | None
    unresolved_reason: str | None = None
    cash_state: str | None = None
    cash_flow_eligible: bool = False
    deduplicated: bool = False
    deduplication_reason: str | None = None

    @property
    def event_id(self) -> str:
        return self.original.event_id

    @property
    def user_id(self) -> str:
        return self.original.user_id

    @property
    def category(self) -> str:
        return self.original.category

    @property
    def flexibility(self) -> str:
        return self.original.flexibility

    @property
    def is_spending_change_eligible(self) -> bool:
        return self.flexibility in ELIGIBLE_FLEXIBILITIES


@dataclass(frozen=True)
class LifecycleGroup:
    lifecycle_id: str
    events: tuple[NormalizedEvent, ...]


@dataclass(frozen=True)
class RecurringTemplate:
    user_id: str
    category: str
    direction: str
    event_ids: tuple[str, ...]
    event_dates: tuple[date, ...]
    amounts: tuple[Decimal, ...]
    average_amount: Decimal
    median_interval_days: int
    flexibility: str
    minimum_allowed_amounts: tuple[Decimal | None, ...]

    @property
    def instance_count(self) -> int:
        return len(self.event_ids)


@dataclass(frozen=True)
class EventState:
    events: tuple[NormalizedEvent, ...]
    cash_flow_events: tuple[NormalizedEvent, ...]
    excluded_events: tuple[NormalizedEvent, ...]
    lifecycle_groups: tuple[LifecycleGroup, ...]
    recurring_templates: tuple[RecurringTemplate, ...]
    deduplication_decisions: tuple[NormalizedEvent, ...]

    @property
    def counts_by_cash_state(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for event in self.events:
            if event.cash_state is not None:
                counts[event.cash_state] += 1
        return dict(counts)


def normalize_event(
    event: FinancialEvent,
    profile: Profile,
    rates: RateTable,
    evidence: EvidenceStore | Mapping[str, Any] | None = None,
) -> NormalizedEvent:
    """Normalize a financial event without inventing missing amount/date evidence."""
    if event.amount is None:
        return NormalizedEvent(
            original=event,
            amount=None,
            normalization_date=event.settlement_date,
            unresolved_reason="amount is blank; awaiting linked evidence",
        )

    if event.currency == profile.home_currency:
        return NormalizedEvent(
            original=event,
            amount=event.amount,
            normalization_date=event.settlement_date or event.event_date,
        )

    if event.settlement_date is None:
        return NormalizedEvent(
            original=event,
            amount=None,
            normalization_date=None,
            unresolved_reason="foreign-currency event has no settlement_date",
        )

    normalized_amount = convert(
        event.amount,
        event.currency,
        profile.home_currency,
        event.settlement_date,
        rates,
    )
    return NormalizedEvent(
        original=event,
        amount=normalized_amount,
        normalization_date=event.settlement_date,
    )


def _cash_state(event: NormalizedEvent) -> tuple[str, bool]:
    original = event.original
    if original.direction == "non_cash":
        return "non_cash", False
    if original.status == "settled":
        return "settled", event.amount is not None
    if original.status == "pending":
        return "reserved_debit", original.direction == "debit" and event.amount is not None
    if original.status == "scheduled":
        if original.direction == "debit":
            return "reserved_debit", event.amount is not None
        if original.direction == "credit" and original.category == "salary":
            return "confirmed_salary", event.amount is not None
        if original.direction == "credit":
            raise LoaderError(
                "Scheduled credit is not a confirmed salary: "
                f"{original.event_id} category={original.category!r}"
            )
        return "scheduled", False
    if original.status in {"cancelled", "failed"}:
        return original.status, False
    if original.status == "unrealized":
        return "unrealized", False
    raise LoaderError(f"Unsupported financial event status: {original.status!r}")


def _distinct_evidence(
    evidence: EvidenceStore | Mapping[str, Any] | None,
    first_event_id: str,
    second_event_id: str,
) -> bool:
    if evidence is None:
        return False
    if hasattr(evidence, "confirms_distinct_events"):
        return bool(evidence.confirms_distinct_events(first_event_id, second_event_id))
    distinct_pairs = evidence.get("distinct_event_pairs", ()) if isinstance(evidence, Mapping) else ()
    return (first_event_id, second_event_id) in distinct_pairs or (second_event_id, first_event_id) in distinct_pairs


def _apply_near_duplicate_suppression(
    events: tuple[NormalizedEvent, ...],
    evidence: EvidenceStore | Mapping[str, Any] | None,
) -> tuple[tuple[NormalizedEvent, ...], tuple[NormalizedEvent, ...]]:
    groups: dict[tuple[str, Decimal, str], list[NormalizedEvent]] = defaultdict(list)
    for event in events:
        original = event.original
        if original.linked_event_id is None and event.amount is not None:
            groups[(original.user_id, event.amount, original.category)].append(event)

    suppressed: list[NormalizedEvent] = []
    updated = list(events)
    index_by_id = {event.event_id: index for index, event in enumerate(updated)}
    for candidates in groups.values():
        candidates.sort(key=lambda item: (item.original.event_date, item.event_id))
        for first, second in zip(candidates, candidates[1:]):
            if (second.original.event_date - first.original.event_date).days > 1:
                continue
            if first.original.status != second.original.status:
                continue
            if _distinct_evidence(evidence, first.event_id, second.event_id):
                continue
            representative, duplicate = (first, second)
            if duplicate.deduplicated:
                continue
            reason = (
                "unlinked same-user event with equal normalized amount/category "
                "on the same or adjacent date; no distinct-event evidence"
            )
            duplicate = replace(
                duplicate,
                deduplicated=True,
                deduplication_reason=reason,
                cash_flow_eligible=False,
            )
            updated[index_by_id[duplicate.event_id]] = duplicate
            suppressed.append(duplicate)
            if representative.deduplicated:
                continue

    return tuple(updated), tuple(suppressed)


def build_lifecycle_groups(events: tuple[NormalizedEvent, ...] | list[NormalizedEvent]) -> tuple[LifecycleGroup, ...]:
    """Build complete linked chains while retaining every source event."""
    by_id = {event.event_id: event for event in events}
    children: dict[str, list[NormalizedEvent]] = defaultdict(list)
    roots: set[str] = set(by_id)
    for event in events:
        if event.original.linked_event_id in by_id:
            parent_id = event.original.linked_event_id
            children[parent_id].append(event)
            roots.discard(event.event_id)

    groups: list[LifecycleGroup] = []
    visited: set[str] = set()
    for root_id in sorted(roots):
        chain: list[NormalizedEvent] = []
        pending = [root_id]
        while pending:
            event_id = pending.pop(0)
            if event_id in visited:
                continue
            visited.add(event_id)
            chain.append(by_id[event_id])
            pending.extend(
                child.event_id
                for child in sorted(children.get(event_id, ()), key=lambda item: item.event_id)
            )
        groups.append(LifecycleGroup(root_id, tuple(chain)))
    for event_id in sorted(set(by_id) - visited):
        groups.append(LifecycleGroup(event_id, (by_id[event_id],)))
    return tuple(groups)


def classify_events(
    events: tuple[NormalizedEvent, ...] | list[NormalizedEvent],
    evidence: EvidenceStore | Mapping[str, Any] | None = None,
) -> EventState:
    """Classify cash state strictly from status/direction, then expose dedup decisions."""
    classified: list[NormalizedEvent] = []
    for event in events:
        state, eligible = _cash_state(event)
        classified.append(replace(event, cash_state=state, cash_flow_eligible=eligible))

    deduped_events, suppressed = _apply_near_duplicate_suppression(tuple(classified), evidence)
    cash_flow_events = tuple(event for event in deduped_events if event.cash_flow_eligible and not event.deduplicated)
    cash_flow_ids = {event.event_id for event in cash_flow_events}
    excluded_events = tuple(event for event in deduped_events if event.event_id not in cash_flow_ids)
    return EventState(
        events=deduped_events,
        cash_flow_events=cash_flow_events,
        excluded_events=excluded_events,
        lifecycle_groups=build_lifecycle_groups(deduped_events),
        recurring_templates=detect_recurring(deduped_events),
        deduplication_decisions=suppressed,
    )


def _similar_amount(first: Decimal, second: Decimal) -> bool:
    scale = max(abs(first), abs(second), Decimal("1"))
    return abs(first - second) <= scale * Decimal("0.05")


def detect_recurring(events: tuple[NormalizedEvent, ...] | list[NormalizedEvent]) -> list[RecurringTemplate]:
    """Detect recurrence from repeated dates, regular intervals, and similar amounts."""
    groups: dict[tuple[str, str, str], list[NormalizedEvent]] = defaultdict(list)
    for event in events:
        original = event.original
        if (
            event.amount is not None
            and event.cash_state in {None, "settled", "reserved_debit"}
            and original.status == "settled"
            and original.direction != "non_cash"
            and original.linked_event_id is None
        ):
            groups[(original.user_id, original.category, original.direction)].append(event)

    templates: list[RecurringTemplate] = []
    for (user_id, category, direction), candidates in groups.items():
        candidates.sort(key=lambda item: (item.original.event_date, item.event_id))
        clusters: list[list[NormalizedEvent]] = []
        for candidate in candidates:
            if not clusters:
                clusters.append([candidate])
                continue
            cluster = clusters[-1]
            previous = cluster[-1]
            if previous.amount is not None and candidate.amount is not None and _similar_amount(previous.amount, candidate.amount):
                cluster.append(candidate)
            else:
                clusters.append([candidate])

        for cluster in clusters:
            if len(cluster) < 3:
                continue
            dates = [item.original.event_date for item in cluster]
            intervals = [(later - earlier).days for earlier, later in zip(dates, dates[1:])]
            interval_median = int(median(intervals))
            if interval_median < 7 or any(abs(interval - interval_median) > max(3, interval_median * 0.25) for interval in intervals):
                continue
            amounts = tuple(item.amount for item in cluster if item.amount is not None)
            flexibility = next((item.flexibility for item in cluster if item.flexibility != "fixed"), "fixed")
            templates.append(
                RecurringTemplate(
                    user_id=user_id,
                    category=category,
                    direction=direction,
                    event_ids=tuple(item.event_id for item in cluster),
                    event_dates=tuple(dates),
                    amounts=amounts,
                    average_amount=sum(amounts, Decimal("0")) / len(amounts),
                    median_interval_days=interval_median,
                    flexibility=flexibility,
                    minimum_allowed_amounts=tuple(item.original.minimum_allowed_amount for item in cluster),
                )
            )
    templates.sort(key=lambda template: (template.user_id, template.category, template.direction, template.event_ids))
    return templates


def _fact_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            return None
    return None


def _fact_decimal(value: Any) -> Decimal | None:
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return result if result.is_finite() else None


def resolve_conflicts(events: list[NormalizedEvent], facts: list[Any]) -> tuple[NormalizedEvent, ...]:
    """Apply only explicit, high-confidence, event-referenced amendments.

    Model facts are untrusted evidence. Unknown actions, cross-event references,
    low-confidence facts, incompatible currencies, and malformed values are
    ignored. Explicit cancellation wins over later financial interpretations.
    """
    by_id = {event.event_id: event for event in events}
    accepted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        if not isinstance(fact, Mapping):
            continue
        event_id = fact.get("event_id") or fact.get("related_event_id")
        action = str(fact.get("action", "")).strip().lower()
        confidence = _fact_decimal(fact.get("confidence", "0"))
        if not isinstance(event_id, str) or event_id not in by_id or confidence is None or confidence < Decimal("0.8"):
            continue
        if action not in {"cancel", "settle", "pending", "scheduled", "amend_status", "amend_amount", "amend_settlement_date"}:
            continue
        accepted[event_id].append(dict(fact))

    resolved: list[NormalizedEvent] = []
    for event in events:
        candidates = accepted.get(event.event_id, [])
        if not candidates:
            resolved.append(event)
            continue
        original = event.original
        # Explicit cancellation is the safest precedence and cannot be undone
        # by a lower-priority status or amount amendment.
        cancellation = next((fact for fact in candidates if fact.get("action") == "cancel"), None)
        if cancellation is not None:
            original = replace(original, status="cancelled")
        else:
            status_fact = next(
                (fact for fact in candidates if fact.get("action") in {"settle", "pending", "scheduled", "amend_status"}),
                None,
            )
            if status_fact is not None:
                status = str(status_fact.get("status", "")).strip().lower()
                if status in {"settled", "pending", "scheduled", "cancelled", "failed"}:
                    original = replace(original, status=status)
            amount_fact = next((fact for fact in candidates if fact.get("action") == "amend_amount"), None)
            if amount_fact is not None:
                amount = _fact_decimal(amount_fact.get("amount"))
                currency = str(amount_fact.get("currency", original.currency)).strip() or original.currency
                if amount is not None and amount >= 0 and currency == original.currency:
                    original = replace(original, amount=amount)
            date_fact = next((fact for fact in candidates if fact.get("action") == "amend_settlement_date"), None)
            settlement_date = _fact_date(date_fact.get("effective_date")) if date_fact else None
            if settlement_date is not None:
                original = replace(original, settlement_date=settlement_date)
        if original != event.original:
            state, eligible = _cash_state(replace(event, original=original))
            resolved.append(replace(event, original=original, cash_state=state, cash_flow_eligible=eligible))
        else:
            resolved.append(event)
    return tuple(resolved)


def _smoke_test(root: Any) -> None:
    from fx import rate_table_from_bundle
    from loader import load_dataset

    bundle = load_dataset(root)
    rates = rate_table_from_bundle(bundle)
    normalized = tuple(
        normalize_event(event, bundle.indexes.profiles_by_user_id[event.user_id], rates)
        for event in bundle.financial_events
    )
    state = classify_events(normalized)

    settled_debit = next(event for event in state.cash_flow_events if event.original.status == "settled" and event.original.direction == "debit")
    pending_credit = next(event for event in state.events if event.original.status == "pending" and event.original.direction == "credit")
    pending_debit = next(event for event in state.cash_flow_events if event.original.status == "pending" and event.original.direction == "debit")
    scheduled_salary = next(event for event in state.cash_flow_events if event.original.status == "scheduled" and event.original.direction == "credit" and event.original.category == "salary")
    non_cash = next(event for event in state.events if event.original.direction == "non_cash" or event.original.status == "unrealized")
    recurring = max(state.recurring_templates, key=lambda template: template.instance_count)

    assert settled_debit.cash_state == "settled"
    assert pending_credit.cash_flow_eligible is False
    assert pending_debit.cash_state == "reserved_debit"
    assert scheduled_salary.cash_state == "confirmed_salary"
    assert scheduled_salary.cash_flow_eligible is True
    assert non_cash.cash_flow_eligible is False
    assert recurring.instance_count >= 3

    flexibility_counts: dict[str, int] = defaultdict(int)
    for event in bundle.financial_events:
        flexibility_counts[event.flexibility] += 1

    print(f"settled debit counted: {settled_debit.event_id}")
    print(f"pending credit excluded: {pending_credit.event_id}")
    print(f"pending debit reserved: {pending_debit.event_id}")
    print(f"scheduled salary counted on settlement date: {scheduled_salary.event_id}")
    print(f"non-cash/unrealized excluded: {non_cash.event_id}")
    print(
        "recurring template: "
        f"{recurring.user_id}/{recurring.category}, instances={recurring.instance_count}, "
        f"interval={recurring.median_interval_days} days, events={','.join(recurring.event_ids[:4])}"
    )
    print("flexibility counts: " + ", ".join(f"{key}={flexibility_counts[key]}" for key in sorted(flexibility_counts)))
    print(f"cash-state counts: {state.counts_by_cash_state}")
    print(f"lifecycle groups: {len(state.lifecycle_groups)}")
    if state.deduplication_decisions:
        decision = state.deduplication_decisions[0]
        print(f"near-duplicate suppressed: {decision.event_id}; reason={decision.deduplication_reason}")
    else:
        print("near-duplicate suppression: none found")


if __name__ == "__main__":
    from pathlib import Path

    _smoke_test(Path(__file__).resolve().parents[1])

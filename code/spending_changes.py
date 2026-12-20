"""Generate permitted spending-change candidates for recurring expenses."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Iterable

from events import ELIGIBLE_FLEXIBILITIES, EventState, RecurringTemplate
from forecast import FinancialState, PaymentSchedule, SpendingChange
from loader import Request


def _representative_minimum(template: RecurringTemplate) -> object:
    """Return the minimum floor aligned with the representative event ID."""
    return template.minimum_allowed_amounts[-1]


def _projected_amount(state: FinancialState, template: RecurringTemplate):
    amounts = [
        abs(event.amount)
        for events in state.recurring_events.values()
        for event in events
        if event.recurring_template_id == template.event_ids[-1]
    ]
    if amounts:
        return max(amounts)
    return max(template.amounts)


def find_spending_changes(
    state: FinancialState,
    request: Request,
    schedule: PaymentSchedule,
) -> list[SpendingChange]:
    """Return every individually eligible recurring spending-change candidate.

    The schedule is accepted as part of the planner contract; candidate selection
    and combinations are deliberately left to planner.py.
    """
    del schedule
    if state.profile.user_id != request.user_id:
        raise ValueError("financial state and request belong to different users")

    profile = state.profile
    changes: list[SpendingChange] = []
    for template in state.recurring_templates:
        if template.direction != "debit" or not template.event_ids or template.flexibility not in ELIGIBLE_FLEXIBILITIES:
            continue
        if template.category in profile.expense_categories_to_protect:
            continue

        event_id = template.event_ids[-1]
        if template.flexibility in {"stoppable", "reducible_or_stoppable"}:
            if template.category in profile.expense_categories_user_is_willing_to_stop:
                changes.append(SpendingChange(event_id=event_id, action="stop"))

        if template.flexibility in {"reducible", "reducible_or_stoppable"}:
            if template.category not in profile.expense_categories_user_is_willing_to_reduce:
                continue
            minimum = _representative_minimum(template)
            if minimum is None:
                continue
            current_amount = _projected_amount(state, template)
            if minimum >= current_amount:
                continue
            changes.append(
                SpendingChange(
                    event_id=event_id,
                    action="reduce_to",
                    amount=minimum,
                )
            )
    return changes


def _smoke_test(root: Path) -> None:
    from events import classify_events, normalize_event
    from forecast import build_financial_state
    from fx import rate_table_from_bundle
    from loader import load_dataset

    started = perf_counter()
    bundle = load_dataset(root)
    rates = rate_table_from_bundle(bundle)
    states_by_user: dict[str, tuple[FinancialState, ...]] = defaultdict(tuple)
    requests_by_user: dict[str, list[Request]] = defaultdict(list)
    for request in bundle.requests:
        requests_by_user[request.user_id].append(request)

    state_cache: dict[str, EventState] = {}
    for user_id, requests in requests_by_user.items():
        profile = bundle.indexes.profiles_by_user_id[user_id]
        normalized = tuple(
            normalize_event(event, profile, rates)
            for event in bundle.indexes.events_by_user_id[user_id]
        )
        state_cache[user_id] = classify_events(normalized)

    all_changes: dict[str, list[SpendingChange]] = {}
    for request in bundle.requests:
        profile = bundle.indexes.profiles_by_user_id[request.user_id]
        event_state = state_cache[request.user_id]
        state = build_financial_state(profile, event_state, event_state.recurring_templates, request.request_date)
        all_changes[request.request_id] = find_spending_changes(state, request, PaymentSchedule.none())

    example = None
    for request in bundle.requests:
        profile = bundle.indexes.profiles_by_user_id[request.user_id]
        event_state = state_cache[request.user_id]
        state = build_financial_state(profile, event_state, event_state.recurring_templates, request.request_date)
        templates = {
            template.event_ids[-1]: template
            for template in state.recurring_templates
            if template.direction == "debit"
            and template.flexibility == "reducible_or_stoppable"
            and template.category not in profile.expense_categories_to_protect
        }
        changes = all_changes[request.request_id]
        for event_id, template in templates.items():
            matching = [change for change in changes if change.event_id == event_id]
            if matching:
                example = (request, template, matching)
                break
        if example:
            break

    assert example is not None, "no real reducible_or_stoppable candidate found"
    request, template, matching = example
    actions = {change.action for change in matching}
    permitted_actions = set()
    if template.category in bundle.indexes.profiles_by_user_id[request.user_id].expense_categories_user_is_willing_to_stop:
        permitted_actions.add("stop")
    if template.category in bundle.indexes.profiles_by_user_id[request.user_id].expense_categories_user_is_willing_to_reduce:
        permitted_actions.add("reduce_to")
    assert actions == permitted_actions

    reduction_checked = next((change for changes in all_changes.values() for change in changes if change.action == "reduce_to"), None)
    if reduction_checked is not None:
        matching_template = next(
            template
            for state in state_cache.values()
            for template in state.recurring_templates
            if template.event_ids[-1] == reduction_checked.event_id
        )
        assert matching_template.minimum_allowed_amounts[-1] <= reduction_checked.amount

    protected_candidates = []
    for scan_request in bundle.requests:
        profile = bundle.indexes.profiles_by_user_id[scan_request.user_id]
        event_state = state_cache[scan_request.user_id]
        state = build_financial_state(profile, event_state, event_state.recurring_templates, scan_request.request_date)
        protected_ids = {
            template.event_ids[-1]
            for template in state.recurring_templates
            if template.category in profile.expense_categories_to_protect
        }
        protected_candidates.extend(
            change for change in all_changes[scan_request.request_id] if change.event_id in protected_ids
        )
    assert not protected_candidates

    elapsed = perf_counter() - started
    print(f"requests_scanned={len(bundle.requests)} candidates={sum(len(items) for items in all_changes.values())}")
    print(
        "example_reducible_or_stoppable: "
        f"request={request.request_id} category={template.category} "
        f"event_id={template.event_ids[-1]} actions={sorted(actions)}"
    )
    print(f"reduction_floor_check: {reduction_checked is not None}")
    print(f"protected_candidate_count={len(protected_candidates)}")
    print(f"full_scan_elapsed_seconds={elapsed:.6f}")


if __name__ == "__main__":
    _smoke_test(Path(__file__).resolve().parents[1])

"""Deterministic payment-plan candidate generation and ranking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from time import perf_counter

from events import EventState, classify_events, normalize_event
from forecast import (
    FinancialState, Payment, PaymentSchedule, SpendingChange,
    build_financial_state, is_safe, max_safe_today, earliest_safe_full_payment, simulate,
)
from fx import rate_table_from_bundle
from loader import PaymentOption, Profile, Request
from spending_changes import find_spending_changes


@dataclass(frozen=True)
class PlanCandidate:
    recommended_payment_method: str
    schedule: PaymentSchedule
    spending_changes: tuple
    payment_option_id: object
    earliest_full_payment_baseline: object
    total_paid: Decimal


def eligible_payment_options(request, profile, options):
    del request
    eligible = []
    methods = set(profile.payment_methods_user_will_consider)
    for option in options:
        if option.payment_method != "installments":
            continue
        if option.payment_method not in methods:
            continue
        if option.payment_method == "installments" and profile.max_installment_months is not None and option.number_of_payments > profile.max_installment_months:
            continue
        eligible.append(option)
    return eligible


def build_option_schedule(option):
    frequency = option.payment_frequency_days or 0
    return PaymentSchedule(tuple(
        Payment(option.first_payment_date + timedelta(days=i * frequency), option.payment_amount)
        for i in range(option.number_of_payments)
    ))


def build_partial_schedule(request, safe_today, full_date):
    if not request.allows_partial_payment:
        return None
    if safe_today <= 0 or safe_today >= request.requested_amount:
        return None
    if full_date is None or full_date > request.desired_completion_date:
        return None
    return PaymentSchedule((
        Payment(request.request_date, safe_today),
        Payment(full_date, request.requested_amount - safe_today),
    ))


def _action_variants(changes):
    variants = [()]
    for size in range(1, min(3, len(changes)) + 1):
        for variant in combinations(changes, size):
            ids = [c.event_id for c in variant]
            if len(ids) == len(set(ids)):
                variants.append(variant)
    return variants


def _schedule_in_window(state, schedule, deadline):
    return all(state.request_date <= p.date <= deadline and p.date <= state.horizon_end for p in schedule.payments)


def _candidate(method, schedule, changes, option_id=None, earliest=None, financing_fee=Decimal("0")):
    return PlanCandidate(method, schedule, changes, option_id, earliest, sum((p.amount for p in schedule.payments), Decimal("0")) + financing_fee)


def generate_candidates(state, request, options):
    safe_today = max_safe_today(state, request)
    earliest = earliest_safe_full_payment(state, request)
    changes = find_spending_changes(state, request, PaymentSchedule.none())
    variants = _action_variants(changes)
    candidates = []
    accepted = set(state.profile.payment_methods_user_will_consider)
    full_schedule = PaymentSchedule((Payment(request.request_date, request.requested_amount),))

    if "full_payment" in accepted:
        for variant in variants:
            if is_safe(simulate(state, request.request_date, full_schedule, variant), state.minimum_balance):
                candidates.append(_candidate("full_payment", full_schedule, variant, earliest=earliest))

    if "installments" in accepted:
        for option in eligible_payment_options(request, state.profile, options):
            schedule = build_option_schedule(option)
            if not _schedule_in_window(state, schedule, request.desired_completion_date):
                continue
            for variant in variants:
                if is_safe(simulate(state, request.request_date, schedule, variant), state.minimum_balance):
                    candidates.append(_candidate("installments", schedule, variant, option_id=option.payment_option_id, earliest=earliest, financing_fee=option.financing_fee))

    if "partial_payment" in accepted:
        partial = build_partial_schedule(request, safe_today, earliest)
        if partial is not None and is_safe(simulate(state, request.request_date, partial), state.minimum_balance):
            candidates.append(_candidate("partial_payment", partial, (), earliest=earliest))

    if "full_payment" in accepted and earliest is not None and earliest > request.request_date and earliest <= request.desired_completion_date:
        wait_schedule = PaymentSchedule((Payment(earliest, request.requested_amount),))
        if is_safe(simulate(state, request.request_date, wait_schedule), state.minimum_balance):
            candidates.append(_candidate("wait", wait_schedule, (), earliest=earliest))
    return candidates


def rank_candidates(candidates, deadline):
    eligible = [c for c in candidates if c.schedule.payments and c.schedule.payments[-1].date <= deadline]
    if not eligible:
        return None
    def key(c):
        return (c.schedule.payments[-1].date > deadline, bool(c.spending_changes), c.total_paid, c.schedule.payments[0].date, len(c.schedule.payments), c.payment_option_id or "~")
    return min(eligible, key=key)
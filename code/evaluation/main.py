"""Sample-only calibration for the deterministic Buy or Wait engine."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
	sys.path.insert(0, str(CODE_DIR))

from events import EventState, classify_events, normalize_event  # noqa: E402
from forecast import max_safe_today  # noqa: E402
from fx import rate_table_from_bundle  # noqa: E402
from loader import DatasetBundle, Request, SampleRequest, load_dataset  # noqa: E402
from planner import PlanCandidate, generate_candidates, rank_candidates  # noqa: E402
from validator import OutputRow, validate_output  # noqa: E402


@dataclass(frozen=True)
class CalibrationReport:
	request_count: int
	field_matches: dict[str, int]
	plan_valid: int
	mismatches: tuple[str, ...]


def _decimal_text(value: Decimal) -> str:
	return format(value, "f")


def _plan_text(candidate: PlanCandidate | None) -> str:
	if candidate is None:
		return "none"
	return "|".join(
		f"{payment.date.isoformat()}:{_decimal_text(payment.amount)}"
		for payment in candidate.schedule.payments
	)


def _changes_text(candidate: PlanCandidate | None) -> str:
	if candidate is None or not candidate.spending_changes:
		return "none"
	changes: list[str] = []
	for change in candidate.spending_changes:
		if change.action == "stop":
			changes.append(f"stop:{change.event_id}")
		else:
			changes.append(f"reduce_to:{change.event_id}:{_decimal_text(change.amount or Decimal('0'))}")
	return "|".join(changes)


def _output_row(
	request: Request,
	candidate: PlanCandidate | None,
	safe_today: Decimal,
	earliest_full,
) -> OutputRow:
	if candidate is None:
		return OutputRow(
			request.request_id,
			safe_today,
			"not_affordable",
			"not_recommended",
			"none",
			None,
			"none",
			"No safe eligible payment plan completes within the forecast window.",
		)
	if candidate.recommended_payment_method == "wait":
		status = "affordable_later"
	elif candidate.recommended_payment_method == "full_payment" and not candidate.spending_changes:
		status = "affordable_now"
	else:
		status = "affordable_with_plan"
	return OutputRow(
		request.request_id,
		safe_today,
		status,
		candidate.recommended_payment_method,
		_plan_text(candidate),
		earliest_full,
		_changes_text(candidate),
		"Deterministic forecast selected a safe plan within the request deadline.",
	)


def _build_states(bundle: DatasetBundle) -> dict[str, EventState]:
	rates = rate_table_from_bundle(bundle)
	states: dict[str, EventState] = {}
	for profile in bundle.profiles:
		normalized = tuple(
			normalize_event(event, profile, rates)
			for event in bundle.indexes.events_by_user_id.get(profile.user_id, ())
		)
		states[profile.user_id] = classify_events(normalized)
	return states


def _predict(bundle: DatasetBundle, samples: tuple[SampleRequest, ...]) -> list[OutputRow]:
	states = _build_states(bundle)
	rows: list[OutputRow] = []
	for request in samples:
		profile = bundle.indexes.profiles_by_user_id[request.user_id]
		event_state = states[request.user_id]
		from forecast import build_financial_state, earliest_safe_full_payment  # local to keep startup imports small

		state = build_financial_state(profile, event_state, event_state.recurring_templates, request.request_date)
		safe_today = max_safe_today(state, request)
		earliest_full = earliest_safe_full_payment(state, request)
		candidates = generate_candidates(
			state,
			request,
			bundle.indexes.options_by_request_id.get(request.request_id, ()),
		)
		winner = rank_candidates(candidates, request.desired_completion_date)
		rows.append(_output_row(request, winner, safe_today, earliest_full))
	return rows


def _expected_value(sample: SampleRequest, field: str):
	return getattr(sample, field)


def run_calibration(root: Path) -> CalibrationReport:
	bundle = load_dataset(root)
	predicted = _predict(bundle, bundle.sample_requests)
	profiles = bundle.indexes.profiles_by_user_id
	validate_output(predicted, bundle.sample_requests, bundle.payment_options, profiles, bundle.financial_events)

	fields = (
		"amount_safe_to_pay",
		"affordability_status",
		"recommended_payment_method",
		"payment_plan",
		"earliest_date_for_full_payment",
		"spending_changes_needed",
	)
	matches = {field: 0 for field in fields}
	mismatches: list[str] = []
	samples_by_id = {sample.request_id: sample for sample in bundle.sample_requests}
	for row in predicted:
		sample = samples_by_id[row.request_id]
		for field in fields:
			actual = getattr(row, field)
			expected = _expected_value(sample, field)
			if actual == expected:
				matches[field] += 1
			elif len(mismatches) < 20:
				mismatches.append(f"{row.request_id}.{field}: expected={expected!r} actual={actual!r}")
	return CalibrationReport(len(predicted), matches, len(predicted), tuple(mismatches))


def main() -> None:
	parser = argparse.ArgumentParser(description="Run sample-only deterministic calibration.")
	parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
	args = parser.parse_args()
	report = run_calibration(args.root.resolve())
	print(f"sample_requests={report.request_count}")
	print(f"plan_valid={report.plan_valid}/{report.request_count}")
	for field, count in report.field_matches.items():
		print(f"matches[{field}]={count}/{report.request_count}")
	if report.mismatches:
		print("mismatch_diagnostics:")
		for mismatch in report.mismatches:
			print(f"  {mismatch}")


if __name__ == "__main__":
	main()

"""Production entry point for deterministic Buy or Wait predictions."""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

from events import EventState, classify_events, normalize_event, resolve_conflicts
from forecast import build_financial_state, earliest_safe_full_payment, max_safe_today
from fx import rate_table_from_bundle
from llm import LLMError, OpenAICompatibleClient
from loader import OUTPUT_COLUMNS, Request, load_dataset
from planner import PlanCandidate, generate_candidates, rank_candidates
from usage import UsageRecorder, write_usage_report
from validator import OutputRow, validate_output


def _decimal_text(value: Decimal) -> str:
	return format(value, "f")


def _serialize_plan(candidate: PlanCandidate | None) -> str:
	if candidate is None:
		return "none"
	return "|".join(
		f"{payment.date.isoformat()}:{_decimal_text(payment.amount)}"
		for payment in candidate.schedule.payments
	)


def _serialize_changes(candidate: PlanCandidate | None) -> str:
	if candidate is None or not candidate.spending_changes:
		return "none"
	values = []
	for change in candidate.spending_changes:
		if change.action == "stop":
			values.append(f"stop:{change.event_id}")
		else:
			values.append(f"reduce_to:{change.event_id}:{_decimal_text(change.amount or Decimal('0'))}")
	return "|".join(values)


def _make_output_row(
	request: Request,
	candidate: PlanCandidate | None,
	safe_today: Decimal,
	earliest_full,
	explanation: str | None = None,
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
			explanation or "No safe eligible payment plan completes within the forecast window.",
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
		_serialize_plan(candidate),
		earliest_full,
		_serialize_changes(candidate),
		explanation or "Deterministic forecast selected a safe plan within the request deadline.",
	)


def _evidence_for_request(root: Path, bundle, request: Request, client: OpenAICompatibleClient) -> dict[str, object]:
	messages = [
		{"message_id": message.message_id, "text": message.message_text, "source_type": message.source_type}
		for message in bundle.indexes.messages_by_user_id.get(request.user_id, ())
		if message.request_id in {None, request.request_id}
	]
	facts = client.extract_message_facts(request.request_id, messages) if messages else []
	image_facts: list[dict[str, object]] = []
	for image in bundle.indexes.images_by_related_event_id.values():
		for link in image:
			if link.user_id != request.user_id or link.request_id not in {None, request.request_id} or not link.related_event_id:
				continue
			event = bundle.indexes.events_by_event_id[link.related_event_id]
			if event.amount is not None:
				continue
			image_path = root / "dataset" / "media" / "images" / f"{link.image_id}.png"
			if image_path.is_file():
				fact = client.extract_image_amount(request.request_id, str(image_path), event.event_id)
				if fact is not None:
					image_facts.append(fact)
	return {"message_facts": facts, "image_facts": image_facts}


def run(root: Path, client: OpenAICompatibleClient | None = None) -> tuple[list[OutputRow], UsageRecorder]:
	bundle = load_dataset(root)
	recorder = client.recorder if client is not None else UsageRecorder()
	rates = rate_table_from_bundle(bundle)
	states: dict[str, EventState] = {}
	for profile in bundle.profiles:
		states[profile.user_id] = classify_events(
			tuple(
				normalize_event(event, profile, rates)
				for event in bundle.indexes.events_by_user_id.get(profile.user_id, ())
			)
		)
	rows: list[OutputRow] = []
	for request in bundle.requests:
		evidence = {"message_facts": [], "image_facts": []}
		if client is not None:
			client.interpret_request(request.request_id, request.request_text, request.request_type)
			evidence = _evidence_for_request(root, bundle, request, client)
		profile = bundle.indexes.profiles_by_user_id[request.user_id]
		event_state = states[request.user_id]
		message_facts = evidence.get("message_facts", [])
		image_facts = evidence.get("image_facts", [])
		validated_image_facts: list[dict[str, object]] = []
		if isinstance(image_facts, list):
			for fact in image_facts:
				if not isinstance(fact, dict):
					continue
				event_id = fact.get("event_id")
				event = bundle.indexes.events_by_event_id.get(event_id) if isinstance(event_id, str) else None
				if event is None or event.amount is not None:
					continue
				if str(fact.get("currency", event.currency)).strip() != event.currency:
					continue
				validated_image_facts.append({**fact, "action": "amend_amount"})
		all_facts = list(message_facts) if isinstance(message_facts, list) else []
		all_facts.extend(validated_image_facts)
		if all_facts:
			normalized = tuple(
				normalize_event(event, profile, rates)
				for event in bundle.indexes.events_by_user_id.get(request.user_id, ())
			)
			event_state = classify_events(list(resolve_conflicts(list(normalized), all_facts)))
		state = build_financial_state(profile, event_state, event_state.recurring_templates, request.request_date)
		safe_today = max_safe_today(state, request)
		earliest_full = earliest_safe_full_payment(state, request)
		candidates = generate_candidates(
			state,
			request,
			bundle.indexes.options_by_request_id.get(request.request_id, ()),
		)
		winner = rank_candidates(candidates, request.desired_completion_date)
		explanation = None
		if client is not None:
			explanation = client.explain_decision(
				request.request_id,
				{
					"amount_safe_to_pay": str(safe_today),
					"affordability_status": "not_affordable" if winner is None else "affordable_with_plan",
					"recommended_payment_method": None if winner is None else winner.recommended_payment_method,
					"payment_plan": _serialize_plan(winner),
					"spending_changes_needed": _serialize_changes(winner),
				},
				evidence,
			)
		rows.append(_make_output_row(request, winner, safe_today, earliest_full, explanation))
	validate_output(rows, bundle.requests, bundle.payment_options, bundle.indexes.profiles_by_user_id, bundle.financial_events)
	return rows, recorder


def main() -> None:
	root = Path(__file__).resolve().parents[1]
	recorder = UsageRecorder()
	client = OpenAICompatibleClient(recorder)
	if not client.offline and not (client.api_key and client.base_url and client.model):
		raise LLMError(
			"Full runs require configured LLM settings; set BUY_WAIT_OFFLINE=1 for an explicit deterministic run."
		)
	rows, recorder = run(root, client)
	bundle = load_dataset(root)
	output_path = root / "output.csv"
	with output_path.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
		writer.writeheader()
		for row in rows:
			writer.writerow(
				{
					"request_id": row.request_id,
					"amount_safe_to_pay": _decimal_text(row.amount_safe_to_pay),
					"affordability_status": row.affordability_status,
					"recommended_payment_method": row.recommended_payment_method,
					"payment_plan": row.payment_plan,
					"earliest_date_for_full_payment": row.earliest_date_for_full_payment.isoformat() if row.earliest_date_for_full_payment else "",
					"spending_changes_needed": row.spending_changes_needed,
					"decision_explanation": row.decision_explanation,
				}
			)
	if not recorder.records:
		for row in rows:
			recorder.add(row.request_id, "deterministic", "offline-engine", "explanation", status="fallback")
	write_usage_report(recorder.records, len(bundle.requests), root / "code" / "evaluation" / "usage_report.md")
	print(f"wrote={output_path} rows={len(rows)}")


if __name__ == "__main__":
	main()

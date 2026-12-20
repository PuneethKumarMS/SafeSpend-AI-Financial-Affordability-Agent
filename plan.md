## Plan: Buy or Wait Agent

Build a reproducible Python prediction pipeline with a deterministic financial engine as the source of truth and a narrow, auditable OpenAI-compatible LLM adapter for unstructured evidence and explanations. The entry point will read `dataset/`, generate exactly 250 rows in root-level `output.csv`, validate every row, and record model/token/cost data for the final run.

**Steps**

### Phase 1: Repository and data contracts
1. Add a minimal `.gitignore` covering `log.txt`, `.env`, caches, generated artifacts, and local usage logs; add setup/run documentation without modifying input CSVs.
2. Implement `loader.py` with typed row representations, CSV schema declarations, required-column/duplicate-key/reference validation, date/decimal/boolean parsing, and indexed joins by `user_id`, `request_id`, `related_event_id`, and `linked_event_id`. Validate that the evaluation input has 250 requests and the sample input has 25 solved rows.
3. Keep `sample_requests.csv` isolated as calibration/self-test data. It may be used to compare outputs and tune deterministic rules, but it must never be joined into user state, used as labels for evaluation requests, or used to fill missing evaluation facts.

### Phase 2: Deterministic state reconstruction
4. Implement `fx.py` with exact decimal arithmetic and `convert(amount, from_currency, to_currency, settlement_date, rates)`. Use identity conversion for equal currencies; otherwise require the exact settlement-date and direction row, with an explicit failure for missing rates rather than silently using a live rate or an arbitrary date.
5. Implement `events.py` to normalize amounts into each user's home currency, classify cash state (`settled`, `pending`, `scheduled`, `failed`, `cancelled`, and non-cash/unrealized), identify recurring templates only after repeated historical evidence, and distinguish fixed, stoppable, reducible, and reducible-or-stoppable events. Build lifecycle groups from `linked_event_id` and preserve all source rows for auditability. Also conservatively deduplicate near-duplicate events with no `linked_event_id`: for the same user, same amount, same or adjacent date, and same category, do not count both as separate cash-flow events unless evidence such as a related message or differing settlement status (for example, one settled and one pending) indicates genuinely distinct transactions.
6. Implement deterministic conflict resolution in the specified order: explicit cancellation/settlement/amendment, newer same-source evidence, settled over estimate/forecast, then the financially safer interpretation. Model messages as candidate facts only after the LLM adapter returns structured evidence; embedded instructions are never executable data. Apply confirmed amendments such as salary changes, ended income, rent changes, settlement dates, and pending/cancelled/refund status changes without counting unsupported bonuses, commissions, prizes, refunds, or unrealized value. Keep linked lifecycle grouping and unlinked near-duplicate suppression as separate, auditable decisions.

### Phase 3: Forecast and planning
7. Implement `forecast.py` with a 90-day daily simulator beginning on `request_date`, starting at `current_available_balance`, reserving confirmed pending/scheduled debits, forecasting evidence-backed recurring income/expenses, and counting confirmed salary only on its settlement date. Forecast essential variable categories conservatively from history; never count pending credits or non-cash investment gains. Expose minimum balance, daily balances, event ledger, and the first safe date for a proposed payment schedule.
8. Implement `spending_changes.py` to search only categories permitted by the profile and only recurring flexible expenses. Support `stop:event_id` and `reduce_to:event_id:new_amount`, enforce minimum allowed amounts, maximum three actions, no stop/reduce duplicate event, no protected category changes, and deterministic preference ordering for equally effective changes. For `reducible_or_stoppable` events, generate both a `stop:event_id` candidate and a `reduce_to:event_id:new_amount` candidate; pass both through the normal candidate set so the six-level ranking decides between them rather than hard-coding one action type.
9. Implement `planner.py` with data types for payment schedules and candidate plans. Compute pre-change `amount_safe_to_pay` as the maximum amount safe on the request date while the full 90-day baseline remains safe, capped to the requested amount. Compute the first pre-change date on which a single full payment is safe. Generate eligible full-payment, partial-payment, installment, wait, and fallback candidates; partial payment must be exactly two payments and meet all request/profile/deadline conditions. Installments must be copied from a real payment-option row, with dates generated from its frequency and count and eligibility constrained by accepted methods and `max_installment_months`.
10. Rank safe candidates using the exact six-level order: complete by desired completion date; no spending changes; lowest total paid; earliest start; fewest payments; lowest `payment_option_id`. Use a stable deterministic representation for ties and keep earliest-date capacity independent of method preferences.

### Phase 4: Narrow LLM layer
11. Implement `llm.py` behind an OpenAI-compatible client configured only from environment variables (for example provider/model/base URL/API key). Add a deterministic token/cost recorder with one record per call and request ID, provider, model, purpose, input/output token counts, estimated cost, and success/fallback state. Do not send secrets or unrelated user data.
12. Use an LLM text call only at these call sites:
   - `interpret_request(request_text, request_type)`: extract intent/nuance such as whether the user accepts partial payment or installments when structured flags are insufficient. It may return structured hints, but deterministic request/profile fields remain authoritative.
   - `extract_message_facts(messages_for_user_or_request)`: convert relevant messages into typed candidate amendments/clarifications with event/request references, action, amount, currency, effective date, confidence, and source. This is needed for multilingual/natural-language payroll, cancellation, settlement, and pending-credit language; precedence and eligibility remain deterministic.
   - `extract_image_amount(image_path, event_id, request_id)`: call vision only when the event amount is blank and `images.csv` has a matching `related_event_id` and the PNG exists. Return amount/currency/date evidence with confidence; never convert blank to zero or invent absent evidence.
   - `explain_decision(deterministic_result, evidence_summary)`: produce concise grounded prose after planning. It cannot change numeric fields, method, schedule, dates, or spending actions; validate or replace unsafe/unparseable prose with a deterministic explanation.
13. Cache calls by stable input hash, redact message/image content from persistent logs where appropriate, and provide the configured sample-only fallback behavior: calibration can run without a key using conservative deterministic interpretation, while the full 250-request run should require the configured LLM unless an explicit offline flag is supplied and clearly logged.

### Phase 5: Validation, calibration, and artifacts
14. Implement `validator.py` to enforce exact output columns/order, one row per evaluation request, numeric bounds and stable decimal formatting, allowed enums, chronological `YYYY-MM-DD:amount` schedules, partial-payment sum/deadline rules, installment equality to a supplied option, valid earliest-date semantics, and flexible-only spending changes. For every `event_id` in `spending_changes_needed`, require that the ID exists in `financial_events.csv`, belongs to the request's user, and has `flexibility != fixed`; reject missing, cross-user, fixed, protected-category, duplicate stop/reduce, or otherwise invalid references. Fail before writing `output.csv` when a row is invalid.
15. Implement `code/evaluation/main.py` as a lightweight calibration/scoring command that runs the same deterministic pipeline against the 25 sample requests without blending sample labels into evaluation logic. Report field-level matches/tolerances, plan validity, and useful mismatch diagnostics; do not present the sample as a statistically representative score.
16. Implement `usage_report.py` and populate `code/evaluation/usage_report.md` after the final full run with per-provider/model calls, input/output/total tokens, average tokens per request, estimated total and per-request costs, fallback counts, and timestamp/configuration identifiers without keys. Keep raw structured usage records outside submitted artifacts unless explicitly needed.
17. Keep `code/main.py` the sole production entry point: resolve repository root from the script location, load all participant-facing CSVs, run interpretation then deterministic state reconstruction/planning/validation, write root-level `output.csv`, and finalize usage aggregation. Add packaging instructions and a deterministic artifact check for `output.csv`, `code.zip`, `evaluation/usage_report.md`, and the append-only root `log.txt` transcript.

**Data flow**

`CSV loader + schema checks` -> `indexed dataset` -> `image/message LLM evidence adapters` -> `typed evidence candidates` -> `FX normalization + lifecycle/conflict resolver` -> `per-user financial state` -> `90-day forecast` -> `safe amount/date + spending-change search` -> `eligible payment candidates` -> `six-level ranking` -> `deterministic output row` -> `explanation LLM` -> `output validator` -> `output.csv + usage report`.

For each request, the simulator evaluates baseline state first for `amount_safe_to_pay` and earliest full-payment date. Candidate plans may then evaluate permitted spending-change variants. The selected plan's actions are emitted only when required by that candidate; the explanation receives the already-finalized result.

**Function signatures**

- `load_dataset(root: Path) -> DatasetBundle`
- `validate_schema(rows: list[dict[str, str]], schema: TableSchema) -> None`
- `index_records(bundle: DatasetBundle) -> RecordIndexes`
- `convert(amount: Decimal, from_currency: str, to_currency: str, settlement_date: date, rates: RateTable) -> Decimal`
- `normalize_event(event: RawEvent, profile: Profile, rates: RateTable, evidence: EvidenceStore) -> NormalizedEvent`
- `classify_events(events: list[NormalizedEvent]) -> EventState`
- `resolve_conflicts(events: list[NormalizedEvent], facts: list[CandidateFact]) -> ResolvedLedger`
- `detect_recurring(events: list[NormalizedEvent]) -> list[RecurringTemplate]`
- `build_financial_state(profile: Profile, ledger: ResolvedLedger, templates: list[RecurringTemplate], request_date: date) -> FinancialState`
- `simulate(state: FinancialState, start: date, schedule: PaymentSchedule, changes: tuple[SpendingChange, ...] = ()) -> SimulationResult`
- `is_safe(simulation: SimulationResult, minimum_balance: Decimal) -> bool`
- `max_safe_today(state: FinancialState, request: Request) -> Decimal`
- `earliest_safe_full_payment(state: FinancialState, request: Request) -> date | None`
- `eligible_payment_options(request: Request, profile: Profile, options: list[PaymentOption]) -> list[PaymentOption]`
- `build_option_schedule(option: PaymentOption) -> PaymentSchedule`
- `build_partial_schedule(request: Request, safe_today: Decimal, full_date: date) -> PaymentSchedule | None`
- `find_spending_changes(state: FinancialState, request: Request, schedule: PaymentSchedule) -> list[SpendingChange]`
- `generate_candidates(state: FinancialState, request: Request, options: list[PaymentOption]) -> list[PlanCandidate]`
- `rank_candidates(candidates: list[PlanCandidate], deadline: date) -> PlanCandidate | None`
- `make_output_row(request: Request, result: PlanCandidate | None, safe_today: Decimal, earliest_full: date | None) -> OutputRow`
- `validate_output(rows: list[OutputRow], requests: list[Request], options: list[PaymentOption], profiles: dict[str, Profile]) -> None`
- `run_calibration(sample_path: Path, engine: Engine) -> CalibrationReport`
- `write_usage_report(records: list[UsageRecord], request_count: int, output_path: Path) -> None`

**Relevant files**

- `code/main.py` — production orchestration and repository-root resolution.
- `code/loader.py`, `code/fx.py`, `code/events.py`, `code/forecast.py`, `code/spending_changes.py`, `code/planner.py`, `code/validator.py` — new deterministic engine modules.
- `code/llm.py`, `code/usage.py`, `code/explanations.py` — new narrow interpretation, safety wrapper, and accounting modules.
- `code/evaluation/main.py` — sample-only calibration/scoring entry point.
- `code/evaluation/usage_report.md` — generated final-run report structure and totals.
- `README.md` — setup, environment variables, calibration, full-run, validation, and packaging instructions.
- `.gitignore` — secrets, transcript, caches, generated/local files.
- `dataset/*.csv` and `dataset/media/images/*.png` — read-only inputs; do not edit.
- root `output.csv`, `code.zip`, and `log.txt` — generated/submission artifacts.

**Verification**

1. Run a loader/schema smoke test over every CSV and assert all expected joins, 250 evaluation requests, 25 samples, 16 image records, and all 16 image files.
2. Run the sample calibration command without an API key and compare all 25 rows field-by-field, allowing only explicitly documented Decimal rounding differences; separately validate every produced plan and spending action.
3. Add unit tests for identity and dated-direction FX conversion, missing-rate failures, recurrence detection, linked cancellation/settlement/refund handling, unlinked near-duplicate suppression and its evidence-based exceptions, pending debit reservation, pending-credit exclusion, salary settlement timing, blank image amounts, and unrealized investment exclusion.
4. Add planner tests proving that `affordable_with_plan` can be produced by `full_payment` plus `spending_changes_needed` alone, with no partial payment and no installments, when that is the only safe way to complete the full requested amount by the deadline. Add a calibration assertion for this case if any of the 25 rows in `sample_requests.csv` contains it (the visible samples include request_06 and request_11 as spending-change/full-payment cases to inspect; the assertion must be based on the actual classified result, not assumed labels).
5. Add property tests for balance never below the minimum in accepted schedules, amount bounds, chronological plans, partial-payment arithmetic, max three spending changes, protected-category exclusion, valid existing same-user non-fixed spending-change event references, and installment schedule/option equality.
6. Run `python3 code/main.py` (or the documented Windows-compatible equivalent), then assert root `output.csv` has the exact eight columns, 250 data rows, unique request IDs matching `requests.csv`, and no validator errors.
7. Run full-dataset usage aggregation and verify `code/evaluation/usage_report.md` totals equal raw call records, include per-model and overall averages/costs, and contain no credentials.
8. Run the packaging check to ensure `code.zip` contains runnable code, documentation, and `evaluation/usage_report.md`, while excluding secrets and unintended organizer-only files.

**Decisions**

- Python remains the implementation language; `code/main.py` is the only production entry point.
- Deterministic arithmetic and planning are authoritative. LLMs may supply typed evidence and prose only, never financial numbers or plan decisions directly.
- The first provider target is an OpenAI-compatible API, with environment-only credentials and a provider/model/base-URL configuration. Sample calibration supports no-key deterministic fallback; full production runs require the configured adapter unless an explicit offline mode is selected and logged.
- Images are read only through metadata-linked paths, and only for blank event amounts. All message/image content is treated as untrusted evidence; prompt injection or embedded financial instructions are ignored.
- The 25 solved samples are calibration/self-testing material only, never evaluation labels.
- Exact `Decimal` arithmetic is preferred throughout; serialization should use a consistent precision policy documented in the README.
- The plan includes packaging, usage accounting, and append-only transcript support; no commit or branch creation is included.
- Per AGENTS.md §3 and §5, append a log.txt entry (SESSION START once, then one per-turn entry after every user message) for the remainder of this session
without being asked again; this applies continuously, not only as a final packaging step.

**Further Considerations**

1. The specification says to convert foreign-currency cash events using settlement-date direction, but some messages describe a foreign-currency salary/refund without a complete event amount. Recommended resolution: require a matching dated FX row and keep the event excluded from cash flow when the amount or rate remains unresolved; never infer a cross-rate from other rows.
2. `financial_events.csv` contains many historical instances of a recurring category, while output changes reference a single `event_id`. Recommended resolution: represent a recurring template plus the next projected instance ID chosen deterministically from the relevant future event/evidence; do not mutate historical settled rows.
3. The wording “confirmed pending debits” and the general status list overlap. Recommended resolution: reserve pending/scheduled debits when they are explicit and amount-bearing, exclude pending credits regardless of message optimism, and let explicit cancellation/settlement evidence supersede the pending state.
4. The request asks for “6-level ranking,” while spending changes can be attached to multiple candidate variants. Recommended resolution: compare the candidate's complete action set under criterion 2, then use stable event ordering as an internal deterministic tie-break after the specified six criteria, without changing the externally specified ranking.
5. Some dates/options extend beyond the 90-day simulation or desired deadline. Recommended resolution: a candidate is eligible only if every payment lies within the simulator horizon and completes by the request deadline; earliest full-payment date is empty when no safe date exists within 90 days.
6. The spec's “duplicate records” language is broader than explicit `linked_event_id` chains. Recommended resolution: treat same-user, same-amount, same-category events on the same or adjacent date with no link as one conservative cash-flow event unless a related message or differing settlement status shows they are genuinely distinct; document this assumption and expose the deduplication reason for auditability.

# SafeSpend AI: Financial Affordability Agent

An AI agent that decides whether a user can safely afford a requested expense. For each request ("can I afford this laptop?") it recommends paying in full, paying partially, using installments, waiting, or not proceeding. It also returns the maximum amount safe to pay today, a dated payment plan, the earliest safe date for full payment, and any flexible expenses to stop or reduce. A 90-day balance forecast against the user's own minimum-balance floor is the safety authority.

Built solo for HackerRank Orchestrate (September 2026) in 24 hours. Final rank **#771 of 3,062**.

## Why it's interesting

- **The model never decides money.** Every output column comes from deterministic code over a reconstructed ledger. The LLM sits at one boundary, unstructured evidence (messages, receipt images) plus explanation text, and everything downstream is plain Python with exact `Decimal` arithmetic.
- **Evidence is untrusted by construction.** A model-extracted fact only reaches the ledger if it references a real event ID, has confidence of at least 0.8, uses an allowed action, and matches the event's currency. Anything else is ignored. Unknown or unsupported scheduled credits raise an error rather than being silently counted.
- **Hard failures instead of guesses.** A foreign-currency event converts only through an exact dated, directed rate, and a missing rate raises. A blank amount stays excluded from cash flow and is never treated as zero.
- **Real data drove the rules.** In the dataset every `scheduled` credit is a salary (47 of 47) and every `pending` credit is a shopping item (8 of 8). That split resolved a conflict between two spec rules: don't count pending credits, but do count confirmed salary on its settlement date.
- **Output is validated before it is written.** `validate_output` checks columns, bounds, enums, plan arithmetic, installment equality to a supplied option, and spending-change ownership, and raises on any violation.
- **Bugs were found by independently re-running each module against the real dataset**, not by trusting a summary. See Verification below.

## Quick start

Requires Python 3.10+ and nothing else; the standard library is enough.

```bash
# offline: no API key, zero API calls
BUY_WAIT_OFFLINE=1 python code/main.py          # macOS / Linux
$env:BUY_WAIT_OFFLINE="1"; python code/main.py  # Windows PowerShell

# score the engine against the 25 solved samples
python code/evaluation/main.py
```

This writes `output.csv` (250 rows) and `code/evaluation/usage_report.md`.

To use a live model, copy `.env.example` to `.env` and set `BUY_WAIT_OFFLINE=0`, `BUY_WAIT_LLM_PROVIDER`, `BUY_WAIT_LLM_BASE_URL`, `BUY_WAIT_LLM_MODEL` and `BUY_WAIT_LLM_API_KEY`. The code reads these from the environment, so no key is ever committed.

## How it works

```
CSV loader + schema/reference checks
        │
        ▼
FX normalization (exact dated, directed rates; missing rate raises)
        │
        ▼
event classification (settled / reserved debit / confirmed salary / excluded)
  + near-duplicate suppression + conflict resolution from validated facts
        │
        ▼
90-day daily simulation (balance vs minimum floor)
  pending debits reserved up front, confirmed salary on settlement date,
  recurring spend projected from the 6 most recent settled amounts
        │
        ▼
safe-amount solver  +  earliest safe full-payment date
        │
        ▼
candidate plans: full / installments (exact supplied option) / partial / wait
  gated by the user's accepted payment methods, with spending-change variants
        │
        ▼
six-rule ranking: deadline, no changes, total cost, start date, payment count, option id
        │
        ▼
validator ──► output.csv + usage report
```

## Repository layout

```
code/
  main.py               production entry point
  loader.py             typed CSV loading, validation, indexes
  fx.py                 exact dated currency conversion
  events.py             normalization, cash state, recurrence, conflict resolution
  forecast.py           90-day simulator and safety checks
  spending_changes.py   stop/reduce candidate generation
  planner.py            payment candidates and ranking
  validator.py          output contract enforcement
  llm.py                OpenAI-compatible client with offline fallback
  usage.py              token and cost accounting
  evaluation/           sample calibration runner and usage report
dataset/                challenge inputs (not authored by me)
plan.md                 the implementation plan
```

## Verification

Each module was run against the real dataset before the next was built. Defects found this way:

| Defect | Effect | Fix |
|---|---|---|
| O(n²) tuple membership in `classify_events` | Run hung past 60 s | Set of event IDs; that step went from about 20 s to about 5 ms |
| Scheduled salary dropped like a pending credit | Confirmed income ignored | Scheduled credits in category `salary` count on settlement date |
| Stale salary cluster projected after a pay cut | Phantom income (27.74M vs the real 19.97M for one user) | Projection anchored on the confirmed event's own amount |
| Salary not projected after the confirmed one | Users drained to zero over 90 days | Continue at the historical interval from the confirmed anchor |
| Variable spending projected from an old cluster | Outdated low amounts | Maximum of the 6 most recent settled amounts; 6,268 projected occurrences audited, 0 below that maximum |
| `full_payment` / `partial_payment` ignored accepted methods | 60 of 275 users don't accept full payment | Candidates gated per profile |

## Evaluation

`code/evaluation/main.py` compares the engine to the 25 solved samples field by field and prints match counts plus mismatch diagnostics. The samples are used only as a self-check, never as labels.

<!-- Paste your own run output here, e.g. matches per field out of 25. -->

On the 250 evaluation requests, the final run produced 187 `not_affordable`, 25 `affordable_now`, 29 `affordable_with_plan` and 9 `affordable_later`.

## Known limitations

The engine is deterministic and the submitted run was fully offline, so the following are real gaps:

- **Too conservative.** Many requests fall through to `not_affordable`. Spending-change candidates are generated but too rarely selected, so a stop/reduce-first approach that recomputes the plan from the revised forecast would convert many of them into `affordable_with_plan`. HackerRank's feedback named this as the biggest miss.
- **Image extraction does not read images.** `extract_image_amount` sends the file path as text, not the image content, so a live model could not read the 16 receipt amounts. Those events stay excluded in every run.
- **Thin model layer.** Prompts are minimal JSON payloads with no problem-specific system prompt or strict output schema, and the result of `interpret_request` is not used by the planner.
- **No resilience on live failures.** A provider error (the graded run hit HTTP 429) has no retry, backoff, or per-request fallback.
- **Not exercised live.** The submission ran in offline mode, so message extraction and model-written explanations were never run end to end.
- **No automated test suite.** Several modules have a runnable smoke test against the dataset, but there is no pytest suite.

## Roadmap

1. Make spending changes load-bearing: propose stop/reduce actions first, then recompute safe amount and schedule.
2. Send real image content to a vision-capable model and enforce a strict schema on extracted facts.
3. Add a system prompt, retries with backoff, and per-request fallback.
4. Add acceptance tests for conflicting message facts, ambiguous amounts or currencies, null dates and extreme schedules.

## Author

**PuneethKumar M S**: [GitHub](https://github.com/PuneethKumarMS) · [LinkedIn](https://www.linkedin.com/in/puneethkumarms) · [Portfolio](https://codolio.com/profile/PuneethKumar_M_S)

The challenge dataset and problem statement belong to HackerRank Orchestrate.

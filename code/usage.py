"""Deterministic model-usage accounting and report generation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class UsageRecord:
    request_id: str
    provider: str
    model: str
    purpose: str
    input_tokens: int
    output_tokens: int
    estimated_cost: Decimal
    status: str
    timestamp: str

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class UsageRecorder:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def add(
        self,
        request_id: str,
        provider: str,
        model: str,
        purpose: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost: Decimal = Decimal("0"),
        status: str = "success",
    ) -> UsageRecord:
        record = UsageRecord(
            request_id,
            provider,
            model,
            purpose,
            input_tokens,
            output_tokens,
            estimated_cost,
            status,
            datetime.now(timezone.utc).isoformat(),
        )
        self.records.append(record)
        return record


def write_usage_report(
    records: Iterable[UsageRecord],
    request_count: int,
    output_path: Path,
) -> None:
    records = tuple(records)
    by_model: dict[tuple[str, str], list[UsageRecord]] = defaultdict(list)
    for record in records:
        by_model[(record.provider, record.model)].append(record)
    total_input = sum(record.input_tokens for record in records)
    total_output = sum(record.output_tokens for record in records)
    total_tokens = total_input + total_output
    total_cost = sum((record.estimated_cost for record in records), Decimal("0"))
    fallbacks = sum(record.status == "fallback" for record in records)
    lines = [
        "# Usage Report",
        "",
        f"- Requests processed: {request_count}",
        f"- Model calls: {len(records)}",
        f"- Fallback calls: {fallbacks}",
        f"- Input tokens: {total_input}",
        f"- Output tokens: {total_output}",
        f"- Total tokens: {total_tokens}",
        f"- Average tokens per request: {Decimal(total_tokens) / request_count if request_count else Decimal('0'):.2f}",
        f"- Estimated total cost: {total_cost:.8f}",
        f"- Estimated cost per request: {(total_cost / request_count) if request_count else Decimal('0'):.8f}",
        "",
        "## By Provider and Model",
        "",
        "| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | Estimated cost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (provider, model), grouped in sorted(by_model.items()):
        input_tokens = sum(record.input_tokens for record in grouped)
        output_tokens = sum(record.output_tokens for record in grouped)
        cost = sum((record.estimated_cost for record in grouped), Decimal("0"))
        lines.append(
            f"| {provider} | {model} | {len(grouped)} | {input_tokens} | {output_tokens} | "
            f"{input_tokens + output_tokens} | {cost:.8f} |"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
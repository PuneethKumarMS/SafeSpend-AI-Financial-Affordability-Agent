"""Validated, typed loading of the Buy or Wait dataset."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar


class LoaderError(ValueError):
    """Raised when a participant-facing dataset contract is invalid."""


T = TypeVar("T")
Parser = Callable[[str, str], Any]


@dataclass(frozen=True)
class TableSchema(Generic[T]):
    name: str
    columns: tuple[str, ...]
    required_columns: frozenset[str]
    key_columns: tuple[str, ...]
    parser: Parser
    row_type: type[T] | None = None


@dataclass(frozen=True)
class Profile:
    user_id: str
    home_currency: str
    current_available_balance: Decimal
    minimum_balance_to_keep: Decimal
    financial_priorities: tuple[str, ...]
    expense_categories_to_protect: tuple[str, ...]
    expense_categories_user_is_willing_to_reduce: tuple[str, ...]
    expense_categories_user_is_willing_to_stop: tuple[str, ...]
    payment_methods_user_will_consider: tuple[str, ...]
    max_installment_months: int | None


@dataclass(frozen=True)
class Request:
    request_id: str
    user_id: str
    request_date: date
    request_type: str
    requested_amount: Decimal
    desired_completion_date: date
    allows_partial_payment: bool
    request_text: str


@dataclass(frozen=True)
class SampleRequest(Request):
    amount_safe_to_pay: Decimal
    affordability_status: str
    recommended_payment_method: str
    payment_plan: str
    earliest_date_for_full_payment: date | None
    spending_changes_needed: str
    decision_explanation: str


@dataclass(frozen=True)
class FinancialEvent:
    event_id: str
    user_id: str
    event_type: str
    description: str
    category: str
    direction: str
    amount: Decimal | None
    currency: str
    event_date: date
    settlement_date: date | None
    status: str
    linked_event_id: str | None
    flexibility: str
    minimum_allowed_amount: Decimal | None


@dataclass(frozen=True)
class ExchangeRate:
    rate_date: date
    from_currency: str
    to_currency: str
    rate: Decimal


@dataclass(frozen=True)
class PaymentOption:
    payment_option_id: str
    request_id: str
    payment_method: str
    payment_amount: Decimal
    number_of_payments: int
    first_payment_date: date
    payment_frequency_days: int | None
    financing_fee: Decimal
    total_payable_amount: Decimal


@dataclass(frozen=True)
class Message:
    message_id: str
    user_id: str
    request_id: str | None
    related_event_id: str | None
    sent_at: datetime
    source_type: str
    message_text: str


@dataclass(frozen=True)
class ImageLink:
    image_id: str
    user_id: str
    request_id: str | None
    related_event_id: str | None


@dataclass(frozen=True)
class RecordIndexes:
    profiles_by_user_id: dict[str, Profile]
    requests_by_request_id: dict[str, Request]
    events_by_user_id: dict[str, tuple[FinancialEvent, ...]]
    events_by_event_id: dict[str, FinancialEvent]
    events_by_linked_event_id: dict[str, tuple[FinancialEvent, ...]]
    options_by_request_id: dict[str, tuple[PaymentOption, ...]]
    messages_by_user_id: dict[str, tuple[Message, ...]]
    messages_by_request_id: dict[str, tuple[Message, ...]]
    messages_by_related_event_id: dict[str, tuple[Message, ...]]
    images_by_user_id: dict[str, tuple[ImageLink, ...]]
    images_by_request_id: dict[str, tuple[ImageLink, ...]]
    images_by_related_event_id: dict[str, tuple[ImageLink, ...]]


@dataclass(frozen=True)
class DatasetBundle:
    profiles: tuple[Profile, ...]
    requests: tuple[Request, ...]
    sample_requests: tuple[SampleRequest, ...]
    financial_events: tuple[FinancialEvent, ...]
    exchange_rates: tuple[ExchangeRate, ...]
    payment_options: tuple[PaymentOption, ...]
    messages: tuple[Message, ...]
    images: tuple[ImageLink, ...]
    output_template: tuple[dict[str, str], ...]
    indexes: RecordIndexes


OUTPUT_COLUMNS = (
    "request_id",
    "amount_safe_to_pay",
    "affordability_status",
    "recommended_payment_method",
    "payment_plan",
    "earliest_date_for_full_payment",
    "spending_changes_needed",
    "decision_explanation",
)


def _required(value: str, field: str, table: str, row_number: str) -> str:
    value = value.strip()
    if not value:
        raise LoaderError(f"{table} row {row_number}: {field} is required")
    return value


def parse_date(value: str, field: str, table: str, row_number: str) -> date:
    raw = _required(value, field, table, row_number)
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise LoaderError(f"{table} row {row_number}: invalid date in {field}: {raw!r}") from exc


def parse_optional_date(value: str, field: str, table: str, row_number: str) -> date | None:
    return None if not value.strip() else parse_date(value, field, table, row_number)


def parse_datetime(value: str, field: str, table: str, row_number: str) -> datetime:
    raw = _required(value, field, table, row_number)
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise LoaderError(f"{table} row {row_number}: invalid datetime in {field}: {raw!r}") from exc


def parse_decimal(value: str, field: str, table: str, row_number: str) -> Decimal:
    raw = _required(value, field, table, row_number)
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise LoaderError(f"{table} row {row_number}: invalid decimal in {field}: {raw!r}") from exc


def parse_optional_decimal(value: str, field: str, table: str, row_number: str) -> Decimal | None:
    return None if not value.strip() else parse_decimal(value, field, table, row_number)


def parse_int(value: str, field: str, table: str, row_number: str) -> int:
    raw = _required(value, field, table, row_number)
    try:
        return int(raw)
    except ValueError as exc:
        raise LoaderError(f"{table} row {row_number}: invalid integer in {field}: {raw!r}") from exc


def parse_optional_int(value: str, field: str, table: str, row_number: str) -> int | None:
    return None if not value.strip() else parse_int(value, field, table, row_number)


def parse_bool(value: str, field: str, table: str, row_number: str) -> bool:
    raw = _required(value, field, table, row_number).lower()
    if raw in {"true", "1", "yes"}:
        return True
    if raw in {"false", "0", "no"}:
        return False
    raise LoaderError(f"{table} row {row_number}: invalid boolean in {field}: {value!r}")


def parse_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split("|") if part.strip())


def _text(value: str, field: str, table: str, row_number: str) -> str:
    return _required(value, field, table, row_number)


def validate_schema(rows: list[dict[str, str]], schema: TableSchema[Any]) -> None:
    """Validate columns and unique key values before typed row construction."""
    if not rows:
        raise LoaderError(f"{schema.name}: CSV has no data rows")
    actual_columns = set(rows[0])
    missing = schema.required_columns - actual_columns
    if missing:
        raise LoaderError(f"{schema.name}: missing required columns: {sorted(missing)}")
    seen: set[tuple[str, ...]] = set()
    for row_number, row in enumerate(rows, start=2):
        key = tuple(row[column].strip() for column in schema.key_columns)
        if any(not value for value in key):
            raise LoaderError(f"{schema.name} row {row_number}: blank key {schema.key_columns}")
        if key in seen:
            raise LoaderError(f"{schema.name} row {row_number}: duplicate key {key}")
        seen.add(key)


def _read_rows(path: Path, schema: TableSchema[Any]) -> list[dict[str, str]]:
    if not path.is_file():
        raise LoaderError(f"Missing dataset file: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise LoaderError(f"{schema.name}: CSV has no header")
        if None in reader.fieldnames:
            raise LoaderError(f"{schema.name}: CSV has an unnamed column")
        rows = list(reader)
    validate_schema(rows, schema)
    return rows


def _parse_rows(rows: list[dict[str, str]], schema: TableSchema[T]) -> tuple[T, ...]:
    if schema.row_type is None:
        return tuple(rows)  # type: ignore[return-value]
    parsed: list[T] = []
    for row_number, row in enumerate(rows, start=2):
        try:
            parsed.append(schema.parser(row, str(row_number)))
        except LoaderError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise LoaderError(f"{schema.name} row {row_number}: invalid value: {exc}") from exc
    return tuple(parsed)


def _optional_text(value: str) -> str | None:
    return value.strip() or None


def _profile(row: dict[str, str], n: str) -> Profile:
    return Profile(
        _text(row["user_id"], "user_id", "financial_profiles", n),
        _text(row["home_currency"], "home_currency", "financial_profiles", n),
        parse_decimal(row["current_available_balance"], "current_available_balance", "financial_profiles", n),
        parse_decimal(row["minimum_balance_to_keep"], "minimum_balance_to_keep", "financial_profiles", n),
        parse_list(row["financial_priorities"]),
        parse_list(row["expense_categories_to_protect"]),
        parse_list(row["expense_categories_user_is_willing_to_reduce"]),
        parse_list(row["expense_categories_user_is_willing_to_stop"]),
        parse_list(row["payment_methods_user_will_consider"]),
        parse_optional_int(row["max_installment_months"], "max_installment_months", "financial_profiles", n),
    )


def _request(row: dict[str, str], n: str) -> Request:
    return Request(
        _text(row["request_id"], "request_id", "requests", n),
        _text(row["user_id"], "user_id", "requests", n),
        parse_date(row["request_date"], "request_date", "requests", n),
        _text(row["request_type"], "request_type", "requests", n),
        parse_decimal(row["requested_amount"], "requested_amount", "requests", n),
        parse_date(row["desired_completion_date"], "desired_completion_date", "requests", n),
        parse_bool(row["allows_partial_payment"], "allows_partial_payment", "requests", n),
        _text(row["request_text"], "request_text", "requests", n),
    )


def _sample_request(row: dict[str, str], n: str) -> SampleRequest:
    base = _request(row, n)
    return SampleRequest(
        **base.__dict__,
        amount_safe_to_pay=parse_decimal(row["amount_safe_to_pay"], "amount_safe_to_pay", "sample_requests", n),
        affordability_status=_text(row["affordability_status"], "affordability_status", "sample_requests", n),
        recommended_payment_method=_text(row["recommended_payment_method"], "recommended_payment_method", "sample_requests", n),
        payment_plan=_text(row["payment_plan"], "payment_plan", "sample_requests", n),
        earliest_date_for_full_payment=parse_optional_date(row["earliest_date_for_full_payment"], "earliest_date_for_full_payment", "sample_requests", n),
        spending_changes_needed=_text(row["spending_changes_needed"], "spending_changes_needed", "sample_requests", n),
        decision_explanation=_text(row["decision_explanation"], "decision_explanation", "sample_requests", n),
    )


def _event(row: dict[str, str], n: str) -> FinancialEvent:
    return FinancialEvent(
        _text(row["event_id"], "event_id", "financial_events", n),
        _text(row["user_id"], "user_id", "financial_events", n),
        _text(row["event_type"], "event_type", "financial_events", n),
        _text(row["description"], "description", "financial_events", n),
        _text(row["category"], "category", "financial_events", n),
        _text(row["direction"], "direction", "financial_events", n),
        parse_optional_decimal(row["amount"], "amount", "financial_events", n),
        _text(row["currency"], "currency", "financial_events", n),
        parse_date(row["event_date"], "event_date", "financial_events", n),
        parse_optional_date(row["settlement_date"], "settlement_date", "financial_events", n),
        _text(row["status"], "status", "financial_events", n),
        _optional_text(row["linked_event_id"]),
        _text(row["flexibility"], "flexibility", "financial_events", n),
        parse_optional_decimal(row["minimum_allowed_amount"], "minimum_allowed_amount", "financial_events", n),
    )


def _rate(row: dict[str, str], n: str) -> ExchangeRate:
    return ExchangeRate(
        parse_date(row["rate_date"], "rate_date", "exchange_rates", n),
        _text(row["from_currency"], "from_currency", "exchange_rates", n),
        _text(row["to_currency"], "to_currency", "exchange_rates", n),
        parse_decimal(row["rate"], "rate", "exchange_rates", n),
    )


def _option(row: dict[str, str], n: str) -> PaymentOption:
    return PaymentOption(
        _text(row["payment_option_id"], "payment_option_id", "request_payment_options", n),
        _text(row["request_id"], "request_id", "request_payment_options", n),
        _text(row["payment_method"], "payment_method", "request_payment_options", n),
        parse_decimal(row["payment_amount"], "payment_amount", "request_payment_options", n),
        parse_int(row["number_of_payments"], "number_of_payments", "request_payment_options", n),
        parse_date(row["first_payment_date"], "first_payment_date", "request_payment_options", n),
        parse_optional_int(row["payment_frequency_days"], "payment_frequency_days", "request_payment_options", n),
        parse_decimal(row["financing_fee"], "financing_fee", "request_payment_options", n),
        parse_decimal(row["total_payable_amount"], "total_payable_amount", "request_payment_options", n),
    )


def _message(row: dict[str, str], n: str) -> Message:
    return Message(
        _text(row["message_id"], "message_id", "messages", n),
        _text(row["user_id"], "user_id", "messages", n),
        _optional_text(row["request_id"]),
        _optional_text(row["related_event_id"]),
        parse_datetime(row["sent_at"], "sent_at", "messages", n),
        _text(row["source_type"], "source_type", "messages", n),
        _text(row["message_text"], "message_text", "messages", n),
    )


def _image(row: dict[str, str], n: str) -> ImageLink:
    return ImageLink(
        _text(row["image_id"], "image_id", "images", n),
        _text(row["user_id"], "user_id", "images", n),
        _optional_text(row["request_id"]),
        _optional_text(row["related_event_id"]),
    )


def _schema(name: str, columns: tuple[str, ...], key: tuple[str, ...], parser: Parser, row_type: type[Any]) -> TableSchema[Any]:
    return TableSchema(name, columns, frozenset(columns), key, parser, row_type)


SCHEMAS = {
    "financial_profiles": _schema("financial_profiles", ("user_id", "home_currency", "current_available_balance", "minimum_balance_to_keep", "financial_priorities", "expense_categories_to_protect", "expense_categories_user_is_willing_to_reduce", "expense_categories_user_is_willing_to_stop", "payment_methods_user_will_consider", "max_installment_months"), ("user_id",), _profile, Profile),
    "requests": _schema("requests", ("request_id", "user_id", "request_date", "request_type", "requested_amount", "desired_completion_date", "allows_partial_payment", "request_text"), ("request_id",), _request, Request),
    "sample_requests": _schema("sample_requests", ("request_id", "user_id", "request_date", "request_type", "requested_amount", "desired_completion_date", "allows_partial_payment", "request_text", "amount_safe_to_pay", "affordability_status", "recommended_payment_method", "payment_plan", "earliest_date_for_full_payment", "spending_changes_needed", "decision_explanation"), ("request_id",), _sample_request, SampleRequest),
    "financial_events": _schema("financial_events", ("event_id", "user_id", "event_type", "description", "category", "direction", "amount", "currency", "event_date", "settlement_date", "status", "linked_event_id", "flexibility", "minimum_allowed_amount"), ("event_id",), _event, FinancialEvent),
    "exchange_rates": _schema("exchange_rates", ("rate_date", "from_currency", "to_currency", "rate"), ("rate_date", "from_currency", "to_currency"), _rate, ExchangeRate),
    "request_payment_options": _schema("request_payment_options", ("payment_option_id", "request_id", "payment_method", "payment_amount", "number_of_payments", "first_payment_date", "payment_frequency_days", "financing_fee", "total_payable_amount"), ("payment_option_id",), _option, PaymentOption),
    "messages": _schema("messages", ("message_id", "user_id", "request_id", "related_event_id", "sent_at", "source_type", "message_text"), ("message_id",), _message, Message),
    "images": _schema("images", ("image_id", "user_id", "request_id", "related_event_id"), ("image_id",), _image, ImageLink),
    "output": TableSchema("output", OUTPUT_COLUMNS, frozenset(OUTPUT_COLUMNS), ("request_id",), lambda row, n: row, None),
}


def _group_by(records: tuple[T, ...], key: Callable[[T], str | None]) -> dict[str, tuple[T, ...]]:
    grouped: dict[str, list[T]] = {}
    for record in records:
        value = key(record)
        if value is not None:
            grouped.setdefault(value, []).append(record)
    return {value: tuple(items) for value, items in grouped.items()}


def _validate_references(bundle_parts: dict[str, tuple[Any, ...]]) -> None:
    users = {item.user_id for item in bundle_parts["financial_profiles"]}
    requests = {item.request_id for item in bundle_parts["requests"]}
    requests.update(item.request_id for item in bundle_parts["sample_requests"])
    events = {item.event_id for item in bundle_parts["financial_events"]}
    for item in bundle_parts["requests"]:
        if item.user_id not in users:
            raise LoaderError(f"requests: {item.request_id} references unknown user_id {item.user_id}")
    for item in bundle_parts["financial_events"]:
        if item.user_id not in users:
            raise LoaderError(f"financial_events: {item.event_id} references unknown user_id {item.user_id}")
        if item.linked_event_id is not None and item.linked_event_id not in events:
            raise LoaderError(f"financial_events: {item.event_id} references unknown linked_event_id {item.linked_event_id}")
    for item in bundle_parts["request_payment_options"]:
        if item.request_id not in requests:
            raise LoaderError(f"request_payment_options: {item.payment_option_id} references unknown request_id {item.request_id}")
    for table_name in ("messages", "images"):
        for item in bundle_parts[table_name]:
            if item.user_id not in users:
                raise LoaderError(f"{table_name}: {item.user_id} references unknown user_id")
            if item.request_id is not None and item.request_id not in requests:
                raise LoaderError(f"{table_name}: {item.request_id} references unknown request_id")
            if item.related_event_id is not None and item.related_event_id not in events:
                raise LoaderError(f"{table_name}: {item.related_event_id} references unknown related_event_id")


def index_records(bundle: DatasetBundle) -> RecordIndexes:
    """Build deterministic indexes for user, request, linked-event, and evidence joins."""
    return RecordIndexes(
        {item.user_id: item for item in bundle.profiles},
        {item.request_id: item for item in bundle.requests},
        _group_by(bundle.financial_events, lambda item: item.user_id),
        {item.event_id: item for item in bundle.financial_events},
        _group_by(bundle.financial_events, lambda item: item.linked_event_id),
        _group_by(bundle.payment_options, lambda item: item.request_id),
        _group_by(bundle.messages, lambda item: item.user_id),
        _group_by(bundle.messages, lambda item: item.request_id),
        _group_by(bundle.messages, lambda item: item.related_event_id),
        _group_by(bundle.images, lambda item: item.user_id),
        _group_by(bundle.images, lambda item: item.request_id),
        _group_by(bundle.images, lambda item: item.related_event_id),
    )


def load_dataset(root: Path) -> DatasetBundle:
    """Load and validate all participant-facing tables under ``root/dataset``."""
    dataset_dir = root / "dataset"
    rows = {name: _read_rows(dataset_dir / f"{name}.csv", schema) for name, schema in SCHEMAS.items() if name != "output"}
    rows["output"] = _read_rows(dataset_dir / "output.csv", SCHEMAS["output"])
    parts = {
        name: _parse_rows(table_rows, SCHEMAS[name])
        for name, table_rows in rows.items()
    }
    if len(parts["requests"]) != 250:
        raise LoaderError(f"requests.csv must contain 250 rows, found {len(parts['requests'])}")
    if len(parts["sample_requests"]) != 25:
        raise LoaderError(f"sample_requests.csv must contain 25 rows, found {len(parts['sample_requests'])}")
    _validate_references(parts)
    provisional = DatasetBundle(
        profiles=parts["financial_profiles"],
        requests=parts["requests"],
        sample_requests=parts["sample_requests"],
        financial_events=parts["financial_events"],
        exchange_rates=parts["exchange_rates"],
        payment_options=parts["request_payment_options"],
        messages=parts["messages"],
        images=parts["images"],
        output_template=parts["output"],
        indexes=None,  # type: ignore[arg-type]
    )
    return DatasetBundle(**{**provisional.__dict__, "indexes": index_records(provisional)})


def _smoke_test(root: Path) -> None:
    bundle = load_dataset(root)
    print("row counts:")
    for name in ("profiles", "requests", "sample_requests", "financial_events", "exchange_rates", "payment_options", "messages", "images", "output_template"):
        print(f"  {name}: {len(getattr(bundle, name))}")
    request = bundle.requests[0]
    print(f"join user_id={request.user_id}: {len(bundle.indexes.events_by_user_id[request.user_id])} events")
    print(f"join request_id={request.request_id}: {len(bundle.indexes.options_by_request_id.get(request.request_id, ())) } options")
    event = bundle.financial_events[0]
    print(f"join linked_event_id={event.event_id}: {len(bundle.indexes.events_by_linked_event_id.get(event.event_id, ())) } events")
    print("join related_event_id indexes: messages/images ready")


if __name__ == "__main__":
    _smoke_test(Path(__file__).resolve().parents[1])

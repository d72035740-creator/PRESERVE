"""Helpers for constructing canonical ToolTelemetry records from measured runs."""

from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Self, TypeVar

from preserve.schemas import ToolTelemetry

T = TypeVar("T")


def build_telemetry(
    tool_name: str,
    *,
    elapsed_s: float,
    started_at: datetime | None = None,
    model_id: str | None = None,
    api_cost_usd: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> ToolTelemetry:
    """Build and validate a canonical ToolTelemetry record."""
    timestamp = datetime.now(UTC) if started_at is None else started_at
    return ToolTelemetry(
        tool_name=tool_name,
        elapsed_s=elapsed_s,
        started_at=timestamp,
        model_id=model_id,
        api_cost_usd=api_cost_usd,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


class ToolTimer:
    """Wall-clock timer that produces a canonical ToolTelemetry record."""

    def __init__(
        self,
        tool_name: str,
        *,
        model_id: str | None = None,
        api_cost_usd: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.model_id = model_id
        self.api_cost_usd = api_cost_usd
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.started_at: datetime = datetime.now(UTC)
        self._started_monotonic: float = monotonic()
        self._telemetry: ToolTelemetry | None = None

    def record_usage(
        self,
        *,
        model_id: str | None = None,
        api_cost_usd: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        """Attach optional model, token, and cost metadata measured during execution."""
        if model_id is not None:
            self.model_id = model_id
        if api_cost_usd is not None:
            self.api_cost_usd = api_cost_usd
        if input_tokens is not None:
            self.input_tokens = input_tokens
        if output_tokens is not None:
            self.output_tokens = output_tokens

    def finish(self) -> ToolTelemetry:
        """Finalize wall-clock measurement and return a ToolTelemetry record."""
        if self._telemetry is None:
            elapsed_s = max(0.0, monotonic() - self._started_monotonic)
            self._telemetry = build_telemetry(
                self.tool_name,
                elapsed_s=elapsed_s,
                started_at=self.started_at,
                model_id=self.model_id,
                api_cost_usd=self.api_cost_usd,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            )
        return self._telemetry

    @property
    def telemetry(self) -> ToolTelemetry:
        """Return the finalized ToolTelemetry record, finishing the timer if needed."""
        return self.finish()

    def __enter__(self) -> Self:
        self.started_at = datetime.now(UTC)
        self._started_monotonic = monotonic()
        self._telemetry = None
        return self

    def __exit__(self, *_: object) -> None:
        self.finish()


def track_tool(
    tool_name: str,
    action: Callable[[], T],
    *,
    model_id: str | None = None,
    api_cost_usd: float | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> tuple[T, ToolTelemetry]:
    """Execute action under a wall-clock ToolTimer and return (result, telemetry)."""
    with ToolTimer(
        tool_name,
        model_id=model_id,
        api_cost_usd=api_cost_usd,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    ) as timer:
        result = action()
    return result, timer.telemetry

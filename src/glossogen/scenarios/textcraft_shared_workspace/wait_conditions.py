"""The ``until`` schemas a textcraft ``wait`` advertises when ``depot_wait`` is on.

They extend the runner's ``WaitUntil`` and ``DepotWaitUntil`` with
``depot_items``. The runner passes that key through to the scenario's
``parse_wait_until`` unvalidated; the scenario validates it against
``SilentDepotItemsWaitUntil``.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class DepotItemsWaitUntil(BaseModel):
    """``WaitUntil`` plus ``depot_items``, for agents that can message."""

    model_config = ConfigDict(extra="forbid")
    any_new_public_message: bool = Field(default=True, strict=True)
    depot_at_least: dict[str, Annotated[int, Field(gt=0, strict=True)]] | None = Field(
        default=None, min_length=1
    )
    depot_items: list[Annotated[str, Field(strict=True)]] | None = Field(default=None, min_length=1)


class SilentDepotItemsWaitUntil(BaseModel):
    """``DepotWaitUntil`` plus ``depot_items``, for agents that cannot message."""

    model_config = ConfigDict(extra="forbid")
    depot_at_least: dict[str, Annotated[int, Field(gt=0, strict=True)]] | None = Field(
        default=None, min_length=1
    )
    depot_items: list[Annotated[str, Field(strict=True)]] | None = Field(default=None, min_length=1)

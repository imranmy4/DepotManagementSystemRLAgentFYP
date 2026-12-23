"""Request and response bodies of the API."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class InboundOrderIn(BaseModel):
    container_no: str = Field(examples=["CSQU3054383"])
    truck_no: str | None = None
    owner_line: str | None = None


class OutboundOrderIn(BaseModel):
    truck_no: str | None = None


class RejectIn(BaseModel):
    reason: str = Field(min_length=1, max_length=200)


class AbortIn(BaseModel):
    reason: str = Field(min_length=1, max_length=200)


class StackIn(BaseModel):
    block: int
    bay: int
    row: int


class OverrideIn(BaseModel):
    """Operator's own choice: `container_no` to release (outbound) or `stack` to store on
    (inbound), and why."""
    reason: str = Field(min_length=1, max_length=200)
    container_no: str | None = None
    stack: StackIn | None = None


class CorrectionIn(BaseModel):
    """A move made outside the system: `container_no` now sits on top of `stack`."""
    container_no: str
    stack: StackIn
    note: str = Field(min_length=1, max_length=200)


class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    order_id: int
    type: str
    status: str
    container_no: str | None
    truck_no: str | None
    decided_by: str | None
    reject_reason: str | None           # why it was rejected or aborted
    model_container_no: str | None      # container the model chose to release (outbound)
    override_reason: str | None
    overridden_at: datetime | None
    note: str | None                    # reason of a correction
    created_at: datetime
    completed_at: datetime | None


class Position(BaseModel):
    block: int
    bay: int
    row: int
    tier: int


class MoveOut(BaseModel):
    """One crane instruction; from is empty for a store, to is empty for a retrieve."""
    move_id: int
    seq: int
    status: str
    move_type: str
    container_no: str
    from_pos: Position | None
    to_pos: Position | None
    crane_travel: int
    done_at: datetime | None


class OrderDetailOut(OrderOut):
    model_pos: Position | None          # slot the model chose (store target / released container)
    # The model's top candidates and an age-range note, recorded when it planned the order
    # (adapter.explain); null for orders planned before it existed or not planned by the model.
    explanation: dict | None
    moves: list[MoveOut]


class BlockOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    block_id: int
    num_bays: int
    num_rows: int
    num_tiers: int
    grid_row: int
    grid_col: int


class YardContainerOut(BaseModel):
    container_no: str
    pos: Position
    arrived_at: datetime | None
    dwell_ticks: float          # time in the yard in model ticks (days at the default tick)


class YardOut(BaseModel):
    now: datetime
    tick_seconds: int
    max_age: float              # deployed model's dwell deadline in ticks: the UI's age bands follow it
    blocks: list[BlockOut]
    crane: Position             # tier is always 0: the crane is over a stack
    containers: list[YardContainerOut]
    queued: int
    in_progress: int | None     # order id the crane is working on

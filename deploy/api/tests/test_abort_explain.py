"""Tests for aborting a part-done order (D5) and the model's recorded explanation and age-range
warning (FR5, D6)."""
import pytest

from app.adapter import YardConfig, decide_with_reasons, plan_override, trained_age_limit
from app.db.models import MoveStatus, MoveType, Order, OrderStatus
from app.db.operations import (
    OperationError, abort_order, confirm_move, create_inbound_order, create_outbound_order,
    occupancy, order_in_progress, order_moves, plan_moves, reject_order, start_order,
)
from helpers import TINY, StubPolicy, pass_days

YARD = YardConfig(StubPolicy.depot_config, StubPolicy.reward_config)


def store(session, cno, stack=(0, 0, 0)):
    """Put a container on `stack` through a full inbound order."""
    order = create_inbound_order(session, cno)
    start_order(session, order.order_id, "test")
    for row in plan_moves(session, order.order_id, plan_override(session, YARD, order, stack=stack)):
        confirm_move(session, row.move_id)


@pytest.fixture
def dig(yard):
    """Outbound order planned to release A from the bottom of A, B, C: two relocations first."""
    for cno in ["AAAU0000007", "BBBU0000000", "CCCU0000006"]:
        store(yard, cno)
    order = create_outbound_order(yard)
    start_order(yard, order.order_id, "test")
    plan_moves(yard, order.order_id, plan_override(yard, YARD, order, container_no="AAAU0000007"))
    return order


# ─── D5: abort ─────────────────────────────────────────────────────────────────

def test_abort_keeps_confirmed_moves_and_frees_the_crane(dig, yard):
    first = order_moves(yard, dig.order_id)[0]
    confirm_move(yard, first.move_id)                       # C relocated, then the crane stops
    abort_order(yard, dig.order_id, "crane fault")

    assert dig.status == OrderStatus.ABORTED and dig.reject_reason == "crane fault"
    assert dig.container_no is None and dig.completed_at is not None
    moves = order_moves(yard, dig.order_id)
    assert [m.status for m in moves] == [MoveStatus.DONE]  # the relocation happened
    assert "AAAU0000007" in occupancy(yard).values()        # not released
    assert order_in_progress(yard) is None

    nxt = create_outbound_order(yard)                       # the next order plans from the true yard
    start_order(yard, nxt.order_id, "test")
    plan_moves(yard, nxt.order_id, plan_override(yard, YARD, nxt, container_no="AAAU0000007"))
    assert [m.move_type for m in order_moves(yard, nxt.order_id)] == \
        [MoveType.RELOCATE, MoveType.RETRIEVE]              # only B is still on top


def test_abort_needs_a_confirmed_move_and_a_reason(dig, yard):
    with pytest.raises(OperationError, match="reject it instead"):
        abort_order(yard, dig.order_id, "change of plan")
    confirm_move(yard, order_moves(yard, dig.order_id)[0].move_id)
    with pytest.raises(OperationError, match="needs a reason"):
        abort_order(yard, dig.order_id, "  ")
    with pytest.raises(OperationError, match="already has confirmed moves"):
        reject_order(yard, dig.order_id, "too late to reject")


def test_abort_only_in_progress(yard):
    order = create_outbound_order(yard)
    with pytest.raises(OperationError, match="not in_progress"):
        abort_order(yard, order.order_id, "x")


# ─── FR5 / D6: explanation ─────────────────────────────────────────────────────

def test_explanation_lists_the_choice_first(yard):
    for cno, stack in [("AAAU0000007", (0, 0, 0)), ("BBBU0000000", (0, 0, 0)),
                       ("CCCU0000006", (1, 1, 1))]:
        store(yard, cno, stack)
        pass_days(yard, 1)
    order = create_outbound_order(yard)
    start_order(yard, order.order_id, "test")
    moves, why = decide_with_reasons(yard, StubPolicy(), order)
    plan_moves(yard, order.order_id, moves, explanation=why)

    first, *rest = why["candidates"]
    assert first["chosen"] and first["probability"] == 1.0 and not any(c["chosen"] for c in rest)
    assert len(why["candidates"]) == 3
    assert tuple(first["pos"]) == moves[-1].from_pos
    assert {"age", "travel", "on_top"} <= first.keys()
    assert why["age_warning"] is None and why["age_limit"] == trained_age_limit(TINY)
    assert yard.get(Order, order.order_id).explanation == why


def test_inbound_explanation_has_tier_and_oldest_below(yard):
    store(yard, "AAAU0000007")
    pass_days(yard, 4)
    order = create_inbound_order(yard, "BBBU0000000")
    start_order(yard, order.order_id, "test")
    _, why = decide_with_reasons(yard, StubPolicy(action=0), order)   # stack (0, 0, 0)
    assert why["candidates"][0]["pos"] == [0, 0, 0, 1]
    assert why["candidates"][0]["oldest_below"] == 4


def test_age_warning_beyond_the_training_range(yard):
    store(yard, "AAAU0000007")
    pass_days(yard, trained_age_limit(TINY) + 5)
    order = create_outbound_order(yard)
    start_order(yard, order.order_id, "test")
    _, why = decide_with_reasons(yard, StubPolicy(), order)
    assert why["n_beyond_age_limit"] == 1
    assert f"({trained_age_limit(TINY)} days)" in why["age_warning"]

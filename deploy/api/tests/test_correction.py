"""Tests for corrections: moves made outside the system are recorded as a done correction order
with one relocate move; the yard, the move log and dwell stay consistent."""
import pytest

from app.adapter import YardConfig, build_env, decide, plan_override
from app.db.models import MoveStatus, MoveType, OrderStatus, OrderType
from app.db.operations import (
    OperationError, confirm_move, create_inbound_order, create_outbound_order, occupancy,
    order_moves, plan_moves, recent_orders, record_correction, start_order,
)
from helpers import StubPolicy, pass_days

YARD = YardConfig(StubPolicy.depot_config, StubPolicy.reward_config)


def store(session, cno, stack=(0, 0, 0)):
    order = create_inbound_order(session, cno)
    start_order(session, order.order_id, "test")
    for row in plan_moves(session, order.order_id, plan_override(session, YARD, order, stack=stack)):
        confirm_move(session, row.move_id)


@pytest.fixture
def two(yard):
    """Stack (0, 0, 0) holding A (bottom) and B (top)."""
    store(yard, "AAAU0000007")
    store(yard, "BBBU0000000")
    return yard


def test_correction_moves_container_and_logs_it(two):
    order = record_correction(two, "BBBU0000000", (1, 1, 1), "weekend housekeeping")
    assert order.type == OrderType.CORRECTION and order.status == OrderStatus.DONE
    assert order.note == "weekend housekeeping" and order.completed_at is not None
    moves = order_moves(two, order.order_id)
    assert [(m.move_type, m.status) for m in moves] == [(MoveType.RELOCATE, MoveStatus.DONE)]
    assert occupancy(two)[(1, 1, 1, 0)] == "BBBU0000000"
    assert (0, 0, 0, 1) not in occupancy(two)


def test_correction_keeps_dwell(two):
    pass_days(two, 5)
    record_correction(two, "BBBU0000000", (1, 0, 0), "moved by hand")
    env = build_env(two, StubPolicy(), OrderType.INBOUND)
    assert env.grid[1, 0, 0, 0] == 5         # age counts from yard arrival, not the move


def test_correction_stacks_on_top(two):
    record_correction(two, "BBBU0000000", (1, 0, 0), "x")
    record_correction(two, "AAAU0000007", (1, 0, 0), "x")
    assert occupancy(two)[(1, 0, 0, 1)] == "AAAU0000007"


def test_correction_rules(two):
    with pytest.raises(OperationError, match="not on top"):
        record_correction(two, "AAAU0000007", (1, 0, 0), "x")
    with pytest.raises(OperationError, match="same stack"):
        record_correction(two, "BBBU0000000", (0, 0, 0), "x")
    with pytest.raises(OperationError, match="not in the yard"):
        record_correction(two, "ZZZU0000001", (1, 0, 0), "x")
    with pytest.raises(OperationError, match="no stack"):
        record_correction(two, "BBBU0000000", (1, 5, 0), "x")
    with pytest.raises(OperationError, match="note"):
        record_correction(two, "BBBU0000000", (1, 0, 0), " ")
    # Refused corrections leave nothing behind (no half-written order blocking the crane).
    assert recent_orders(two, status=OrderStatus.IN_PROGRESS) == []
    assert all(o.type != OrderType.CORRECTION for o in recent_orders(two))


def test_correction_onto_full_stack_refused(two):
    store(two, "CCCU0000006", (1, 0, 0))
    store(two, "DDDU0000002", (1, 0, 0))
    store(two, "EEEU0000009", (1, 0, 0))
    with pytest.raises(OperationError, match="full"):
        record_correction(two, "BBBU0000000", (1, 0, 0), "x")


def test_correction_refused_while_crane_busy(two):
    order = create_outbound_order(two)
    start_order(two, order.order_id, "test")
    plan_moves(two, order.order_id, decide(two, StubPolicy(), order))
    with pytest.raises(OperationError, match="crane is working"):
        record_correction(two, "BBBU0000000", (1, 0, 0), "x")

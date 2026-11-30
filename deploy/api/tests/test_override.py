"""Tests for the operator override: the model's proposal is kept, the operator's choice is
replanned with the same feasibility rules, and only before any move is confirmed."""
import pytest

from app.adapter import YardConfig, decide, plan_override
from app.db.models import MoveType, OrderStatus
from app.iso6346 import check_digit
from app.db.operations import (
    OperationError, confirm_move, create_inbound_order, create_outbound_order, occupancy,
    order_moves, override_order, plan_moves, reject_order, slot_positions, start_order,
)
from helpers import TINY, StubPolicy

YARD = YardConfig(StubPolicy.depot_config, StubPolicy.reward_config)


def store(session, cno, stack=(0, 0, 0)):
    """Put a container on `stack` through a full inbound order."""
    order = create_inbound_order(session, cno)
    start_order(session, order.order_id, "test")
    moves = plan_override(session, YARD, order, stack=stack)
    for row in plan_moves(session, order.order_id, moves):
        confirm_move(session, row.move_id)


def planned_outbound(session, policy):
    """An outbound order planned by `policy`, nothing confirmed yet."""
    order = create_outbound_order(session)
    start_order(session, order.order_id, "test")
    plan_moves(session, order.order_id, decide(session, policy, order))
    return order


@pytest.fixture
def stack3(yard):
    """Stack (0, 0, 0) holding A (bottom), B, C (top)."""
    for cno in ["AAAU0000007", "BBBU0000000", "CCCU0000006"]:
        store(yard, cno)
    return yard


def top_action():
    """Outbound action for the top of stack (0, 0, 0) in TINY (tier 2)."""
    return TINY.n_blocks * TINY.n_bays * TINY.n_rows + 2


def test_plan_keeps_model_proposal(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action()))
    assert order.model_container_no == "CCCU0000006"
    assert slot_positions(stack3)[order.model_slot_id] == (0, 0, 0, 2)
    assert order.override_reason is None


def test_override_outbound_digs_out_chosen_container(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action()))
    rows = override_order(stack3, order.order_id,
                          plan_override(stack3, YARD, order, container_no="AAAU0000007"),
                          "oldest first")
    assert [r.move_type for r in rows] == [MoveType.RELOCATE] * 2 + [MoveType.RETRIEVE]
    assert order.container_no == "AAAU0000007"
    assert order.model_container_no == "CCCU0000006"          # proposal kept
    assert order.override_reason == "oldest first" and order.overridden_at is not None
    assert len(order_moves(stack3, order.order_id)) == 3      # old plan replaced

    for r in rows:
        confirm_move(stack3, r.move_id)
    assert order.status == OrderStatus.DONE
    assert "AAAU0000007" not in occupancy(stack3).values()
    assert len(occupancy(stack3)) == 2


def test_override_inbound_to_chosen_stack(yard):
    order = create_inbound_order(yard, "AAAU0000007")
    start_order(yard, order.order_id, "test")
    plan_moves(yard, order.order_id, decide(yard, StubPolicy(action=0), order))
    rows = override_order(yard, order.order_id, plan_override(yard, YARD, order, stack=(1, 1, 0)),
                          "keep block 0 free")
    assert slot_positions(yard)[rows[0].to_slot_id] == (1, 1, 0, 0)
    assert slot_positions(yard)[order.model_slot_id] == (0, 0, 0, 0)


def test_override_refused_after_a_confirmed_move(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action() - 2))   # bottom: relocations
    confirm_move(stack3, order_moves(stack3, order.order_id)[0].move_id)
    with pytest.raises(OperationError, match="confirmed"):
        override_order(stack3, order.order_id,
                       plan_override(stack3, YARD, order, container_no="BBBU0000000"), "x")


def test_override_needs_a_reason(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action()))
    with pytest.raises(OperationError, match="reason"):
        override_order(stack3, order.order_id,
                       plan_override(stack3, YARD, order, container_no="BBBU0000000"), "  ")


def test_override_choices_are_checked(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action()))
    with pytest.raises(OperationError, match="not in the yard"):
        plan_override(stack3, YARD, order, container_no="ZZZU0000001")
    with pytest.raises(OperationError, match="choose a container"):
        plan_override(stack3, YARD, order, stack=(0, 0, 1))

    inbound = create_inbound_order(stack3, "DDDU0000002")
    start_order(stack3, inbound.order_id, "other")   # only the check is exercised here
    with pytest.raises(OperationError, match="full"):
        plan_override(stack3, YARD, inbound, stack=(0, 0, 0))
    with pytest.raises(OperationError, match="no stack"):
        plan_override(stack3, YARD, inbound, stack=(5, 0, 0))


def test_unreachable_container_is_refused(yard):
    """Bottom container whose two blockers have nowhere to go: every other stack is full."""
    stacks = [(b, ba, r) for b in range(TINY.n_blocks) for ba in range(TINY.n_bays)
              for r in range(TINY.n_rows)]
    n = 0
    for s in stacks:
        for _ in range(TINY.n_tiers):
            n += 1
            first10 = f"TSTU{n:06d}"
            store(yard, first10 + str(check_digit(first10)), s)
    # Free exactly one slot outside stack (0, 0, 0): one blocker can move, the second cannot.
    out = planned_outbound(yard, StubPolicy(action=top_action() + TINY.n_tiers * 3))
    for r in order_moves(yard, out.order_id):
        confirm_move(yard, r.move_id)
    order = planned_outbound(yard, StubPolicy())
    bottom = occupancy(yard)[(0, 0, 0, 0)]
    with pytest.raises(OperationError, match="cannot be reached"):
        plan_override(yard, YARD, order, container_no=bottom)


def test_reject_keeps_model_proposal(stack3):
    order = planned_outbound(stack3, StubPolicy(action=top_action()))
    reject_order(stack3, order.order_id, "stability")
    assert order.container_no is None and order.model_container_no == "CCCU0000006"

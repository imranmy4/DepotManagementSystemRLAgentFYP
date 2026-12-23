"""order abort and explanation

Revision ID: c41d7e9a2f60
Revises: b7e2c4d91a05
Create Date: 2026-12-23 16:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c41d7e9a2f60'
down_revision: Union[str, Sequence[str], None] = 'b7e2c4d91a05'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: order status 'aborted' (with a reason) and the model's explanation."""
    op.drop_constraint(op.f('ck_orders_orderstatus'), 'orders', type_='check')
    op.create_check_constraint(op.f('ck_orders_orderstatus'), 'orders',
                               "status IN ('queued', 'in_progress', 'done', 'rejected', 'aborted')")
    op.create_check_constraint(op.f('ck_orders_aborted_has_reason'), 'orders',
                               "status <> 'aborted' OR reject_reason IS NOT NULL")
    op.add_column('orders', sa.Column('explanation', sa.JSON(), nullable=True))


def downgrade() -> None:
    """Downgrade schema (fails while aborted orders exist)."""
    op.drop_column('orders', 'explanation')
    op.drop_constraint(op.f('ck_orders_aborted_has_reason'), 'orders', type_='check')
    op.drop_constraint(op.f('ck_orders_orderstatus'), 'orders', type_='check')
    op.create_check_constraint(op.f('ck_orders_orderstatus'), 'orders',
                               "status IN ('queued', 'in_progress', 'done', 'rejected')")

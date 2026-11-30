"""correction orders

Revision ID: b7e2c4d91a05
Revises: 0ce3b1c8744b
Create Date: 2026-12-01 01:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7e2c4d91a05'
down_revision: Union[str, Sequence[str], None] = '0ce3b1c8744b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: order type 'correction' with a required note."""
    op.drop_constraint(op.f('ck_orders_ordertype'), 'orders', type_='check')
    op.create_check_constraint(op.f('ck_orders_ordertype'), 'orders',
                               "type IN ('inbound', 'outbound', 'correction')")
    op.add_column('orders', sa.Column('note', sa.String(length=200), nullable=True))
    op.create_check_constraint(op.f('ck_orders_correction_has_note'), 'orders',
                               "type <> 'correction' OR note IS NOT NULL")


def downgrade() -> None:
    """Downgrade schema (fails while correction orders exist)."""
    op.drop_constraint(op.f('ck_orders_correction_has_note'), 'orders', type_='check')
    op.drop_column('orders', 'note')
    op.drop_constraint(op.f('ck_orders_ordertype'), 'orders', type_='check')
    op.create_check_constraint(op.f('ck_orders_ordertype'), 'orders', "type IN ('inbound', 'outbound')")

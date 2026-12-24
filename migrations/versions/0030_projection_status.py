"""projection_status (D158: every competition projected, every market)

How far each forecast row's market had been checked when the row was written: checked,
not_checked or failed (adatta.sim.market_status). Rows written before D158 stay null: every
one of them was a checked market. Additive only.

Revision ID: 0030
Revises: 0029
"""
from alembic import op
import sqlalchemy as sa

revision = '0030'
down_revision = '0029'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('market_projection', sa.Column('status', sa.String(length=16), nullable=True))


def downgrade() -> None:
    op.drop_column('market_projection', 'status')

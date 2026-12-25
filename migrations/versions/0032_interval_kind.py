"""interval_kind (D157 served: the drift ranges beside a point fit's 1X2 numbers)

Where a forecast row's range comes from: null for the posterior draws every range came from
before (the five bundles, the internationals), or 'drift' for D157's ranges (a point fit's own
curvature plus drift, checked on past seasons, live check July 2027). Additive only.

Revision ID: 0032
Revises: 0031
"""
from alembic import op
import sqlalchemy as sa

revision = '0032'
down_revision = '0031'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('market_projection',
                  sa.Column('interval_kind', sa.String(length=16), nullable=True))


def downgrade() -> None:
    op.drop_column('market_projection', 'interval_kind')

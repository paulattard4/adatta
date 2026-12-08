"""uefa_trial (D111: trial European forecasts, shown as unproven)

One row per UEFA match and milestone, from C1 v2. Apart from market_projection so no reader
that scores, bets or compares served forecasts can pick it up. Append-only. Additive only.

Revision ID: 0024
Revises: 0023
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0024'
down_revision = '0023'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('uefa_trial',
    sa.Column('uefa_trial_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('milestone', sa.String(length=16), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('fit_as_of', sa.DateTime(timezone=True), nullable=False),
    sa.Column('refits', JSON, nullable=False),
    sa.Column('selections', JSON, nullable=False),
    sa.Column('matrix', JSON, nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('uefa_trial_id'),
    sa.UniqueConstraint('match_id', 'milestone'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('uefa_trial')

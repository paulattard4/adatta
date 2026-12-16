"""playoff_trial (D129: trial forecasts of play-offs between two modelled sides)

One row per play-off match and milestone, from the five bundles' served refit or a baseline
league's Phase 1a fit. Apart from market_projection so no reader that scores, bets or
compares served forecasts can pick it up. Append-only. Additive only.

Revision ID: 0027
Revises: 0026
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0027'
down_revision = '0026'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('playoff_trial',
    sa.Column('playoff_trial_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('milestone', sa.String(length=16), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('family', sa.String(length=16), nullable=False),
    sa.Column('bundle', sa.String(length=32), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('fit_as_of', sa.DateTime(timezone=True), nullable=False),
    sa.Column('league_id', sa.Integer(), nullable=False),
    sa.Column('swapped', sa.Boolean(), nullable=False),
    sa.Column('point', sa.Boolean(), nullable=False),
    sa.Column('selections', JSON, nullable=False),
    sa.Column('matrix', JSON, nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('playoff_trial_id'),
    sa.UniqueConstraint('match_id', 'milestone'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('playoff_trial')

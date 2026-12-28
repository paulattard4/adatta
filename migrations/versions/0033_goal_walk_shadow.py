"""goal_walk_shadow (D137: W2's T-24h pairs beside the served forecast, register O33)

Append-only rows of W2's T-24h matrix of each league fixture of the five bundles kicking off
in O33's window, with the served one beside it, read at O33's looks (config/goal_walk_gate.yml).
Not shown. Additive only.

Revision ID: 0033
Revises: 0032
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0033'
down_revision = '0032'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('goal_walk_shadow',
    sa.Column('goal_walk_shadow_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('milestone', sa.String(length=16), nullable=False),
    sa.Column('arm', sa.String(length=8), nullable=False),
    sa.Column('league_id', sa.Integer(), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('refit_as_of', sa.DateTime(timezone=True), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('warm', sa.Boolean(), nullable=False),
    sa.Column('matrix', JSON, nullable=False),
    sa.Column('p_home', sa.Float(), nullable=False),
    sa.Column('p_draw', sa.Float(), nullable=False),
    sa.Column('p_away', sa.Float(), nullable=False),
    sa.Column('p_over25', sa.Float(), nullable=False),
    sa.Column('p_btts', sa.Float(), nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('goal_walk_shadow_id'),
    sa.UniqueConstraint('match_id', 'milestone', 'arm'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('goal_walk_shadow')

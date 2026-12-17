"""tie_trial (D131: trial P(advance) of club knockout ties)

One row per club knockout tie's next leg and state (stage and inputs): P(advance) and its path
from the served cup model's or the European trial model's matrices, with Stage B's extra time
and shoot-out. Apart from market_projection so no reader that scores, bets or compares served
forecasts can pick it up. Append-only. Additive only.

Revision ID: 0028
Revises: 0027
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0028'
down_revision = '0027'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('tie_trial',
    sa.Column('tie_trial_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('kind', sa.String(length=8), nullable=False),
    sa.Column('stage', sa.String(length=16), nullable=False),
    sa.Column('team_a', sa.Integer(), nullable=False),
    sa.Column('team_b', sa.Integer(), nullable=False),
    sa.Column('inputs', JSON, nullable=False),
    sa.Column('probs', JSON, nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('tie_trial_id'),
    )
    op.create_index('ix_tie_trial_match_id', 'tie_trial', ['match_id'])


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_index('ix_tie_trial_match_id', table_name='tie_trial')
    op.drop_table('tie_trial')

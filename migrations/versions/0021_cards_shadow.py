"""cards_shadow (P3b-6 / D74 revised: the cards model in shadow before its live window)

Append-only rows of the cards model's forecast of each bundle league fixture at each
milestone, with climatology's beside it, read once after the 2026/27 season by
config/cards_live_gate.yml. Not shown. Additive only.

Revision ID: 0021
Revises: 0020
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0021'
down_revision = '0020'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('cards_shadow',
    sa.Column('cards_shadow_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('milestone', sa.String(length=16), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('refit_as_of', sa.DateTime(timezone=True), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('variant', sa.String(length=4), nullable=False),
    sa.Column('referee', sa.String(length=128), nullable=True),
    sa.Column('referee_known', sa.Boolean(), nullable=False),
    sa.Column('total', JSON, nullable=False),
    sa.Column('p_over', JSON, nullable=False),
    sa.Column('expected', sa.Float(), nullable=False),
    sa.Column('clim_total', JSON, nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('cards_shadow_id'),
    sa.UniqueConstraint('match_id', 'milestone'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('cards_shadow')

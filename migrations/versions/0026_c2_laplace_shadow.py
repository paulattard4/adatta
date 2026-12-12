"""c2_laplace_shadow (D125: Laplace draws for the eight C2 top flights in shadow before their live window)

Append-only rows of the Laplace draws' T-24h matrix of each in-scope fixture of the eight C2
top flights, with the point fit's from the same served refit beside it, read once by
config/c2_laplace_gate.yml. Not shown. Additive only.

Revision ID: 0026
Revises: 0025
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0026'
down_revision = '0025'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('c2_laplace_shadow',
    sa.Column('c2_laplace_shadow_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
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
    sa.PrimaryKeyConstraint('c2_laplace_shadow_id'),
    sa.UniqueConstraint('match_id', 'milestone', 'arm'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('c2_laplace_shadow')

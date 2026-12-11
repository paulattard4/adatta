"""national_shadow (D126: a challenger to the served national model in shadow before its live window)

Append-only rows of a challenger's forecast of each servable national match at one horizon,
with the served model's from the same as-of time beside it, read once at each look by the
challenger's gate file (config/national_travel_gate.yml first). Not shown. Additive only.

Revision ID: 0025
Revises: 0024
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0025'
down_revision = '0024'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    op.create_table('national_shadow',
    sa.Column('national_shadow_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('challenger', sa.String(length=16), nullable=False),
    sa.Column('horizon', sa.String(length=8), nullable=False),
    sa.Column('arm', sa.String(length=16), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('refit_as_of', sa.DateTime(timezone=True), nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('covariates', JSON, nullable=False),
    sa.Column('matrix', JSON, nullable=False),
    sa.Column('p_home', sa.Float(), nullable=False),
    sa.Column('p_draw', sa.Float(), nullable=False),
    sa.Column('p_away', sa.Float(), nullable=False),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('national_shadow_id'),
    sa.UniqueConstraint('match_id', 'challenger', 'horizon', 'arm'),
    )


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_table('national_shadow')

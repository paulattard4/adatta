"""override_event, override_projection (D95: the override interface, §8.5, §16.4)

override_event is the override audit log (one row per add and per revoke, with who, when
and why). override_projection holds a match's forecast re-simulated with its active
overrides, apart from market_projection so no evaluation reader can pick it up. Both
append-only. Additive only.

Revision ID: 0023
Revises: 0022
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0023'
down_revision = '0022'
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')
BIGINT = sa.BigInteger().with_variant(sa.Integer(), 'sqlite')


def upgrade() -> None:
    op.create_table('override_event',
    sa.Column('override_event_id', BIGINT, autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('kind', sa.String(length=16), nullable=False),
    sa.Column('override_id', sa.Integer(), nullable=False),
    sa.Column('action', sa.String(length=8), nullable=False),
    sa.Column('at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('who', sa.String(length=64), nullable=False),
    sa.Column('why', sa.String(length=500), nullable=False),
    sa.CheckConstraint("kind IN ('parametric', 'structural')", name='ck_override_event_kind'),
    sa.CheckConstraint("action IN ('add', 'revoke')", name='ck_override_event_action'),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('override_event_id'),
    )
    op.create_index('ix_override_event_match', 'override_event', ['match_id'], unique=False)
    op.create_table('override_projection',
    sa.Column('override_projection_id', BIGINT, autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('base_projection_run_id', sa.Integer(), nullable=False),
    sa.Column('milestone', sa.String(length=16), nullable=False),
    sa.Column('model_run_id', sa.Integer(), nullable=False),
    sa.Column('override_set_hash', sa.String(length=64), nullable=False),
    sa.Column('override_ids', JSON, nullable=False),
    sa.Column('generated_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('git_commit', sa.String(length=64), nullable=False),
    sa.Column('terms', JSON, nullable=False),
    sa.Column('markets', JSON, nullable=False),
    sa.ForeignKeyConstraint(['base_projection_run_id'], ['projection_run.projection_run_id'], ),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.PrimaryKeyConstraint('override_projection_id'),
    sa.UniqueConstraint('match_id', 'base_projection_run_id', 'milestone', 'override_set_hash'),
    )
    op.create_index('ix_override_projection_match', 'override_projection', ['match_id'],
                    unique=False)


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_index('ix_override_projection_match', table_name='override_projection')
    op.drop_table('override_projection')
    op.drop_index('ix_override_event_match', table_name='override_event')
    op.drop_table('override_event')

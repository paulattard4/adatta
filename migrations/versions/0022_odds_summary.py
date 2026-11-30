"""odds_summary (D81: odds for every served market, as a compact summary per capture)

One row per odds capture and selection of a served market beyond odds_snapshot's three
(1X2, O/U 2.5, BTTS): the bookmakers quoting the whole market, their mean margin-free
probability, mean and best quoted odds, and Pinnacle's. Evaluation only; every bookmaker's
price stays in the raw payload. Additive only.

Revision ID: 0022
Revises: 0021
"""
from alembic import op
import sqlalchemy as sa

revision = '0022'
down_revision = '0021'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('odds_summary',
    sa.Column('summary_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('match_id', sa.Integer(), nullable=False),
    sa.Column('source_id', sa.String(length=64), nullable=False),
    sa.Column('capture_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), nullable=False),
    sa.Column('snapshot_kind', sa.String(length=16), nullable=False),
    sa.Column('observed_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('published_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('ingested_at', sa.DateTime(timezone=True), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
    sa.Column('market', sa.String(length=16), nullable=False),
    sa.Column('line', sa.Float(), nullable=True),
    sa.Column('selection', sa.String(length=16), nullable=False),
    sa.Column('books', sa.Integer(), nullable=False),
    sa.Column('fair_p', sa.Float(), nullable=False),
    sa.Column('odds_mean', sa.Float(), nullable=False),
    sa.Column('odds_best', sa.Float(), nullable=False),
    sa.Column('sharp_odds', sa.Float(), nullable=True),
    sa.Column('sharp_p', sa.Float(), nullable=True),
    sa.ForeignKeyConstraint(['capture_id'], ['odds_capture.capture_id'], ),
    sa.ForeignKeyConstraint(['match_id'], ['match.match_id'], ),
    sa.ForeignKeyConstraint(['source_id'], ['source.source_id'], ),
    sa.PrimaryKeyConstraint('summary_id'),
    sa.UniqueConstraint('capture_id', 'market', 'line', 'selection'),
    )
    op.create_index('ix_odds_summary_match', 'odds_summary', ['match_id'], unique=False)


def downgrade() -> None:  # forward-only in practice (CLAUDE.md); kept for symmetry
    op.drop_index('ix_odds_summary_match', table_name='odds_summary')
    op.drop_table('odds_summary')

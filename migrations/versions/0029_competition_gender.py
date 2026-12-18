"""competition_gender (D119: women's club leagues)

A competition's gender, so a club is classed as a women's club from the competition it plays in
(team.gender defaults to men; national sides keep their name-based classing). Existing rows are
men's. Additive only.

Revision ID: 0029
Revises: 0028
"""
from alembic import op
import sqlalchemy as sa

revision = '0029'
down_revision = '0028'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('competition', sa.Column('gender', sa.String(length=16), server_default='men',
                                           nullable=False))


def downgrade() -> None:
    op.drop_column('competition', 'gender')

"""provisional_run_status (D158 part 2: failed leagues served blended with base rates)

A `provisional` model_run row records a league that failed its holdout and is served blended
(adatta.model.blend; its weight in the manifest). Widens the status check by one value, beyond
spec section 14.6's list, as D158 (approved 2026-12-24) names it. Additive only.

Revision ID: 0031
Revises: 0030
"""
from alembic import op

revision = '0031'
down_revision = '0030'
branch_labels = None
depends_on = None

OLD = "status IN ('running', 'ok', 'failed', 'challenger', 'champion', 'rejected', 'retired')"
NEW = ("status IN ('running', 'ok', 'failed', 'challenger', 'champion', 'rejected', 'retired', "
       "'provisional')")


def upgrade() -> None:
    with op.batch_alter_table('model_run') as batch:
        batch.drop_constraint('ck_model_run_status', type_='check')
        batch.create_check_constraint('ck_model_run_status', NEW)


def downgrade() -> None:
    with op.batch_alter_table('model_run') as batch:
        batch.drop_constraint('ck_model_run_status', type_='check')
        batch.create_check_constraint('ck_model_run_status', OLD)

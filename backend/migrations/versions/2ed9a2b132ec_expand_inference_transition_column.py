
"""expand inference transition column

Revision ID: 2ed9a2b132ec
Revises: 120eb937ad93
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "2ed9a2b132ec"
down_revision: Union[str, Sequence[str], None] = "120eb937ad93"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "inference_records",
        "transition",
        existing_type=sa.String(length=100),
        type_=sa.Text(),
        existing_nullable=True,
    )


def downgrade() -> None:
    op.alter_column(
        "inference_records",
        "transition",
        existing_type=sa.Text(),
        type_=sa.String(length=100),
        existing_nullable=True,
    )

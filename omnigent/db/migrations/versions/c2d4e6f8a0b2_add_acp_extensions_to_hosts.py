"""add acp_extensions to hosts

Revision ID: c2d4e6f8a0b2
Revises: m023dd1121a
Create Date: 2026-12-01 00:00:00.000000

Adds nullable ``hosts.acp_extensions`` — the JSON-encoded map of per-harness
ACP extension grants reported by a host in ``host.hello`` and readiness frames.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c2d4e6f8a0b2"
down_revision: str | None = "m023dd1121a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("hosts") as batch_op:
        batch_op.add_column(sa.Column("acp_extensions", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("hosts") as batch_op:
        batch_op.drop_column("acp_extensions")

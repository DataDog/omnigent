"""Allow the bound scheduled-task session mode.

Revision ID: e3f5a7b9c1d3
Revises: c2d4e6f8a0b2

Deploy before any writer persists ``session_mode="bound"`` (code 3). Downgrade
refuses while any task uses ``session_mode = 3``; reconcile those rows first,
for example by switching them to ``continue`` (2) or ``new`` (1).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import context, op

revision: str = "e3f5a7b9c1d3"
down_revision: str | None = "c2d4e6f8a0b2"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None

_BOUND = 3


def _publish_crdb_schema(bind: sa.Connection) -> None:
    if bind.dialect.name == "cockroachdb":
        # CRDB 23.2 cannot drop a check constraint added in the same transaction.
        bind.commit()
        bind.execute(sa.text("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE"))


def upgrade() -> None:
    """Replace the session_mode check so it also accepts bound tasks."""
    if not context.is_offline_mode():
        _publish_crdb_schema(op.get_bind())
    with op.batch_alter_table("scheduled_tasks") as batch:
        # A distinct name lets CockroachDB replace the check in one transaction.
        batch.drop_constraint("ck_scheduled_tasks_session_mode", type_="check")
        batch.create_check_constraint(
            "ck_scheduled_tasks_session_modes", "session_mode IN (1, 2, 3)"
        )


def downgrade() -> None:
    """Restore the previous session_mode check only when no task is bound."""
    if context.is_offline_mode():
        raise RuntimeError("Downgrade requires a live connection to check task session modes")
    tasks = sa.table("scheduled_tasks", sa.column("session_mode"))
    bound = sa.select(tasks.c.session_mode).where(tasks.c.session_mode == _BOUND).limit(1)
    if op.get_bind().execute(bound).first():
        raise RuntimeError("Reconcile bound scheduled tasks before downgrading")
    with op.batch_alter_table("scheduled_tasks") as batch:
        batch.drop_constraint("ck_scheduled_tasks_session_modes", type_="check")
        batch.create_check_constraint("ck_scheduled_tasks_session_mode", "session_mode IN (1, 2)")
    _publish_crdb_schema(op.get_bind())

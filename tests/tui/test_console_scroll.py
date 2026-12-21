"""The console keeps the cursor row and the scroll offset across refreshes.

The console polls the DB every 2 s (the recorder writes it from another
process). It used to clear and re-add every table on each poll, and
``DataTable.clear()`` puts the cursor on row 0 and scrolls to the top, so a
table scrolled with the mouse wheel (or sideways to read a path) jumped back
every 2 s. These tests drive the app headless with Textual's Pilot against a
fake DB (``fake_db.py``); nothing touches ``~/.config/raiden`` or S3.

    pytest tests/tui -q
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

pytest.importorskip("textual")

from fake_db import make_fake_db  # noqa: E402
from textual.widgets import Button, DataTable, Select, TabbedContent  # noqa: E402

import raiden._config as raiden_config  # noqa: E402
import raiden.db.database as database  # noqa: E402
import raiden.s3_sync as s3_sync  # noqa: E402
import raiden.tui.app as console  # noqa: E402

SIZE = (120, 34)
# Long pages so the demonstrations table scrolls whatever the layout's chrome.
PAGE = 100


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fake 300-demo DB as the process-wide singleton; S3 sync stubbed out."""
    make_fake_db(tmp_path / "db", n_demos=300)
    monkeypatch.delenv("RAIDEN_S3_BUCKET", raising=False)
    monkeypatch.setattr(raiden_config, "S3_BUCKET", None)
    synced: list[tuple[int, dict]] = []
    monkeypatch.setattr(
        s3_sync,
        "sync_demo_metadata",
        lambda demo, updates, client=None: synced.append((demo["id"], updates)),
    )
    monkeypatch.setattr(console, "_PAGE_SIZE", PAGE)
    instance = database.RaidenDB(tmp_path / "db")
    monkeypatch.setattr(database, "_instance", instance)
    instance.synced = synced
    return instance


def _run(coro):
    return asyncio.run(coro)


def _plain(cell) -> str:
    return str(cell).strip().lower()


def _view(table: DataTable) -> tuple[str, int, int, int]:
    """(cursor row key, cursor row, scroll_y, scroll_x)."""
    key = table.ordered_rows[table.cursor_row].key.value
    return key, table.cursor_row, round(table.scroll_y), round(table.scroll_x)


def _top_key(table: DataTable) -> str:
    return table.ordered_rows[round(table.scroll_y)].key.value


async def _demos(app, pilot) -> DataTable:
    app.query_one(TabbedContent).active = "tab-demonstrations"
    await pilot.pause()
    table = app.query_one("#demos-table", DataTable)
    table.focus()
    await pilot.pause()
    assert table.row_count == PAGE
    return table


async def _settle(pilot) -> None:
    # Two pauses: one for the table's idle re-measure, one for the
    # after-refresh callbacks that run once the new rows are measured.
    await pilot.pause()
    await pilot.pause()


def test_refresh_keeps_cursor_and_scroll(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            table = await _demos(app, pilot)
            await pilot.press(*["down"] * 40)
            await pilot.pause()
            # Then wheel down past the cursor and sideways, as a mouse would.
            table.scroll_to(x=12, y=table.scroll_y + 5, animate=False, immediate=True)
            await pilot.pause()
            before = _view(table)
            assert before[1] == 40 and before[2] > 0 and before[3] > 0

            app.action_refresh()  # r, tab switch, S3 sync, …
            await _settle(pilot)
            assert _view(table) == before

            app._poll_db()  # the 2 s poll, nothing written
            await _settle(pilot)
            assert _view(table) == before

    _run(go())


def test_external_write_keeps_view(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            table = await _demos(app, pilot)
            await pilot.press(*["down"] * 30)
            await pilot.pause()
            before = _view(table)
            assert before[2] > 0

            # Another process relabels a row on this page: patched in place.
            other = table.ordered_rows[before[1] + 2].key.value
            db.update_demonstration(int(other), status="failure")
            app._poll_db()
            await _settle(pilot)
            assert _view(table) == before
            assert _plain(table.get_row(other)[5]) == "failure"

            # A new recording lands at the top (newest first): every row moves
            # down one, the cursor stays on its demo and the view on its rows.
            top = _top_key(table)
            new_id = db.add_demonstration(
                teacher_id=db.get_teachers()[0]["id"],
                task_id=db.get_tasks()[0]["id"],
                raw_data_path="/nonexistent/raw/new",
                camera_config_id=1,
                calibration_result_id=1,
                control="leader",
            )
            db.update_demonstration(new_id, created_at=datetime(2027, 1, 1).isoformat())
            app._poll_db()
            await _settle(pilot)
            assert table.ordered_rows[0].key.value == str(new_id)
            key, row, _, _ = _view(table)
            assert (key, row) == (before[0], before[1] + 1)
            assert _top_key(table) == top

    _run(go())


def test_mark_success_keeps_view(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            table = await _demos(app, pilot)
            await pilot.press(*["down"] * 30)
            await pilot.press("up", "up", "up")  # cursor mid-view, not at an edge
            await pilot.pause()
            key, row, scroll_y, _ = _view(table)

            app.query_one("#demo-success", Button).press()
            await _settle(pilot)
            assert _plain(table.get_row(key)[5]) == "success"
            assert db.get_demonstration_by_id(int(key))["status"] == "success"
            assert (int(key), {"status": "success"}) in db.synced
            # A single-row mark moves on to the next row; the view stays put.
            assert table.cursor_row == row + 1
            assert round(table.scroll_y) == scroll_y

    _run(go())


def test_pagination_keeps_page_across_refresh(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            table = await _demos(app, pilot)
            await pilot.press(*["down"] * 30)
            await pilot.pause()
            first_page = table.ordered_rows[0].key.value

            app.query_one("#demos-next", Button).press()
            await _settle(pilot)
            # A new page starts at its top.
            assert table.ordered_rows[0].key.value != first_page
            assert _view(table)[1:3] == (0, 0)

            await pilot.press(*["down"] * 30)
            await pilot.pause()
            before = _view(table)
            app.action_refresh()
            await _settle(pilot)
            assert _view(table) == before
            assert table.ordered_rows[0].key.value != first_page

    _run(go())


def test_poll_without_db_change_does_nothing(db, monkeypatch):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await _demos(app, pilot)
            calls = []
            pane = app.query_one(console._DemonstrationsPane)
            monkeypatch.setattr(pane, "refresh_data", lambda **kw: calls.append(kw))

            app._poll_db()
            assert calls == []
            db.update_demonstration(db.get_demonstrations()[0]["id"], status="failure")
            app._poll_db()
            assert len(calls) == 1

    _run(go())


def test_refresh_leaves_reassign_dropdowns_alone(db, monkeypatch):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await _demos(app, pilot)
            teacher = app.query_one("#demo-teacher-select", Select)
            teacher.value = db.get_teachers()[2]["id"]
            calls = []
            monkeypatch.setattr(teacher, "set_options", lambda o: calls.append(o))

            app.action_refresh()
            await pilot.pause()
            assert calls == []  # rebuilding the options would close an open list
            assert teacher.value == db.get_teachers()[2]["id"]

    _run(go())


def test_dashboard_tables_keep_cursor(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause()
            table = app.query_one("#by-task-table", DataTable)
            table.focus()
            await pilot.press("down", "down", "down")
            await pilot.pause()
            assert table.cursor_row == 3
            db.update_demonstration(db.get_demonstrations()[0]["id"], status="failure")
            app._poll_db()
            await _settle(pilot)
            assert table.cursor_row == 3

    _run(go())


def test_tasks_pages(db, monkeypatch):
    # Prev/Next on the Tasks tab used to raise AttributeError (_selected_keys
    # belongs to the Demonstrations pane) and take the console down.
    monkeypatch.setattr(console, "_PAGE_SIZE", 4)

    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            app.query_one(TabbedContent).active = "tab-tasks"
            await pilot.pause()
            table = app.query_one("#tasks-table", DataTable)
            assert table.row_count == 4
            app.query_one("#tasks-next", Button).press()
            await _settle(pilot)
            assert table.row_count == 2
            app.query_one("#tasks-prev", Button).press()
            await _settle(pilot)
            assert table.row_count == 4

    _run(go())

"""Keyboard flow, filters and themes of the console, driven headless with Pilot.

Same fake DB and stubs as test_console_scroll.py; nothing touches
``~/.config/raiden`` or S3.

    pytest tests/tui -q
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("textual")

from fake_db import make_fake_db  # noqa: E402
from textual.widgets import DataTable, Input, Select, TabbedContent  # noqa: E402

import raiden._config as raiden_config  # noqa: E402
import raiden.db.database as database  # noqa: E402
import raiden.s3_sync as s3_sync  # noqa: E402
import raiden.tui.app as console  # noqa: E402

SIZE = (120, 34)


@pytest.fixture
def db(tmp_path, monkeypatch):
    make_fake_db(tmp_path / "db", n_demos=300)
    monkeypatch.delenv("RAIDEN_S3_BUCKET", raising=False)
    monkeypatch.delenv("RAIDEN_CONSOLE_THEME", raising=False)
    monkeypatch.delenv("COLORFGBG", raising=False)
    monkeypatch.setattr(raiden_config, "S3_BUCKET", None)
    synced: list[tuple[int, dict]] = []
    monkeypatch.setattr(
        s3_sync,
        "sync_demo_metadata",
        lambda demo, updates, client=None: synced.append((demo["id"], updates)),
    )
    instance = database.RaidenDB(tmp_path / "db")
    monkeypatch.setattr(database, "_instance", instance)
    instance.synced = synced
    return instance


def _run(coro):
    return asyncio.run(coro)


def _plain(cell) -> str:
    return str(cell).strip().lower()


def _cursor_key(table: DataTable) -> str:
    return table.ordered_rows[table.cursor_row].key.value


async def _settle(pilot) -> None:
    await pilot.pause()
    await pilot.pause()


def test_number_keys_switch_tabs_and_focus_the_table(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("2")
            await _settle(pilot)
            tabs = app.query_one(TabbedContent)
            assert tabs.active == "tab-demonstrations"
            assert app.focused is app.query_one("#demos-table", DataTable)
            await pilot.press("4")
            await _settle(pilot)
            assert tabs.active == "tab-tasks"
            assert app.focused is app.query_one("#tasks-table", DataTable)
            await pilot.press("1")
            await _settle(pilot)
            assert tabs.active == "tab-dashboard"

    _run(go())


def test_y_and_n_mark_the_cursor_row(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("2")
            await _settle(pilot)
            table = app.query_one("#demos-table", DataTable)
            await pilot.press("down", "down")
            first = _cursor_key(table)
            await pilot.press("n")  # failure, then on to the next row
            await _settle(pilot)
            second = _cursor_key(table)
            assert second != first
            await pilot.press("y")
            await _settle(pilot)
            assert db.get_demonstration_by_id(int(first))["status"] == "failure"
            assert db.get_demonstration_by_id(int(second))["status"] == "success"
            assert _plain(table.get_row(first)[5]) == "failure"
            assert (int(second), {"status": "success"}) in db.synced

    _run(go())


def test_space_selects_rows_and_y_marks_them_all(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("2")
            await _settle(pilot)
            table = app.query_one("#demos-table", DataTable)
            keys = [row.key.value for row in table.ordered_rows[:3]]
            await pilot.press("space", "space", "space")  # toggles and advances
            await pilot.press("y")
            await _settle(pilot)
            assert [db.get_demonstration_by_id(int(k))["status"] for k in keys] == [
                "success"
            ] * 3
            pane = app.query_one(console._DemonstrationsPane)
            assert pane._selected_keys == set()

            await pilot.press("a")  # whole page, then esc clears it
            assert len(pane._selected_keys) == table.row_count
            await pilot.press("escape")
            assert pane._selected_keys == set()

    _run(go())


def test_filter_keeps_the_cursor_demo(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("2")
            await _settle(pilot)
            table = app.query_one("#demos-table", DataTable)
            # Put the cursor on a successful demo a few rows down.
            for _ in range(console._PAGE_SIZE):
                if _plain(table.get_row(_cursor_key(table))[5]) == "success":
                    break
                await pilot.press("down")
            key = _cursor_key(table)
            status = app.query_one("#demos-filter-status", Select)
            status.value = "success"
            await _settle(pilot)
            assert all(
                _plain(r[5]) == "success" for r in map(table.get_row, _keys(table))
            )
            assert _cursor_key(table) == key

            # A filter that hides it starts at the top of the first page.
            status.value = "failure"
            await _settle(pilot)
            assert table.cursor_row == 0
            assert all(
                _plain(r[5]) == "failure" for r in map(table.get_row, _keys(table))
            )

            # Task filter and paging work on the filtered list.
            task = db.get_tasks()[0]
            status.clear()
            app.query_one("#demos-filter-task", Select).value = task["id"]
            await _settle(pilot)
            assert {r[2] for r in map(table.get_row, _keys(table))} == {task["name"]}
            first = _keys(table)
            await pilot.press("right_square_bracket")
            await _settle(pilot)
            assert _keys(table) and _keys(table) != first
            assert {r[2] for r in map(table.get_row, _keys(table))} == {task["name"]}

    _run(go())


def _keys(table: DataTable) -> list[str]:
    return [row.key.value for row in table.ordered_rows]


def test_delete_asks_and_defaults_to_cancel(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("2")
            await _settle(pilot)
            table = app.query_one("#demos-table", DataTable)
            key = _cursor_key(table)
            await pilot.press("d")
            await _settle(pilot)
            assert isinstance(app.screen, console._ConfirmScreen)
            await pilot.press("enter")  # Cancel has the focus
            await _settle(pilot)
            assert db.get_demonstration_by_id(int(key)) is not None
            await pilot.press("d")
            await _settle(pilot)
            await pilot.press("escape")
            await _settle(pilot)
            assert not isinstance(app.screen, console._ConfirmScreen)
            assert db.get_demonstration_by_id(int(key)) is not None

    _run(go())


def test_help_and_settings_close_with_escape_and_q(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("question_mark")
            await _settle(pilot)
            assert isinstance(app.screen, console._HelpScreen)
            await pilot.press("q")  # closes the help, does not quit
            await _settle(pilot)
            assert app.is_running and not isinstance(app.screen, console._HelpScreen)
            await pilot.press("s")
            await _settle(pilot)
            assert isinstance(app.screen, console._SettingsScreen)
            await pilot.press("escape")
            await _settle(pilot)
            assert not isinstance(app.screen, console._SettingsScreen)

    _run(go())


def test_enter_on_a_task_fills_the_form(db):
    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.press("4")
            await _settle(pilot)
            await pilot.press("down", "enter")
            await _settle(pilot)
            table = app.query_one("#tasks-table", DataTable)
            row = table.get_row(_cursor_key(table))
            assert app.query_one("#task-name-input", Input).value == row[1]
            assert app.query_one("#task-instruction-input", Input).value == row[2]

    _run(go())


def test_theme_follows_env_and_t_toggles(db, monkeypatch):
    monkeypatch.setenv("COLORFGBG", "0;15")  # dark text on a light terminal

    async def go():
        app = console.RaidenConsole()
        async with app.run_test(size=SIZE) as pilot:
            await _settle(pilot)
            assert app.theme == "raiden-light"
            table = app.query_one("#demos-table", DataTable)
            badge = table.get_row(_keys(table)[0])[5]
            await pilot.press("t")
            await _settle(pilot)
            assert app.theme == "raiden-dark"
            # The badges are repainted in the dark palette.
            assert str(table.get_row(_keys(table)[0])[5].spans) != str(badge.spans)

    _run(go())
    monkeypatch.setenv("RAIDEN_CONSOLE_THEME", "dark")
    assert console._initial_theme() == "raiden-dark"
    monkeypatch.setenv("RAIDEN_CONSOLE_THEME", "nord")
    assert console._initial_theme() == "nord"

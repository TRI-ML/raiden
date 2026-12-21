"""Textual TUI console for managing Raiden metadata."""

from __future__ import annotations

import os
import time
from pathlib import Path

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from raiden.db.database import get_db, reset_db
from raiden.recorder import validate_task_name

_PAGE_SIZE = 20

# ── Theme ─────────────────────────────────────────────────────────────────────
# The project palette (docs/stylesheets/extra.css, raiden.tri.global): a paper
# or near-black ground, ink text and one red accent. Terminals have no web
# fonts, so the identity is carried by colour, uppercase labels and little
# chrome. Status colours (success / failure / pending) are the console's own.

_PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#fbfaf7",
        "panel": "#ffffff",
        "panel-2": "#f3f1ec",
        "control": "#ebe8e1",
        "ink": "#111114",
        "text": "#15151a",
        "dim": "#6b6a66",
        "line": "#dbdad6",
        "line-strong": "#7a7a78",
        "red": "#e60033",
        "success": "#1f8f5a",
        "warning": "#a86400",
        "cursor": "#f9e1e3",
        "on-badge": "#ffffff",
    },
    "dark": {
        "bg": "#0f1013",
        "panel": "#16171b",
        "panel-2": "#1e1f24",
        "control": "#26272d",
        "ink": "#f0efea",
        "text": "#e6e5e0",
        "dim": "#a09f99",
        "line": "#2a2b2e",
        "line-strong": "#807f7d",
        "red": "#ff2d55",
        "success": "#3ecf8e",
        "warning": "#f0b429",
        "cursor": "#3a151f",
        "on-badge": "#0f1013",
    },
}
THEMES = {"light": "raiden-light", "dark": "raiden-dark"}


def _theme(mode: str) -> Theme:
    p = _PALETTES[mode]
    return Theme(
        name=THEMES[mode],
        primary=p["red"],
        secondary=p["dim"],
        accent=p["red"],
        warning=p["warning"],
        error=p["red"],
        success=p["success"],
        foreground=p["text"],
        background=p["bg"],
        surface=p["panel"],
        panel=p["panel-2"],
        dark=mode == "dark",
        variables={
            **{f"rd-{name}": value for name, value in p.items()},
            "block-cursor-background": p["cursor"],
            "block-cursor-foreground": p["ink"],
            "block-cursor-text-style": "bold",
            "block-cursor-blurred-background": p["panel-2"],
            "block-cursor-blurred-foreground": p["text"],
            "block-cursor-blurred-text-style": "none",
            "block-hover-background": p["panel-2"],
            "border": p["red"],
            "border-blurred": p["line"],
            "footer-background": p["bg"],
            "footer-key-foreground": p["red"],
            "footer-description-foreground": p["dim"],
            "scrollbar": p["line"],
            "scrollbar-hover": p["line-strong"],
            "scrollbar-active": p["red"],
            "scrollbar-background": p["bg"],
            "scrollbar-background-hover": p["bg"],
            "scrollbar-background-active": p["bg"],
            "scrollbar-corner-color": p["bg"],
            "input-selection-background": f"{p['red']} 30%",
        },
    )


def _initial_theme() -> str:
    """``RAIDEN_CONSOLE_THEME`` (light, dark or any Textual theme name); else the
    terminal's background when it says (``COLORFGBG``, set by e.g. iTerm2,
    Konsole, rxvt); else dark."""
    choice = os.environ.get("RAIDEN_CONSOLE_THEME", "").strip()
    if choice:
        return THEMES.get(choice.lower(), choice)
    background = os.environ.get("COLORFGBG", "").split(";")[-1]
    return THEMES["light"] if background in {"7", "15"} else THEMES["dark"]


def _palette(app: App) -> dict[str, str]:
    return _PALETTES["dark" if app.current_theme.dark else "light"]


def _badge(status: str, p: dict[str, str]) -> Text:
    """SUCCESS / FAILURE / PENDING as a fixed-width coloured chip."""
    colour = {"success": p["success"], "failure": p["red"]}.get(status, p["warning"])
    return Text.assemble(
        (f" {status.upper():<7} ", f"bold {p['on-badge']} on {colour}")
    )


def _num(n: int, style: str = "") -> Text:
    return Text.assemble((str(n), style), justify="right")


def _bar(counts: dict[str, int], p: dict[str, str], width: int = 20) -> Text:
    """Share of success / failure / pending as one stacked bar."""
    total = sum(counts.values())
    text = Text()
    if not total:
        return Text.assemble(("·" * width, p["line"]))
    used = 0
    for status, colour in (
        ("success", p["success"]),
        ("failure", p["red"]),
        ("pending", p["warning"]),
    ):
        n = round(width * counts.get(status, 0) / total)
        n = min(n, width - used)
        text.append("█" * n, style=colour)
        used += n
    text.append("·" * (width - used), style=p["line"])
    ok = counts.get("success", 0)
    text.append(f" {round(100 * ok / total):>3}%", style=p["dim"])
    return text


def _short_path(path: str) -> str:
    home = str(Path.home())
    if path and home != "/" and path.startswith(home + "/"):
        return "~" + path[len(home) :]
    return path


# ── CSS ───────────────────────────────────────────────────────────────────────

_CSS = """
Screen { background: $background; color: $foreground; }

/* ── Header: one line, brand left, context right ─────────── */
_AppHeader {
    dock: top;
    height: 1;
    padding: 0 1;
    background: $background;
}
#brand { width: auto; color: $rd-red; text-style: bold; }
#brand-sub { width: auto; color: $rd-dim; margin-left: 1; }
#header-info { width: 1fr; color: $rd-dim; text-align: right; }

Footer { background: $background; }

/* ── Tabs ───────────────────────────────────────────────── */
TabbedContent { height: 1fr; }
TabbedContent ContentSwitcher { height: 1fr; }
Tabs { background: $background; }
Tab { color: $rd-dim; }
Tab.-active { color: $rd-ink; text-style: bold; }
Tabs:focus .-active { background: $rd-cursor; color: $rd-ink; }
Underline > .underline--bar { color: $rd-red; background: $rd-line; }
TabPane { padding: 1 1 0 1; height: 1fr; }

/* ── Labels ─────────────────────────────────────────────── */
.section-title { color: $rd-dim; text-style: bold; height: 1; margin-top: 1; }
.hint { color: $rd-dim; width: auto; height: 1; margin: 0 1; }
.spacer { width: 1fr; height: 1; }
.bar-group { width: auto; height: 1; }

/* ── Tables ─────────────────────────────────────────────── */
DataTable { background: $background; height: 1fr; scrollbar-size: 1 1; }
DataTable > .datatable--header { background: $rd-panel-2; color: $rd-dim; }
DataTable:focus > .datatable--header { background-tint: transparent; }
DataTable:focus { background-tint: transparent; }
.empty {
    height: 1fr;
    content-align: center middle;
    text-align: center;
    color: $rd-dim;
    display: none;
}

/* ── One-line bars of compact controls ──────────────────── */
.bar { height: 1; margin-top: 1; }
.bar.top { margin-top: 0; margin-bottom: 1; }
Button.-textual-compact {
    min-width: 0;
    margin-right: 1;
    background: $rd-control;
    color: $rd-ink;
    text-style: none;
}
Button.-textual-compact:hover { background: $rd-line; }
Button.-textual-compact:focus { background: $rd-ink; color: $rd-bg; text-style: bold; }
Button.ok { color: $rd-success; text-style: bold; }
Button.bad, Button.danger { color: $rd-red; text-style: bold; }
Button.primary { background: $rd-ink; color: $rd-bg; text-style: bold; }
Button.primary:hover { background: $rd-red; color: $rd-on-badge; }
Select.-textual-compact { width: 24; margin-right: 1; }
Select.-textual-compact > SelectCurrent { background: $rd-control; }
Select.-textual-compact.-has-value > SelectCurrent Static#label { color: $rd-ink; }
Input.-textual-compact { width: 28; margin-right: 1; background: $rd-control; }
#teacher-name-input { width: 44; }
Input.-textual-compact:focus { background: $rd-cursor; }
#task-instruction-input { width: 1fr; }

/* ── Dashboard ──────────────────────────────────────────── */
.stat-row { height: 2; }
.stat {
    width: 1fr;
    height: 2;
    padding: 0 1;
    margin-right: 1;
    background: $rd-panel;
    border-left: outer $rd-line-strong;
}
.stat.-success { border-left: outer $rd-success; }
.stat.-failure { border-left: outer $rd-red; }
.stat.-pending { border-left: outer $rd-warning; }
#by-task-table, #by-teacher-table { height: auto; max-height: 45%; }

/* ── Modals ─────────────────────────────────────────────── */
_ConfirmScreen, _SettingsScreen, _HelpScreen { align: center middle; }
.dialog {
    background: $rd-panel;
    border: solid $rd-line-strong;
    padding: 1 2;
    height: auto;
    max-height: 90%;
}
.dialog-title { color: $rd-red; text-style: bold; margin-bottom: 1; }
#confirm-dialog { width: 56; border: solid $rd-red; }
#confirm-dialog .confirm-msg { color: $rd-ink; margin-bottom: 1; }
#settings-dialog { width: 76; }
#help-dialog { width: 84; height: 90%; max-height: 48; }
#help-body { height: 1fr; }
.help-heading { color: $rd-dim; text-style: bold; margin-top: 1; }
.help-body { color: $rd-text; }
.settings-row { height: 1; }
.settings-key { color: $rd-dim; width: 22; }
.settings-val { color: $rd-ink; width: 1fr; }
.dialog-buttons { height: 1; margin-top: 1; }
"""


# ── Helpers ───────────────────────────────────────────────────────────────────


def _fmt_dt(iso: str) -> str:
    return iso[:16].replace("T", " ") if iso else ""


def _select_val(sel: Select):
    """Return the selected value, or None if blank.

    Uses both identity and type-name checks so it works regardless of whether
    the installed Textual version uses a singleton or not for NoSelection.
    """
    v = sel.value
    if v is Select.BLANK:
        return None
    if type(v).__name__ == "NoSelection":
        return None
    return v


# ── Custom header ─────────────────────────────────────────────────────────────


class _AppHeader(Horizontal):
    def compose(self) -> ComposeResult:
        yield Static("RAIDEN", id="brand")
        yield Static("console", id="brand-sub")
        yield Static("", id="header-info")


# ── Modals ────────────────────────────────────────────────────────────────────


class _ConfirmScreen(ModalScreen[bool]):
    """Generic yes/no confirmation modal (Cancel has the focus; Esc cancels)."""

    AUTO_FOCUS = "#confirm-no"
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, message: str, verb: str = "Confirm") -> None:
        super().__init__()
        self._message = message
        self._verb = verb

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog", classes="dialog"):
            yield Label("WARNING", classes="dialog-title")
            yield Static(self._message, classes="confirm-msg", markup=False)
            with Horizontal(classes="dialog-buttons"):
                yield Button(
                    self._verb, id="confirm-yes", classes="danger", compact=True
                )
                yield Button("Cancel", id="confirm-no", compact=True)

    def action_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirm-yes")
    def _confirm(self, event: Button.Pressed) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#confirm-no")
    def _cancel(self, event: Button.Pressed) -> None:
        self.dismiss(False)


class _SettingsScreen(ModalScreen):
    BINDINGS = [
        Binding("escape,q,s", "close", "Close"),
    ]

    def compose(self) -> ComposeResult:
        from raiden._config import S3_BASE_PREFIX, S3_BUCKET

        db = get_db()
        rows = [
            ("DB directory", _short_path(str(db._db_dir.resolve()))),
            ("Demonstrations", str(len(db.get_demonstrations()))),
            ("Teachers", str(len(db.get_teachers()))),
            ("Tasks", str(len(db.get_tasks()))),
            ("Calibration results", str(len(db.get_calibration_results()))),
            ("Camera configs", str(len(db.get_camera_configs()))),
            (
                "S3",
                f"s3://{S3_BUCKET}/{S3_BASE_PREFIX}"
                if S3_BUCKET
                else "not set (RAIDEN_S3_BUCKET)",
            ),
            ("Theme", f"{self.app.theme}  (t toggles light / dark)"),
        ]
        with Vertical(id="settings-dialog", classes="dialog"):
            yield Label("SETTINGS", classes="dialog-title")
            for key, value in rows:
                with Horizontal(classes="settings-row"):
                    yield Static(key, classes="settings-key")
                    yield Static(value, classes="settings-val", markup=False)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Close  esc", id="settings-close", compact=True)

    def action_close(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#settings-close")
    def _close(self, event: Button.Pressed) -> None:
        self.dismiss()


_HELP = [
    (
        "WORKFLOW",
        "Mark each episode as success or failure on the teaching hardware while\n"
        "recording; open the console to correct mistakes. Only successful\n"
        "demonstrations are converted by  rd convert.",
    ),
    (
        "DURING RECORDING",
        "Left pedal / leader button          start or stop recording\n"
        "Middle pedal / top leader button    mark as success\n"
        "Right pedal / bottom leader button  mark as failure",
    ),
    (
        "DEMONSTRATIONS TAB",
        "↑ ↓  PgUp PgDn       move the cursor\n"
        "y  /  n              mark success / failure\n"
        "d                    delete (asks first)\n"
        "space                select or unselect the row\n"
        "a  /  esc            select the whole page / clear the selection\n"
        "[  /  ]              previous / next page\n"
        "Actions apply to the selected rows, or to the cursor row when none is\n"
        "selected. Reassign moves them to another teacher or task. The task and\n"
        "status filters narrow the list; changing one clears the selection.",
    ),
    (
        "TEACHERS AND TASKS TABS",
        "enter (or click) on a row   copy it into the form to rename / edit\n"
        "Add / Update / Delete       act on the form and the cursor row",
    ),
    (
        "EVERYWHERE",
        "1 2 3 4   Dashboard / Demonstrations / Teachers / Tasks\n"
        "S         sync from S3 (import recordings made elsewhere)\n"
        "r         refresh now (the console also follows the DB on its own)\n"
        "s         settings (DB path, counts, S3)\n"
        "t         light / dark theme (ctrl+p lists every theme)\n"
        "?         this help          q  quit",
    ),
]


class _HelpScreen(ModalScreen):
    BINDINGS = [
        Binding("escape,q,question_mark", "close", "Close"),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog", classes="dialog"):
            yield Label("RAIDEN CONSOLE · HELP", classes="dialog-title")
            with VerticalScroll(id="help-body"):
                for heading, body in _HELP:
                    yield Static(heading, classes="help-heading")
                    yield Static(body, classes="help-body", markup=False)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Close  esc", id="help-close", compact=True)

    def action_close(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#help-close")
    def _close(self, event: Button.Pressed) -> None:
        self.dismiss()


def _selected_id(table: DataTable) -> int | None:
    if table.row_count == 0:
        return None
    try:
        row = table.get_row_at(table.cursor_row)
        return int(str(row[0]))
    except Exception:
        return None


def _cell_key(cell) -> object:
    # rich's Text.__eq__ ignores the base style, so compare it explicitly;
    # otherwise a theme switch would not repaint the badges.
    if isinstance(cell, Text):
        return (cell.plain, str(cell.style), tuple(cell.spans), cell.justify)
    return cell


def _sync_rows(
    table: DataTable, rows: list[tuple[str, tuple]], keep_view: bool = True
) -> None:
    """Show *rows* (``(row_key, cells)`` pairs, in order) in *table*.

    ``DataTable.clear()`` moves the cursor to row 0 and scrolls to the top, so
    clearing and re-adding every table on the periodic refresh made a scrolled
    table jump back to the start. Instead, an unchanged row set is patched
    cell by cell, which leaves the cursor and the scroll offsets alone. A
    changed row set (new recording, deletion, another page) is rebuilt with
    the cursor kept on the same row key and the same row kept at the top of
    the view. ``keep_view=False`` rebuilds at the top, as for a new page.
    """
    keys = [key for key, _ in rows]
    old_keys = [row.key.value for row in table.ordered_rows]
    if keep_view and keys == old_keys:
        columns = [column.key for column in table.ordered_columns]
        for key, cells in rows:
            for column, old, new in zip(columns, table.get_row(key), cells):
                if _cell_key(old) != _cell_key(new):
                    table.update_cell(key, column, new, update_width=True)
        return

    cursor_row = table.cursor_row
    cursor_key = old_keys[cursor_row] if 0 <= cursor_row < len(old_keys) else None
    top_row = int(table.scroll_y)
    top_key = old_keys[top_row] if 0 <= top_row < len(old_keys) else None
    scroll_x, scroll_y = table.scroll_x, table.scroll_y

    table.clear()
    for key, cells in rows:
        table.add_row(*cells, key=key)
    if not keep_view or not rows:
        return

    index = {key: i for i, key in enumerate(keys)}
    row = index.get(cursor_key, min(cursor_row, len(rows) - 1))
    top = index.get(top_key, scroll_y)
    table.move_cursor(row=row, scroll=False)
    # clear() zeroed the offsets and the cursor watcher scrolls the cursor into
    # view once the new rows are measured; restore the view after both.
    table.scroll_to(scroll_x, top, animate=False, immediate=True)
    table.call_after_refresh(table.scroll_to, scroll_x, top, animate=False)


def _set_options(select: Select, options: list[tuple[str, object]]) -> None:
    """Replace *select*'s options only when they changed, keeping its value.

    ``Select.set_options`` rebuilds the drop-down list, which closes or resets
    an open drop-down; the periodic refresh used to do that every 2 s.
    """
    if getattr(select, "_raiden_options", None) == options:
        return
    previous = _select_val(select)
    select.set_options(options)
    select._raiden_options = options  # type: ignore[attr-defined]
    if previous is not None and any(value == previous for _, value in options):
        select.value = previous


def _db_signature() -> tuple:
    """(mtime, size) of every collection file: changes whenever the DB is written."""
    db_dir = get_db()._db_dir
    signature = []
    for path in sorted(db_dir.glob("*.json")):
        try:
            stat = path.stat()
        except OSError:
            continue
        signature.append((path.name, stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


# ── App ───────────────────────────────────────────────────────────────────────

_TABS = ("tab-dashboard", "tab-demonstrations", "tab-teachers", "tab-tasks")


class RaidenConsole(App):
    """Interactive console for managing Raiden demonstrations and metadata."""

    CSS = _CSS
    TITLE = "Raiden Console"
    AUTO_FOCUS = "DataTable"
    BINDINGS = [
        Binding("1", "tab(0)", "Dashboard", show=False),
        Binding("2", "tab(1)", "Demonstrations", show=False),
        Binding("3", "tab(2)", "Teachers", show=False),
        Binding("4", "tab(3)", "Tasks", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("S", "sync_s3", "Sync S3"),
        Binding("s", "open_settings", "Settings", show=False),
        Binding("r", "refresh", "Refresh", show=False),
        Binding("t", "toggle_theme", "Light/dark", show=False),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        for mode in THEMES:
            self.register_theme(_theme(mode))

    def get_theme_variable_defaults(self) -> dict[str, str]:
        # Our CSS uses $rd-*; other themes (ctrl+p) fall back to the dark palette.
        return {f"rd-{name}": value for name, value in _PALETTES["dark"].items()}

    def compose(self) -> ComposeResult:
        yield _AppHeader()
        with TabbedContent():
            with TabPane("[dim]1[/] Dashboard", id="tab-dashboard"):
                yield _DashboardPane()
            with TabPane("[dim]2[/] Demonstrations", id="tab-demonstrations"):
                yield _DemonstrationsPane()
            with TabPane("[dim]3[/] Teachers", id="tab-teachers"):
                yield _TeachersPane()
            with TabPane("[dim]4[/] Tasks", id="tab-tasks"):
                yield _TasksPane()
        yield Footer()

    # The recorder writes the DB from another process, so poll it; a poll that
    # finds no DB file changed does nothing, but redraw at least this often.
    _POLL_S = 2.0
    _MAX_IDLE_S = 30.0
    _db_seen: tuple | None = None
    _last_refresh = 0.0

    def on_mount(self) -> None:
        theme = _initial_theme()
        self.theme = theme if theme in self.available_themes else THEMES["dark"]
        # Badges and bars carry the palette's colours: repaint on a theme switch.
        self.theme_changed_signal.subscribe(self, lambda _: self.action_refresh())
        self.set_interval(self._POLL_S, self._poll_db)
        self.action_refresh()

    def _poll_db(self) -> None:
        try:
            signature = _db_signature()
        except Exception:
            signature = None
        stale = time.monotonic() - self._last_refresh >= self._MAX_IDLE_S
        if signature is None or signature != self._db_seen or stale:
            self.action_refresh()

    def action_tab(self, index: int) -> None:
        # Drop the focus first: a focused widget in the pane being hidden hands
        # the focus to a sibling, and TabbedContent then switches back to it.
        self.set_focus(None)
        self.query_one(TabbedContent).active = _TABS[index]
        self.call_after_refresh(self._focus_tab, index)

    def _focus_tab(self, index: int) -> None:
        """Focus the tab's table (else its first control) so its keys work."""
        pane = self.query_one(f"#{_TABS[index]}", TabPane)
        widgets = [*pane.query(DataTable), *pane.query("*")]
        for widget in widgets:
            if widget.focusable and widget.display:
                widget.focus()
                return

    def action_toggle_theme(self) -> None:
        dark = self.theme == THEMES["dark"]
        self.theme = THEMES["light"] if dark else THEMES["dark"]

    def action_open_settings(self) -> None:
        self.push_screen(_SettingsScreen())

    def action_help(self) -> None:
        self.push_screen(_HelpScreen())

    def action_refresh(self) -> None:
        import json as _json  # noqa: PLC0415

        try:
            self._db_seen = _db_signature()
        except Exception:
            self._db_seen = None
        self._last_refresh = time.monotonic()
        for cls in (_DashboardPane, _DemonstrationsPane, _TeachersPane, _TasksPane):
            try:
                self.query_one(cls).safe_refresh()  # type: ignore[attr-defined]
            except _json.JSONDecodeError:
                # DB file corrupt — repair and reload the singleton, then retry
                try:
                    get_db().repair()
                    reset_db()
                    self.query_one(cls).safe_refresh()  # type: ignore[attr-defined]
                except Exception:
                    pass
            except Exception:
                pass
        try:
            self._update_header()
        except Exception:
            pass

    def _update_header(self) -> None:
        from raiden._config import S3_BUCKET

        db = get_db()
        n = len(db.get_demonstrations())
        s3 = f"s3://{S3_BUCKET}" if S3_BUCKET else "S3 not set"
        info = f"{n} demos  ·  {_short_path(str(db._db_dir))}  ·  {s3}"
        self.query_one("#header-info", Static).update(Text(info))

    def action_sync_s3(self) -> None:
        """Discover demonstrations on S3 and import any not in the local DB."""
        from raiden._config import S3_BASE_PREFIX, S3_BUCKET, S3_RAW_STAGE

        # markup=False: messages contain s3:// paths and raw exception text that
        # would otherwise be parsed as Textual markup and can crash rendering.
        if not S3_BUCKET:
            self.notify(
                "Set RAIDEN_S3_BUCKET to sync from S3.",
                severity="warning",
                markup=False,
            )
            return
        raw_prefix = f"{S3_BASE_PREFIX.rstrip('/')}/{S3_RAW_STAGE}"
        self.notify(f"Scanning s3://{S3_BUCKET}/{raw_prefix} ...", markup=False)
        try:
            from raiden.s3_sync import import_new_s3_demonstrations

            imported, linked = import_new_s3_demonstrations(
                S3_BUCKET, raw_prefix, get_db()
            )
        except Exception as e:  # network / credentials / parse errors
            self.notify(f"S3 sync failed: {e}", severity="error", markup=False)
            return
        if imported or linked:
            msg = f"S3 sync: {imported} imported, {linked} linked to local."
        else:
            msg = "S3 sync: nothing new."
        self.notify(msg, severity="information", markup=False)
        self.action_refresh()

    @on(TabbedContent.TabActivated)
    def _on_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        self.action_refresh()


# ── Tables ─────────────────────────────────────────────────────────────────────


class _Table(DataTable):
    """Row-cursor table whose coloured cells (badges, bars) keep their colours
    on the cursor row instead of taking the cursor's text colour."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("cursor_type", "row")
        kwargs.setdefault("cursor_foreground_priority", "renderable")
        super().__init__(**kwargs)


# ── Dashboard pane ─────────────────────────────────────────────────────────────

_STATS = (
    ("total", "TOTAL", ""),
    ("pending", "PENDING", "-pending"),
    ("success", "SUCCESS", "-success"),
    ("failure", "FAILURE", "-failure"),
    ("converted", "CONVERTED", ""),
    ("s3", "ON S3", ""),
)
_BREAKDOWN_COLUMNS = (
    "TOTAL",
    "SUCCESS",
    "FAILURE",
    "PENDING",
    "CONVERTED",
    "ON S3",
    "SUCCESS / FAILURE / PENDING",
)


class _DashboardPane(Vertical):
    def compose(self) -> ComposeResult:
        with Horizontal(classes="stat-row"):
            for key, _, cls in _STATS:
                yield Static("", id=f"stat-{key}", classes=f"stat {cls}")
        yield Static("BY TASK", classes="section-title")
        yield _Table(id="by-task-table")
        yield Static("BY TEACHER", classes="section-title")
        yield _Table(id="by-teacher-table")

    def on_mount(self) -> None:
        self.query_one("#by-task-table", DataTable).add_columns(
            "TASK", *_BREAKDOWN_COLUMNS
        )
        self.query_one("#by-teacher-table", DataTable).add_columns(
            "TEACHER", *_BREAKDOWN_COLUMNS
        )
        self.safe_refresh()

    def safe_refresh(self) -> None:
        try:
            self.refresh_data()
        except Exception:
            pass

    def refresh_data(self) -> None:
        db = get_db()
        demos = db.get_demonstrations()
        tasks = db.get_tasks()
        teachers = db.get_teachers()
        p = _palette(self.app)

        by_status: dict[str, int] = {}
        totals = {"total": len(demos), "converted": 0, "s3": 0}
        for d in demos:
            s = d.get("status", "pending")
            by_status[s] = by_status.get(s, 0) + 1
            totals["converted"] += bool(d.get("converted", False))
            totals["s3"] += bool(d.get("s3_data_path"))
        totals.update(
            {s: by_status.get(s, 0) for s in ("pending", "success", "failure")}
        )

        colours = {
            "success": p["success"],
            "failure": p["red"],
            "pending": p["warning"],
        }
        for key, label, _ in _STATS:
            value = Text.assemble(
                (label, f"bold {p['dim']}"),
                "\n",
                (str(totals[key]), f"bold {colours.get(key, p['ink'])}"),
            )
            if key in colours and totals["total"]:
                share = round(100 * totals[key] / totals["total"])
                value.append(f"  {share}%", style=p["dim"])
            self.query_one(f"#stat-{key}", Static).update(value)

        self._fill("#by-task-table", tasks, "task_id", demos, p)
        self._fill("#by-teacher-table", teachers, "teacher_id", demos, p)

    def _fill(self, table_id: str, items, field: str, demos, p) -> None:
        status: dict[int, dict[str, int]] = {}
        converted: dict[int, int] = {}
        on_s3: dict[int, int] = {}
        for d in demos:
            item_id = d.get(field)
            if item_id is None:
                continue
            counts = status.setdefault(item_id, {})
            s = d.get("status", "pending")
            counts[s] = counts.get(s, 0) + 1
            converted[item_id] = converted.get(item_id, 0) + bool(d.get("converted"))
            on_s3[item_id] = on_s3.get(item_id, 0) + bool(d.get("s3_data_path"))

        rows = []
        for item in items:
            c = status.get(item["id"], {})
            rows.append(
                (
                    str(item["id"]),
                    (
                        item["name"],
                        _num(sum(c.values()), "bold"),
                        _num(c.get("success", 0), p["success"]),
                        _num(c.get("failure", 0), p["red"]),
                        _num(c.get("pending", 0), p["warning"]),
                        _num(converted.get(item["id"], 0)),
                        _num(on_s3.get(item["id"], 0)),
                        _bar(c, p),
                    ),
                )
            )
        _sync_rows(self.query_one(table_id, DataTable), rows)


# ── Demonstrations table with Space-to-toggle ─────────────────────────────────


class _DemoTable(_Table):
    """DataTable subclass that emits RowToggled when Space is pressed."""

    BINDINGS = [Binding("space", "toggle_row", "Select")]

    class RowToggled(Message):
        def __init__(self, row_index: int) -> None:
            super().__init__()
            self.row_index = row_index

    def action_toggle_row(self) -> None:
        if self.row_count > 0:
            self.post_message(self.RowToggled(self.cursor_row))


# ── Demonstrations pane ───────────────────────────────────────────────────────

_STATUS_FILTER = [
    ("Pending", "pending"),
    ("Success", "success"),
    ("Failure", "failure"),
]


class _DemonstrationsPane(Vertical):
    BINDINGS = [
        Binding("y", "mark('success')", "Success"),
        Binding("n", "mark('failure')", "Failure"),
        Binding("d,delete", "delete", "Delete", key_display="d"),
        Binding("a", "select_page", "Select page", show=False),
        Binding("escape", "clear_selection", "Clear selection", show=False),
        Binding("left_square_bracket", "page(-1)", "Previous page", show=False),
        Binding("right_square_bracket", "page(1)", "Next page", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._page = 0
        self._selected_keys: set[str] = set()
        self._filters: tuple = (None, None)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="bar top"):
            yield Select([], id="demos-filter-task", prompt="All tasks", compact=True)
            yield Select(
                _STATUS_FILTER,
                id="demos-filter-status",
                prompt="Any status",
                compact=True,
            )
            yield Static("", classes="spacer")
            yield Static("", id="demos-page-label", classes="hint")
            with Horizontal(id="demos-pagination", classes="bar-group"):
                yield Button("Prev [", id="demos-prev", compact=True)
                yield Button("Next ]", id="demos-next", compact=True)
        yield _DemoTable(id="demos-table")
        yield Static("", id="demos-empty", classes="empty")
        with Horizontal(classes="bar"):
            yield Button("Success y", id="demo-success", classes="ok", compact=True)
            yield Button("Failure n", id="demo-failure", classes="bad", compact=True)
            yield Button("Delete d", id="demo-delete", classes="danger", compact=True)
            yield Static("", id="demos-sel-label", classes="hint")
            yield Button("Select page a", id="demos-sel-all", compact=True)
            yield Button("Clear esc", id="demos-sel-clear", compact=True)
        with Horizontal(classes="bar"):
            yield Static("Reassign to", classes="hint")
            yield Select([], id="demo-teacher-select", prompt="teacher…", compact=True)
            yield Select([], id="demo-task-select", prompt="task…", compact=True)
            yield Button("Apply", id="demo-update", classes="primary", compact=True)

    def on_mount(self) -> None:
        table = self.query_one("#demos-table", _DemoTable)
        table.add_column("", key="sel", width=1)
        table.add_columns(
            "ID",
            "TASK",
            "TEACHER",
            "CONTROL",
            "STATUS",
            "CONVERTED",
            "CREATED",
            "PATH",
        )
        self.safe_refresh()

    def safe_refresh(self) -> None:
        try:
            self.refresh_data()
        except Exception:
            pass

    def _sel_mark(self, selected: bool) -> Text:
        return Text.assemble(("●" if selected else " ", _palette(self.app)["red"]))

    def _filtered_demos(self, demos: list[dict]) -> list[dict]:
        task_id, status = self._filters
        if task_id is not None:
            demos = [d for d in demos if d.get("task_id") == task_id]
        if status is not None:
            demos = [d for d in demos if d.get("status", "pending") == status]
        return sorted(demos, key=lambda d: d.get("created_at", ""), reverse=True)

    def refresh_data(self, keep_view: bool = True) -> None:
        db = get_db()
        table = self.query_one("#demos-table", _DemoTable)
        p = _palette(self.app)

        tasks = db.get_tasks()
        teachers = db.get_teachers()
        task_map = {t["id"]: t["name"] for t in tasks}
        teacher_map = {t["id"]: t["name"] for t in teachers}

        every_demo = db.get_demonstrations()
        all_demos = self._filtered_demos(every_demo)
        total = len(all_demos)
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
        self._page = min(self._page, total_pages - 1)

        page_demos = all_demos[self._page * _PAGE_SIZE : (self._page + 1) * _PAGE_SIZE]
        rows = []
        for d in page_demos:
            row_key = str(d["id"])
            rows.append(
                (
                    row_key,
                    (
                        self._sel_mark(row_key in self._selected_keys),
                        Text.assemble((row_key, p["dim"])),
                        task_map.get(d.get("task_id"), "?"),
                        teacher_map.get(d.get("teacher_id"), "?"),
                        d.get("control") or "?",
                        _badge(d.get("status", "pending"), p),
                        Text.assemble(
                            ("✓", p["success"])
                            if d.get("converted")
                            else ("·", p["dim"])
                        ),
                        _fmt_dt(d.get("created_at", "")),
                        # S3-only demos have no local raw path; show where the data lives.
                        _short_path(
                            d.get("raw_data_path") or d.get("s3_data_path") or ""
                        ),
                    ),
                )
            )
        _sync_rows(table, rows, keep_view=keep_view)

        n_all = len(every_demo)
        filtered = self._filters != (None, None)
        if not rows:
            empty = (
                "No demonstrations match the filters."
                if filtered
                else "No demonstrations yet.\n\n"
                "Record one with  rd record,  or press  S  to import from S3."
            )
            self.query_one("#demos-empty", Static).update(empty)
        table.display = bool(rows)
        self.query_one("#demos-empty").display = not rows

        count = f"{total} of {n_all} demos" if filtered else f"{total} demos"
        if total_pages > 1:
            count += f"  ·  page {self._page + 1}/{total_pages}"
        self.query_one("#demos-page-label", Static).update(count)
        self.query_one("#demos-pagination").display = total_pages > 1

        task_options = [(t["name"], t["id"]) for t in tasks]
        _set_options(self.query_one("#demos-filter-task", Select), task_options)
        _set_options(
            self.query_one("#demo-teacher-select", Select),
            [(t["name"], t["id"]) for t in teachers],
        )
        _set_options(self.query_one("#demo-task-select", Select), task_options)

        self._update_sel_label()

    # ── filters ────────────────────────────────────────────────────────────

    @on(Select.Changed, "#demos-filter-task, #demos-filter-status")
    def _on_filter(self, event: Select.Changed) -> None:
        filters = (
            _select_val(self.query_one("#demos-filter-task", Select)),
            _select_val(self.query_one("#demos-filter-status", Select)),
        )
        if filters == self._filters:
            return
        self._filters = filters
        # Hidden rows must not stay selected; then land on the page that
        # still shows the cursor's demo, if the filter keeps it.
        self._clear_selection_marks()
        cursor = self._cursor_id()
        keys = [d["id"] for d in self._filtered_demos(get_db().get_demonstrations())]
        self._page = keys.index(cursor) // _PAGE_SIZE if cursor in keys else 0
        self.refresh_data()

    # ── selection helpers ──────────────────────────────────────────────────

    def _cursor_id(self) -> int | None:
        table = self.query_one("#demos-table", _DemoTable)
        if table.row_count == 0:
            return None
        try:
            return int(table.ordered_rows[table.cursor_row].key.value)
        except Exception:
            return None

    def _selected_ids(self) -> list[int]:
        """Return selected demo IDs, falling back to the cursor row if none selected."""
        if self._selected_keys:
            return [int(k) for k in self._selected_keys]
        cid = self._cursor_id()
        return [cid] if cid is not None else []

    def _update_sel_label(self) -> None:
        n = len(self._selected_keys)
        p = _palette(self.app)
        text = (
            Text.assemble((f"{n} selected", f"bold {p['ink']}"))
            if n
            else Text.assemble(("space selects rows", p["dim"]))
        )
        self.query_one("#demos-sel-label", Static).update(text)

    def _advance_cursor(self) -> None:
        """Move the cursor to the next row (used after single-row actions)."""
        table = self.query_one("#demos-table", _DemoTable)
        if table.row_count > 0:
            table.move_cursor(row=min(table.cursor_row + 1, table.row_count - 1))

    @on(_DemoTable.RowToggled)
    def _on_row_toggled(self, event: _DemoTable.RowToggled) -> None:
        table = self.query_one("#demos-table", _DemoTable)
        try:
            row_key = table.ordered_rows[event.row_index].key.value
            selected = row_key not in self._selected_keys
            if selected:
                self._selected_keys.add(row_key)
            else:
                self._selected_keys.discard(row_key)
            table.update_cell(row_key, "sel", self._sel_mark(selected))
            self._update_sel_label()
            self._advance_cursor()
        except Exception:
            pass

    def action_select_page(self) -> None:
        table = self.query_one("#demos-table", _DemoTable)
        for row in table.ordered_rows:
            self._selected_keys.add(row.key.value)
            table.update_cell(row.key, "sel", self._sel_mark(True))
        self._update_sel_label()

    def _clear_selection_marks(self) -> None:
        table = self.query_one("#demos-table", _DemoTable)
        for row in table.ordered_rows:
            if row.key.value in self._selected_keys:
                table.update_cell(row.key, "sel", self._sel_mark(False))
        self._selected_keys.clear()
        self._update_sel_label()

    def action_clear_selection(self) -> None:
        self._clear_selection_marks()

    @on(Button.Pressed, "#demos-sel-all")
    def _select_all(self, event: Button.Pressed) -> None:
        self.action_select_page()

    @on(Button.Pressed, "#demos-sel-clear")
    def _clear_selection(self, event: Button.Pressed) -> None:
        self._clear_selection_marks()

    # ── pagination ─────────────────────────────────────────────────────────

    def action_page(self, step: int) -> None:
        total = len(self._filtered_demos(get_db().get_demonstrations()))
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
        page = min(max(self._page + step, 0), total_pages - 1)
        if page != self._page:
            self._selected_keys.clear()
            self._page = page
            self.refresh_data(keep_view=False)

    @on(Button.Pressed, "#demos-prev")
    def _prev_page(self, event: Button.Pressed) -> None:
        self.action_page(-1)

    @on(Button.Pressed, "#demos-next")
    def _next_page(self, event: Button.Pressed) -> None:
        self.action_page(1)

    # ── actions ────────────────────────────────────────────────────────────

    def action_mark(self, status: str) -> None:
        self._set_status(self._selected_ids(), status)

    @on(Button.Pressed, "#demo-success")
    def _mark_success(self, event: Button.Pressed) -> None:
        self.action_mark("success")

    @on(Button.Pressed, "#demo-failure")
    def _mark_failure(self, event: Button.Pressed) -> None:
        self.action_mark("failure")

    def _set_status(self, ids: list, status: str) -> None:
        """Update the verdict for *ids*, keeping metadata.json (local + S3) in sync.

        The DB is recoverable from the metadata on S3, so an override that only
        touched the DB would be silently reverted on the next S3 import.
        """
        if not ids:
            return
        single = not self._selected_keys
        db = get_db()
        for demo_id in ids:
            db.update_demonstration(demo_id, status=status)
            demo = db.get_demonstration_by_id(demo_id)
            if demo is not None:
                try:
                    from raiden.s3_sync import sync_demo_metadata

                    sync_demo_metadata(demo, {"status": status})
                except Exception:
                    pass
        # Drop the acted-on rows from the selection so a stale multi-select
        # (e.g. a leftover "Select All") can't silently apply to the next action.
        self._selected_keys -= {str(i) for i in ids}
        self.refresh_data()
        if single:
            self._advance_cursor()
        else:
            self.notify(f"Marked {len(ids)} demonstrations as {status}.")

    @on(Button.Pressed, "#demo-update")
    def _update_demo(self, event: Button.Pressed) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        single = not self._selected_keys
        kwargs: dict = {}
        teacher_val = _select_val(self.query_one("#demo-teacher-select", Select))
        task_val = _select_val(self.query_one("#demo-task-select", Select))
        if teacher_val is not None:
            kwargs["teacher_id"] = teacher_val
        if task_val is not None:
            kwargs["task_id"] = task_val
        if not kwargs:
            self.notify("Pick a teacher and/or a task to reassign to.", markup=False)
        if kwargs:
            db = get_db()
            # Resolve reassigned ids to the names stored in metadata.json so the
            # recording stays self-describing (recoverable from S3).
            meta_updates: dict = {}
            if teacher_val is not None:
                teacher = db.get_teacher_by_id(teacher_val)
                if teacher is not None:
                    meta_updates["teacher_name"] = teacher["name"]
            if task_val is not None:
                task = next((t for t in db.get_tasks() if t["id"] == task_val), None)
                if task is not None:
                    meta_updates["task_name"] = task["name"]
                    meta_updates["task_instruction"] = task.get("instruction", "")
            for demo_id in ids:
                db.update_demonstration(demo_id, **kwargs)
                if meta_updates:
                    demo = db.get_demonstration_by_id(demo_id)
                    if demo is not None:
                        try:
                            from raiden.s3_sync import sync_demo_metadata

                            sync_demo_metadata(demo, meta_updates)
                        except Exception:
                            pass
            # Drop the acted-on rows from the selection so a stale multi-select
            # (e.g. a leftover "Select All") can't silently apply to the next action.
            self._selected_keys -= {str(i) for i in ids}
            self.refresh_data()
            if single:
                self._advance_cursor()
            else:
                self.notify(f"Reassigned {len(ids)} demonstrations.")

    def action_delete(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        single = not self._selected_keys
        n = len(ids)
        msg = (
            f"Delete {n} demonstrations from the database?"
            if n > 1
            else f"Delete demonstration #{ids[0]} from the database?"
        ) + "\nThe recorded files are not deleted."

        def _on_confirm(confirmed: bool) -> None:
            if confirmed:
                db = get_db()
                for demo_id in ids:
                    db.delete_demonstration(demo_id)
                self._selected_keys -= {str(i) for i in ids}
                self.refresh_data()
                if single:
                    self._advance_cursor()

        self.app.push_screen(_ConfirmScreen(msg, verb="Delete"), _on_confirm)

    @on(Button.Pressed, "#demo-delete")
    def _delete_demo(self, event: Button.Pressed) -> None:
        self.action_delete()


# ── Teachers pane ─────────────────────────────────────────────────────────────


class _TeachersPane(Vertical):
    def compose(self) -> ComposeResult:
        yield _Table(id="teachers-table")
        yield Static(
            "No teachers yet. Type a name below and press Add.",
            id="teachers-empty",
            classes="empty",
        )
        with Horizontal(classes="bar"):
            yield Input(
                placeholder="Name (enter on a row to edit it)",
                id="teacher-name-input",
                compact=True,
            )
            yield Button("Add", id="teacher-add", classes="primary", compact=True)
            yield Button("Rename", id="teacher-update", compact=True)
            yield Button("Delete", id="teacher-delete", classes="danger", compact=True)

    def on_mount(self) -> None:
        table = self.query_one("#teachers-table", DataTable)
        table.add_columns("ID", "NAME", "DEMOS", "CREATED")
        self.safe_refresh()

    def safe_refresh(self) -> None:
        try:
            self.refresh_data()
        except Exception:
            pass

    def refresh_data(self) -> None:
        db = get_db()
        p = _palette(self.app)
        demo_counts: dict[int, int] = {}
        for d in db.get_demonstrations():
            tid = d.get("teacher_id")
            if tid is not None:
                demo_counts[tid] = demo_counts.get(tid, 0) + 1

        rows = [
            (
                str(t["id"]),
                (
                    Text.assemble((str(t["id"]), p["dim"])),
                    t["name"],
                    _num(demo_counts.get(t["id"], 0)),
                    _fmt_dt(t.get("created_at", "")),
                ),
            )
            for t in db.get_teachers()
        ]
        table = self.query_one("#teachers-table", DataTable)
        _sync_rows(table, rows)
        table.display = bool(rows)
        self.query_one("#teachers-empty").display = not rows

    @on(DataTable.RowSelected, "#teachers-table")
    def _edit_row(self, event: DataTable.RowSelected) -> None:
        name = str(event.data_table.get_row(event.row_key)[1])
        field = self.query_one("#teacher-name-input", Input)
        field.value = name
        field.focus()

    @on(Button.Pressed, "#teacher-add")
    def _add_teacher(self, event: Button.Pressed) -> None:
        name = self.query_one("#teacher-name-input", Input).value.strip()
        if not name:
            self.notify("Type the teacher's name first.", markup=False)
            return
        db = get_db()
        if db.get_teacher_by_name(name) is not None:
            self.notify(f'Teacher "{name}" already exists.', markup=False)
            return
        db.add_teacher(name)
        self.query_one("#teacher-name-input", Input).value = ""
        self.refresh_data()

    @on(Button.Pressed, "#teacher-update")
    def _update_teacher(self, event: Button.Pressed) -> None:
        teacher_id = _selected_id(self.query_one("#teachers-table", DataTable))
        name = self.query_one("#teacher-name-input", Input).value.strip()
        if teacher_id is None or not name:
            self.notify(
                "Put the cursor on a teacher and type the new name.", markup=False
            )
            return
        get_db().update_teacher(teacher_id, name)
        self.query_one("#teacher-name-input", Input).value = ""
        self.refresh_data()

    @on(Button.Pressed, "#teacher-delete")
    def _delete_teacher(self, event: Button.Pressed) -> None:
        table = self.query_one("#teachers-table", DataTable)
        teacher_id = _selected_id(table)
        if teacher_id is None:
            return
        try:
            name = str(table.get_row_at(table.cursor_row)[1])
        except Exception:
            name = f"#{teacher_id}"

        def _on_confirm(confirmed: bool) -> None:
            if confirmed:
                get_db().delete_teacher(teacher_id)
                self.query_one("#teacher-name-input", Input).value = ""
                self.refresh_data()

        self.app.push_screen(
            _ConfirmScreen(
                f'Delete teacher "{name}"?\nAll linked demonstrations will lose their teacher reference.',
                verb="Delete",
            ),
            _on_confirm,
        )


# ── Tasks pane ────────────────────────────────────────────────────────────────


class _TasksPane(Vertical):
    def __init__(self) -> None:
        super().__init__()
        self._page = 0

    def compose(self) -> ComposeResult:
        with Horizontal(classes="bar top", id="tasks-pagination"):
            yield Static("", classes="spacer")
            yield Static("", id="tasks-page-label", classes="hint")
            yield Button("Prev", id="tasks-prev", compact=True)
            yield Button("Next", id="tasks-next", compact=True)
        yield _Table(id="tasks-table")
        yield Static(
            "No tasks yet. Add one below, or pick “Add new task” in  rd record.",
            id="tasks-empty",
            classes="empty",
        )
        with Horizontal(classes="bar"):
            yield Input(
                placeholder="Name, e.g. PickUpApple", id="task-name-input", compact=True
            )
            yield Input(
                placeholder="Instruction (enter on a row to edit it)",
                id="task-instruction-input",
                compact=True,
            )
            yield Button("Add", id="task-add", classes="primary", compact=True)
            yield Button("Update", id="task-update", compact=True)
            yield Button("Delete", id="task-delete", classes="danger", compact=True)

    def on_mount(self) -> None:
        table = self.query_one("#tasks-table", DataTable)
        table.add_columns("ID", "NAME", "INSTRUCTION", "DEMOS", "CREATED")
        self.safe_refresh()

    def safe_refresh(self) -> None:
        try:
            self.refresh_data()
        except Exception:
            pass

    def refresh_data(self, keep_view: bool = True) -> None:
        db = get_db()
        p = _palette(self.app)
        demo_counts: dict[int, int] = {}
        for d in db.get_demonstrations():
            tid = d.get("task_id")
            if tid is not None:
                demo_counts[tid] = demo_counts.get(tid, 0) + 1

        all_tasks = sorted(
            db.get_tasks(),
            key=lambda t: t.get("created_at", ""),
            reverse=True,
        )
        total = len(all_tasks)
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
        self._page = min(self._page, total_pages - 1)

        page_tasks = all_tasks[self._page * _PAGE_SIZE : (self._page + 1) * _PAGE_SIZE]
        rows = [
            (
                str(t["id"]),
                (
                    Text.assemble((str(t["id"]), p["dim"])),
                    t["name"],
                    t.get("instruction", ""),
                    _num(demo_counts.get(t["id"], 0)),
                    _fmt_dt(t.get("created_at", "")),
                ),
            )
            for t in page_tasks
        ]
        table = self.query_one("#tasks-table", DataTable)
        _sync_rows(table, rows, keep_view)
        table.display = bool(rows)
        self.query_one("#tasks-empty").display = not rows

        show_pagination = total_pages > 1
        self.query_one("#tasks-pagination").display = show_pagination
        if show_pagination:
            self.query_one("#tasks-page-label", Static).update(
                f"{total} tasks  ·  page {self._page + 1}/{total_pages}"
            )

    @on(DataTable.RowSelected, "#tasks-table")
    def _edit_row(self, event: DataTable.RowSelected) -> None:
        row = event.data_table.get_row(event.row_key)
        self.query_one("#task-name-input", Input).value = str(row[1])
        self.query_one("#task-instruction-input", Input).value = str(row[2])
        self.query_one("#task-instruction-input", Input).focus()

    @on(Button.Pressed, "#tasks-prev")
    def _prev_page(self, event: Button.Pressed) -> None:
        if self._page > 0:
            self._page -= 1
            self.refresh_data(keep_view=False)

    @on(Button.Pressed, "#tasks-next")
    def _next_page(self, event: Button.Pressed) -> None:
        db = get_db()
        total = len(db.get_tasks())
        total_pages = max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE)
        if self._page < total_pages - 1:
            self._page += 1
            self.refresh_data(keep_view=False)

    @on(Button.Pressed, "#task-add")
    def _add_task(self, event: Button.Pressed) -> None:
        name = self.query_one("#task-name-input", Input).value.strip()
        instruction = self.query_one("#task-instruction-input", Input).value.strip()
        if not name or not instruction:
            self.notify("A task needs a name and an instruction.", markup=False)
            return
        err = validate_task_name(name)
        if err:
            self.notify(err, severity="error", markup=False)
            return
        db = get_db()
        if db.get_task_by_name(name) is not None:
            self.notify(f'Task "{name}" already exists.', markup=False)
            return
        db.add_task(name, instruction)
        self.query_one("#task-name-input", Input).value = ""
        self.query_one("#task-instruction-input", Input).value = ""
        self.refresh_data()

    @on(Button.Pressed, "#task-update")
    def _update_task(self, event: Button.Pressed) -> None:
        task_id = _selected_id(self.query_one("#tasks-table", DataTable))
        name = self.query_one("#task-name-input", Input).value.strip()
        instruction = self.query_one("#task-instruction-input", Input).value.strip()
        if task_id is None or not name or not instruction:
            self.notify(
                "Put the cursor on a task (enter copies it into the form), "
                "then edit the name and instruction.",
                markup=False,
            )
            return
        err = validate_task_name(name)
        if err:
            self.notify(err, severity="error", markup=False)
            return
        get_db().update_task(task_id, name, instruction)
        self.query_one("#task-name-input", Input).value = ""
        self.query_one("#task-instruction-input", Input).value = ""
        self.refresh_data()

    @on(Button.Pressed, "#task-delete")
    def _delete_task(self, event: Button.Pressed) -> None:
        table = self.query_one("#tasks-table", DataTable)
        task_id = _selected_id(table)
        if task_id is None:
            return
        try:
            name = str(table.get_row_at(table.cursor_row)[1])
        except Exception:
            name = f"#{task_id}"

        def _on_confirm(confirmed: bool) -> None:
            if confirmed:
                get_db().delete_task(task_id)
                self.query_one("#task-name-input", Input).value = ""
                self.query_one("#task-instruction-input", Input).value = ""
                self.refresh_data()

        self.app.push_screen(
            _ConfirmScreen(
                f'Delete task "{name}"?\nAll linked demonstrations will lose their task reference.',
                verb="Delete",
            ),
            _on_confirm,
        )

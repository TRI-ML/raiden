# Console

The `rd console` command opens an interactive terminal UI (TUI) for managing
demonstration metadata — reviewing recordings, marking them as success or
failure, and managing tasks and teachers.

```bash
rd console
```

<video controls loop autoplay muted style="width:100%; padding-top:20px">
  <source src="../../assets/console.mp4" type="video/mp4">
</video>

## Workflow

During recording you mark each episode directly from the teaching hardware
(see [Marking demonstrations](recording.md#marking-demonstrations)).
The console is only needed when you want to correct a mistake — for example,
if you forgot to mark an episode or marked it incorrectly.

Only demonstrations marked as **success** are included when you run
`rd convert`. Pending and failure episodes are skipped automatically.

## Tabs

Switch tabs with `1`–`4` (or click them). The header line shows the number of
demonstrations, the database directory and the S3 bucket the console is using.

### Dashboard

Live counts across all demonstrations:

- **Total** — total number of recorded episodes
- **Pending** — not yet marked
- **Success** — marked as successful
- **Failure** — marked as failed
- **Converted** — already converted to dataset format
- **On S3** — uploaded to (or imported from) S3

Pending, success and failure also show their share of the total. Below, the
same counts per task and per teacher, with a bar of the success / failure /
pending split and the success rate.

### Demonstrations

A paginated table of all recorded episodes, sorted newest-first, with a task
filter and a status filter above it. Each row shows:

| Column | Description |
|---|---|
| ID | Database record ID |
| Task | Task name |
| Teacher | Teacher name |
| Control | Teleop input method used to record the episode (`leader`, `spacemouse`, `vr`, …; `?` if unknown) |
| Status | `PENDING`, `SUCCESS` or `FAILURE` badge |
| Converted | `✓` once the episode has been converted |
| Created | Timestamp when the record was created |
| Path | Raw recording directory (the S3 path for demonstrations that live only on S3) |

Move with ↑ / ↓ (PgUp / PgDn, Home / End), then press a key or click the
button with the same key on it:

| Key | Button | Action |
|---|---|---|
| `y` | Success | Set status to `success` |
| `n` | Failure | Set status to `failure` |
| `d` | Delete | Remove the DB entry after a confirmation (raw files are not deleted) |
| `space` | | Select or unselect the row (the cursor then moves on) |
| `a` | Select page | Select every row on the page |
| `esc` | Clear | Clear the selection |
| `[` / `]` | Prev / Next | Previous / next page |
| | Reassign to … Apply | Move the rows to another teacher and/or task |

Actions apply to the selected rows, or to the cursor row when nothing is
selected; after a single-row mark the cursor moves to the next row, so a run
of episodes can be relabelled with `y` / `n` alone. Changing a filter or the
page clears the selection, so an action never reaches rows you cannot see.

The console follows the database while it is open (for example while
`rd record` runs next to it): new recordings and relabels appear within about
2 s, and the cursor and scroll position stay where they were.

### Teachers

Add, rename, or delete teacher records. Each teacher has a name and a count of
linked demonstrations. Press `enter` on a row (or click it) to copy its name
into the form, then edit it and press **Rename**.

### Tasks

A task defines what the robot should do during a demonstration. Each task has a
**name** (a short identifier) and a **language instruction** (a natural language
description shown to the operator during recording, e.g. `"Pick up the purrito"`).

Add, edit, or delete task definitions from this tab. Press `enter` on a row (or
click it) to copy it into the form, edit it and press **Update**.

When you run `rd record`, you will be prompted to select a task. The selected
task name and instruction go into every recording's `metadata.json`; `rd convert` makes the
instruction the episode's LeRobot task.

## Sync from S3

Press `S` to scan S3 for demonstrations and reconcile them with the local
database. For each recording found under `<base>/raw` (see the
[upload layout](recording.md#uploading-to-s3)):

- if it matches a local demonstration that has not yet been linked, that row is
  tagged with its S3 location (it then counts toward **On S3**);
- if it is not in the database at all — for example, recorded on another
  machine — it is imported as a new S3-only row, reading the task, teacher,
  status, and control method from the recording's `metadata.json`.

The sync is idempotent: running it again imports nothing new. Set the bucket
first via `RAIDEN_S3_BUCKET` (a bare bucket or an `s3://bucket/base` URI).

## Key bindings

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Dashboard / Demonstrations / Teachers / Tasks |
| `y` `n` `d` `space` `a` `esc` `[` `]` | Demonstrations tab (see above) |
| `S` | Sync from S3 (discover and import remote demonstrations) |
| `r` | Refresh now (the console also refreshes on its own when the DB changes) |
| `s` | Settings (DB path, record counts, S3 location) |
| `t` | Switch between the light and dark theme |
| `?` | Help screen (`esc` closes it, as it does the other dialogs) |
| `q` | Quit |

The footer lists the keys that work where the focus is.

## Theme

The console uses the project's palette in a light and a dark variant. It picks
the light one when the terminal reports a light background (`COLORFGBG`, set by
e.g. iTerm2 and Konsole) and the dark one otherwise; `t` switches between them
and `ctrl+p` → *Change theme* offers every Textual theme. To fix the choice,
set `RAIDEN_CONSOLE_THEME` to `light`, `dark` or a Textual theme name:

```bash
RAIDEN_CONSOLE_THEME=light rd console
```

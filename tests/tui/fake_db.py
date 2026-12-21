"""A fake Raiden metadata database for console tests and screenshots.

Writes the pysonDB collection files ``RaidenDB`` reads (one JSON file per
collection) into a directory of your choice, so the console can be driven
without touching ``~/.config/raiden``::

    python tests/tui/fake_db.py /tmp/fake-raiden-db --demos 300

The rows are deterministic for a given seed. Paths point at a station layout
that does not exist on the machine running the tests, and the ``s3://`` paths
use a reserved ``.invalid`` bucket name; tests still stub
``raiden.s3_sync.sync_demo_metadata`` so no edit can reach the network.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

TASKS = [
    (
        "BuildSprinkler",
        "Assemble the sprinkler: screw the spring assembly onto the base",
    ),
    ("HangMugs", "Hang the mugs on the mug tree"),
    ("SortUtensils", "Sort the utensils into the tray compartments"),
    ("MakeCoffee", "Put the pod in the coffee machine and close the lid"),
    ("ToastBread", "Put the bread slices in the toaster"),
    ("SweepBeans", "Sweep the beans onto the dustpan"),
]
TEACHERS = ["alex", "blake", "casey", "drew"]
STATIONS = ["taro", "russet", "yukon"]
CONTROLS = ["leader"] * 8 + ["spacemouse", "vr"]

# Same field set as RaidenDB.add_demonstration (pysonDB checks it on add).
_DEMO_FIELDS = (
    "status",
    "converted",
    "raw_data_path",
    "converted_data_path",
    "s3_data_path",
    "teacher_id",
    "task_id",
    "camera_config_id",
    "calibration_result_id",
    "control",
    "created_at",
    "updated_at",
)


def _ids(rng: random.Random, n: int) -> list[int]:
    # pysonDB ids are the first 18 digits of a uuid4 int.
    return [rng.randrange(10**17, 10**18) for _ in range(n)]


def make_fake_db(
    db_dir: Path,
    n_demos: int = 300,
    seed: int = 0,
    start: datetime = datetime(2026, 11, 16, 9, 0),
) -> dict[str, list[dict]]:
    """Write a fake DB under *db_dir* and return the rows by collection."""
    rng = random.Random(seed)
    db_dir = Path(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)

    t0 = start - timedelta(days=30)
    teachers = [
        {"name": name, "created_at": (t0 + timedelta(hours=i)).isoformat(), "id": i_d}
        for i, (name, i_d) in enumerate(zip(TEACHERS, _ids(rng, len(TEACHERS))))
    ]
    tasks = [
        {
            "name": name,
            "instruction": instruction,
            "created_at": (t0 + timedelta(days=i)).isoformat(),
            "id": i_d,
        }
        for i, ((name, instruction), i_d) in enumerate(
            zip(TASKS, _ids(rng, len(TASKS)))
        )
    ]

    demos = []
    when = start
    for i, demo_id in enumerate(_ids(rng, n_demos)):
        # Sessions of ~25 takes a few minutes apart, a working day apart.
        when += timedelta(minutes=rng.randint(2, 6))
        if i and i % 25 == 0:
            when += timedelta(hours=rng.randint(16, 40))
        task = tasks[(i // 25) % len(tasks)]
        teacher = rng.choice(teachers)
        station = STATIONS[(i // 25) % len(STATIONS)]
        stamp = when.strftime("%Y%m%d_%H%M%S")
        recent = i >= n_demos - 12
        status = (
            "pending"
            if recent and rng.random() < 0.7
            else rng.choices(["success", "failure", "pending"], [78, 18, 4])[0]
        )
        converted = status == "success" and not recent and rng.random() < 0.6
        rel = f"{task['name']}/{station}_{stamp}"
        demos.append(
            {
                "status": status,
                "converted": converted,
                "raw_data_path": f"/home/raiden/data/raw/{rel}",
                "converted_data_path": (
                    f"/home/raiden/data/processed/{rel}" if converted else None
                ),
                "s3_data_path": (
                    None
                    if recent
                    else f"s3://raiden-fake.invalid/demonstrations/raw/{rel}"
                ),
                "teacher_id": teacher["id"],
                "task_id": task["id"],
                "camera_config_id": 1,
                "calibration_result_id": 1,
                "control": rng.choice(CONTROLS),
                "created_at": when.isoformat(),
                "updated_at": when.isoformat(),
                "id": demo_id,
            }
        )
    assert all(set(d) == {*_DEMO_FIELDS, "id"} for d in demos)

    rows = {
        "demonstrations": demos,
        "teachers": teachers,
        "tasks": tasks,
        "calibration_results": [],
        "camera_configs": [],
    }
    for name, data in rows.items():
        (db_dir / f"{name}.json").write_text(json.dumps({"data": data}, indent=3))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db_dir", type=Path)
    parser.add_argument("--demos", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = make_fake_db(args.db_dir, n_demos=args.demos, seed=args.seed)
    print(
        f"{args.db_dir}: {len(rows['demonstrations'])} demonstrations, "
        f"{len(rows['tasks'])} tasks, {len(rows['teachers'])} teachers"
    )


if __name__ == "__main__":
    main()

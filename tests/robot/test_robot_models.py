"""raiden.robot_models: every model file resolves by name, inside the installed packages."""

from pathlib import Path

import pytest

from raiden import robot_models


@pytest.mark.parametrize(
    "kind, part",
    [(kind, part) for kind, parts in robot_models.PARTS.items() for part in parts],
)
def test_every_part_ships_inside_the_package(kind, part):
    path = robot_models.path(kind, part)
    assert path.is_file(), path
    assert path.resolve().is_relative_to(robot_models.MODELS_DIR)
    assert path.stat().st_size > 0


def test_an_unknown_part_names_the_known_ones():
    with pytest.raises(KeyError, match="board/left"):
        robot_models.path("board", "middle")


def test_the_arm_and_gripper_come_from_i2rt():
    import i2rt

    i2rt_dir = Path(i2rt.__file__).resolve().parent
    for file in (
        robot_models.arm_xml(),
        robot_models.arm_urdf(),
        robot_models.gripper_xml(),
    ):
        assert Path(file).is_file(), file
        assert Path(file).resolve().is_relative_to(i2rt_dir)
    assert Path(robot_models.arm_urdf()).name == "yam.urdf"
    assert any(Path(robot_models.arm_mesh_dir()).glob("*.stl"))


def test_the_default_gripper_is_finray():
    assert robot_models.DEFAULT_GRIPPER == "finray"
    assert set(robot_models.GRIPPERS) == {"finray", "linear_4310"}
    for name, spec in robot_models.GRIPPERS.items():
        assert spec.name == name
        assert spec.jaws is None or spec.jaws in robot_models.PARTS

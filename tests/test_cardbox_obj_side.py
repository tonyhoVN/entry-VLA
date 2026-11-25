"""filter_sides of the RoboTwin place_cup_cardbox task (task-config obj_side), loaded without RoboTwin / SAPIEN:
the function is pulled out of the task file's syntax tree, so the test is offline and needs only numpy."""

import ast
import os

import pytest

TASK = os.path.join(os.path.dirname(__file__), "..", "src", "entry_vla", "sim", "robotwin", "tasks",
                    "place_cup_cardbox.py")


def _filter_sides():
    tree = ast.parse(open(TASK).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "filter_sides")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), TASK, "exec"), ns)
    return ns["filter_sides"]


STOCK = [[0.2, 0.3], [-0.3, -0.2]]          # OBJ_XLIM: right, left


def test_obj_side_none_keeps_both():
    assert _filter_sides()(STOCK, None) == STOCK


def test_obj_side_left_and_right():
    f = _filter_sides()
    assert f(STOCK, "left") == [[-0.3, -0.2]]
    assert f(STOCK, "right") == [[0.2, 0.3]]


def test_obj_side_missing_side_raises():
    with pytest.raises(RuntimeError):
        _filter_sides()([[0.2, 0.3]], "left")

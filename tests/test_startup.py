"""Exercise the portable entry point against the real UI parser, without Qt."""
import argparse
import ast
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def launch(source, flags):
    ui = ast.parse((ROOT / "voxdesk/ui.py").read_text(encoding="utf-8"))
    run = next(n for n in ui.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    parse = next(i for i, n in enumerate(run.body) if ast.unparse(n).startswith("opts = parser.parse_args"))
    run.body = run.body[:parse + 1] + [ast.Return(value=ast.Name(id="opts", ctx=ast.Load()))]
    scope = {"argparse": argparse, "Path": Path}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[run], type_ignores=[])), "ui.py", "exec"), scope)

    class Lock:
        def __init__(self, path): pass
        def tryLock(self, timeout): return True
        def unlock(self): pass

    entry = ROOT / "scripts/run.py"
    modules = {"voxdesk.ui": SimpleNamespace(run=scope["run"]), "PySide6.QtCore": SimpleNamespace(QLockFile=Lock)}
    with tempfile.TemporaryDirectory() as data, patch.dict(sys.modules, modules), \
        patch.object(sys, "argv", [str(entry), *flags]), patch.object(sys, "path", sys.path.copy()), \
        patch.dict(os.environ, VOXDESK_DATA_DIR=data):
        context = {"__file__": str(entry), "__name__": "test_startup"}
        exec(compile(source, str(entry), "exec"), context)
        return context["main"]()


class StartupTests(unittest.TestCase):
    def test_normal_launch(self):
        result = launch((ROOT / "scripts/run.py").read_bytes(), [])
        self.assertFalse(result.tray)
        self.assertEqual(result.models, ROOT / "models")

    def test_tray_launch(self):
        self.assertTrue(launch((ROOT / "scripts/run.py").read_bytes(), ["--tray"]).tray)


if __name__ == "__main__":
    with ZipFile(ROOT / "dist-release/VoxDesk-1.0.0-Windows-x64-Portable.zip") as payload:
        old = payload.read("VoxDesk/app/run.py")
    out = io.StringIO()
    try:
        with contextlib.redirect_stderr(out):
            launch(old, [])
    except SystemExit as exc:
        assert exc.code == 2 and "unrecognized arguments:" in out.getvalue()
        print("Original portable startup failure reproduced (exit 2).")
    else:
        raise AssertionError("Original failure was not reproduced")
    with ZipFile(ROOT / "hotfix/VoxDesk-1.0.0-startup-hotfix.zip") as payload:
        assert payload.testzip() is None
        assert launch(payload.read("app/run.py"), []).tray is False
    unittest.main()

"""Exercise portable ownership rules without deleting files or requiring Windows."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_uninstaller_rejects_unsafe_manifest_paths_and_unrecognized_caches(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("native C compiler unavailable")
    fixture = tmp_path / "contract.c"
    fixture.write_text(r'''
#include <assert.h>
#include "uninstall_policy.h"
int main(void) {
    wchar_t good[] = L"runtime/Lib/site-packages/PySide6/file.dll";
    assert(manifest_relative(good));
    assert(!wcscmp(good,L"runtime\\Lib\\site-packages\\PySide6\\file.dll"));
    const wchar_t *bad[] = {L"", L"/tmp/test", L"C:/Windows", L"app/../private",
        L"app/./private", L"app/a//b", L"app/f:stream", L"app/file ",
        L"app/subdir./f", L"app/a*"};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        wchar_t buf[260];
        wcscpy(buf,bad[i]);
        assert(!manifest_relative(buf));
    }
    wchar_t out[260];
    assert(bytecode_source(L"app\\voxdesk\\__pycache__\\ui.cpython-314.pyc", out, 260));
    assert(!wcscmp(out, L"app\\voxdesk\\ui.py"));
    assert(bytecode_source(L"app\\voxdesk\\__pycache__\\ui.cpython-314.opt-1.pyc", out, 260));
    assert(!bytecode_source(L"app\\voxdesk\\__pycache__\\ui.cpython-312.pyc",out,260));
    assert(!bytecode_source(L"app\\voxdesk\\cache\\ui.cpython-314.pyc",out,260));
    assert(!bytecode_source(L"app\\voxdesk\\__pycache__\\take.wav",out,260));
    assert(!bytecode_source(L"app\\voxdesk\\__pycache__\\ui.cpython-314.pyc",out,5));
    return 0;
}
''', encoding="ascii")
    executable = tmp_path / "contract"
    subprocess.run([cc, "-Wall", "-Wextra", "-Werror", "-I", str(ROOT/"scripts"),
                    str(fixture), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)

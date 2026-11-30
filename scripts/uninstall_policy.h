/* Shared by the Windows remover and the portable ownership tests. */
#ifndef VOXDESK_UNINSTALL_POLICY_H
#define VOXDESK_UNINSTALL_POLICY_H
#include <wchar.h>

static int manifest_relative(wchar_t *path) {
    const wchar_t *part = path;
    for (wchar_t *p = path;; ++p) {
        if (*p && *p != L'/' && *p != L'\\') {
            if (*p < 32 || wcschr(L":*?\"<>|", *p)) return 0;
            continue;
        }
        if (p == part || p[-1] == L'.' || p[-1] == L' ') return 0;
        if (!*p) return 1;
        *p = L'\\';
        part = p + 1;
    }
}

/* Generated Python cache is owned only when its exact .py source is listed. */
static int bytecode_source(const wchar_t *path, wchar_t *source, size_t cap) {
    const wchar_t *file = wcsrchr(path, L'\\');
    if (!file) return 0;
    const wchar_t *c = L"\\__pycache__";
    size_t clen = wcslen(c);
    if ((size_t)(file - path) < clen || wcsncmp(file - clen, c, clen)) return 0;
    const wchar_t *tag = wcsstr(++file, L".cpython-314");
    if (!tag || (wcscmp(tag, L".cpython-314.pyc") &&
                 wcscmp(tag, L".cpython-314.opt-1.pyc") &&
                 wcscmp(tag, L".cpython-314.opt-2.pyc"))) return 0;
    size_t dir = (size_t)((file - 1 - clen) - path), stem = (size_t)(tag - file);
    if (!stem || dir + stem + 5 > cap) return 0;
    wmemcpy(source, path, dir + 1);
    wmemcpy(source + dir + 1, file, stem);
    wcscpy(source + dir + 1 + stem, L".py");
    return 1;
}
#endif

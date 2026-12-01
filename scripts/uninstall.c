// Native Windows x64 portable uninstaller. No shell commands or elevation.
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <tlhelp32.h>
#include <stdlib.h>
#include <wchar.h>
#include "uninstall_policy.h"

#define CAP MAX_PATH
#define MAX_MANIFEST (2 * 1024 * 1024)
#define MAX_ENTRIES 20000
static const wchar_t title[] = L"VoxDesk 삭제";
static wchar_t *owned[MAX_ENTRIES];
static size_t owned_count;
static wchar_t root[CAP], data[CAP], launcher[CAP];
static wchar_t summary[1024];
static int cancelled;

static int join(wchar_t *result, const wchar_t *base, const wchar_t *name) {
    if (wcslen(base) + wcslen(name) + 2 >= CAP) return 0;
    wcscpy(result, base); wcscat(result, L"\\"); wcscat(result, name);
    return 1;
}
static int error(const wchar_t *message) {
    MessageBoxW(NULL, message, title, MB_OK | MB_ICONWARNING);
    return 1;
}
static int same(const wchar_t *a, const wchar_t *b) {
    return CompareStringOrdinal(a, -1, b, -1, TRUE) == CSTR_EQUAL;
}
static int cmp(const void *a, const void *b) {
    return CompareStringOrdinal(*(wchar_t *const *)a, -1, *(wchar_t *const *)b,
                                -1, TRUE) - CSTR_EQUAL;
}
static int listed(const wchar_t *path) {
    return bsearch(&path, owned, owned_count, sizeof owned[0], cmp) != NULL;
}
static int ordinary(DWORD attr) {
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_REPARSE_POINT);
}
static int check_ancestors(const wchar_t *path) {
    if (wcslen(path) <= 3 || path[1] != L':' || path[2] != L'\\') return 0;
    wchar_t copy[CAP]; wcscpy(copy, path);
    wchar_t drive[] = {copy[0], L':', L'\\', 0};
    if (GetDriveTypeW(drive) != DRIVE_FIXED) return 0;
    for (wchar_t *p = copy + 3;; ++p) {
        if (*p && *p != L'\\') continue;
        wchar_t saved = *p; *p = 0;
        if (!ordinary(GetFileAttributesW(copy))) return 0;
        *p = saved;
        if (!saved) return 1;
    }
}
static int read_ownership(void) {
    wchar_t path[CAP];
    if (!join(path, root, L"SHA256SUMS.txt") || !ordinary(GetFileAttributesW(path))) return 0;
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(h, &info) || info.nFileSizeHigh ||
        !info.nFileSizeLow || info.nFileSizeLow > MAX_MANIFEST ||
        !ordinary(info.dwFileAttributes) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        CloseHandle(h); return 0;
    }
    DWORD n = info.nFileSizeLow, got = 0;
    char *bytes = malloc(n);
    BOOL ok = bytes && ReadFile(h, bytes, n, &got, NULL) && got == n;
    CloseHandle(h);
    if (!ok) { free(bytes); return 0; }
    wchar_t *buf = calloc(n + 1, sizeof *buf);
    int chars = buf ? MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, n, buf, n) : 0;
    free(bytes);
    if (!chars || wcslen(buf) != (size_t)chars) return 0;
    for (wchar_t *line = buf; *line;) {
        wchar_t *next = wcschr(line, L'\n');
        if (next) *next++ = 0;
        size_t len = wcslen(line);
        if (len && line[len-1] == L'\r') line[--len] = 0;
        if (len < 67 || line[64] != L' ' || line[65] != L' ' ||
            wcsspn(line, L"0123456789abcdefABCDEF") != 64 ||
            !manifest_relative(line + 66) || owned_count == MAX_ENTRIES) return 0;
        owned[owned_count++] = line + 66;
        if (!next) break;
        line = next;
    }
    qsort(owned, owned_count, sizeof owned[0], cmp);
    return listed(L"VoxDesk.exe") && listed(L"VoxDesk-Uninstall.exe") &&
           listed(L"app\\run.py") && listed(L"runtime\\pythonw.exe");
}
static int dir_owned(const wchar_t *relative) {
    wchar_t path[CAP], mask[CAP], child[CAP];
    if (!join(path, root, relative) || !join(mask, path, L"*")) return 0;
    WIN32_FIND_DATAW item;
    HANDLE h = FindFirstFileW(mask, &item);
    if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_FILE_NOT_FOUND;
    int ok = 1;
    do {
        if (same(item.cFileName, L".") || same(item.cFileName, L"..")) continue;
        if (!ordinary(item.dwFileAttributes) || !join(child, relative, item.cFileName)) { ok = 0; break; }
        if (item.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (!dir_owned(child)) { ok = 0; break; }
        } else if (!listed(child)) {
            wchar_t source[CAP];
            if (!bytecode_source(child, source, CAP) || !listed(source)) { ok = 0; break; }
        }
    } while (FindNextFileW(h, &item));
    if (ok && GetLastError() != ERROR_NO_MORE_FILES) ok = 0;
    FindClose(h);
    return ok;
}
static int running(void) {
    wchar_t python[CAP], pythonw[CAP];
    if (!join(python, root, L"runtime\\python.exe") || !join(pythonw, root, L"runtime\\pythonw.exe")) return 1;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return 1;
    PROCESSENTRY32W e = {0}; e.dwSize = sizeof e;
    if (!Process32FirstW(snap, &e)) { CloseHandle(snap); return 1; }
    int found = 0;
    do {
        if (!same(e.szExeFile,L"VoxDesk.exe") && !same(e.szExeFile,L"python.exe") &&
            !same(e.szExeFile,L"pythonw.exe")) continue;
        HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
        if (!proc) continue;
        wchar_t image[CAP]; DWORD size = CAP;
        if (QueryFullProcessImageNameW(proc, 0, image, &size) &&
            (same(image, launcher) || same(image, python) || same(image, pythonw))) found = 1;
        CloseHandle(proc);
    } while (!found && Process32NextW(snap,&e));
    CloseHandle(snap);
    return found;
}
static void leftover(const wchar_t *name) {
    if (wcslen(summary) + wcslen(name) + 4 < 1024) {
        wcscat(summary, L"\n• "); wcscat(summary, name);
    }
}
static int recycle(const wchar_t *path) {
    wchar_t from[CAP+1] = {0};
    wcscpy(from, path);  // SHFileOperation requires double NUL.
    SHFILEOPSTRUCTW op = {0};
    op.wFunc = FO_DELETE;
    op.pFrom = from;
    op.fFlags = FOF_ALLOWUNDO | FOF_SIMPLEPROGRESS | FOF_NORECURSEREPARSE;
    int status = SHFileOperationW(&op);
    if (op.fAnyOperationsAborted || status == ERROR_CANCELLED) cancelled = 1;
    if (status || cancelled) return 0;
    return GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES;
}
static void remove_bundle_item(const wchar_t *name, int dir) {
    wchar_t path[CAP];
    if (cancelled) return;
    if (!join(path,root,name)) { leftover(name); return; }
    DWORD attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES && (GetLastError()==ERROR_FILE_NOT_FOUND ||
                                            GetLastError()==ERROR_PATH_NOT_FOUND)) return;
    if (!ordinary(attr) || !!(attr & FILE_ATTRIBUTE_DIRECTORY) != dir ||
        (dir ? !dir_owned(name) : !listed(name)) || !recycle(path)) leftover(name);
}

static int data_tree_safe(const wchar_t *path) {
    wchar_t mask[CAP], child[CAP];
    if (!join(mask,path,L"*")) return 0;
    WIN32_FIND_DATAW item;
    HANDLE h = FindFirstFileW(mask,&item);
    if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_FILE_NOT_FOUND;
    int ok = 1;
    do {
        if (same(item.cFileName,L".") || same(item.cFileName,L"..")) continue;
        if (!ordinary(item.dwFileAttributes) || !join(child,path,item.cFileName) ||
            ((item.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !data_tree_safe(child))) { ok=0; break; }
    } while (FindNextFileW(h,&item));
    if (ok && GetLastError()!=ERROR_NO_MORE_FILES) ok=0;
    FindClose(h);
    return ok;
}
static void remove_data_item(const wchar_t *name, int dir) {
    wchar_t path[CAP];
    if (cancelled) return;
    if (!check_ancestors(data) || !join(path,data,name)) { leftover(name); return; }
    DWORD attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES && GetLastError()==ERROR_FILE_NOT_FOUND) return;
    if (!ordinary(attr) || !!(attr & FILE_ATTRIBUTE_DIRECTORY) != dir ||
        (dir && !data_tree_safe(path)) || !recycle(path)) leftover(name);
}
static void remove_startup(void) {
    HKEY key;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,L"Software\\Microsoft\\Windows\\CurrentVersion\\Run",0,
                      KEY_QUERY_VALUE|KEY_SET_VALUE,&key)!=ERROR_SUCCESS) return;
    wchar_t value[CAP+32] = {0};
    DWORD type=0, size=sizeof value - sizeof(wchar_t);
    if (RegQueryValueExW(key,L"VoxDesk",NULL,&type,(BYTE*)value,&size)==ERROR_SUCCESS && type==REG_SZ) {
        wchar_t quoted[CAP+32], plain[CAP+32];
        wsprintfW(quoted,L"\"%s\" --tray",launcher);
        wsprintfW(plain,L"%s --tray",launcher);
        if ((same(quoted,value) || same(plain,value)) && RegDeleteValueW(key,L"VoxDesk")!=ERROR_SUCCESS)
            leftover(L"VoxDesk 자동 시작 설정");
    }
    RegCloseKey(key);
}
int WINAPI wWinMain(HINSTANCE a,HINSTANCE b,PWSTR cmd,int show) {
    (void)a;(void)b;(void)cmd;(void)show;
    DWORD n=GetModuleFileNameW(NULL,root,CAP);
    if (!n || n>=CAP) return error(L"삭제 도구를 짧은 경로의 포터블 폴더에서 실행해 주세요.");
    wchar_t *slash=wcsrchr(root,L'\\');
    if (!slash) return 1;
    *slash=0;
    if (!check_ancestors(root) || !join(launcher,root,L"VoxDesk.exe") || !read_ownership())
        return error(L"삭제할 포터블 패키지를 확인하지 못했어요. 원래 압축을 푼 로컬 폴더에서 실행해 주세요.");
    if (running()) return error(L"VoxDesk가 실행 중이에요. 트레이 아이콘에서 종료한 뒤 다시 실행하세요.");

    wchar_t local[CAP], lock[CAP], secondary[CAP];
    int can_data = SHGetFolderPathW(NULL,CSIDL_LOCAL_APPDATA,NULL,SHGFP_TYPE_CURRENT,local)==S_OK &&
                   join(data,local,L"VoxDesk") && !same(root,data) && check_ancestors(data) &&
                   join(lock,data,L"app.lock") && join(secondary,data,L"VoxDesk.lock");
    int erase_data=0;
    if (can_data) {
        int choice=MessageBoxW(NULL,
            L"모든 포터블 버전이 공유하는 등록 음성, 설정, 다운로드 모델도 지울까요?\n\n"
             "아니요: 앱만 삭제 (권장)\n예: 이 PC의 기본 VoxDesk 사용자 데이터도 삭제\n취소: 아무것도 삭제하지 않음",
            title,MB_YESNOCANCEL|MB_DEFBUTTON2|MB_ICONQUESTION);
        if (choice!=IDYES && choice!=IDNO) return 0;
        erase_data=choice==IDYES;
    }
    wchar_t confirm[CAP+320];
    wsprintfW(confirm,L"다음 폴더 안의 VoxDesk 앱 파일을 삭제할까요?\n%s\n\n%s\n가상 오디오 드라이버와 일반 파일은 건드리지 않아요.",
              root,erase_data?L"등록 음성, 설정, 모델도 삭제합니다.":L"등록 음성, 설정, 모델은 유지합니다.");
    if (MessageBoxW(NULL,confirm,title,MB_YESNO|MB_DEFBUTTON2|MB_ICONWARNING)!=IDYES) return 0;
    if (running()) return error(L"VoxDesk가 실행 중이라 삭제하지 않았어요. 트레이에서 종료하고 다시 실행하세요.");
    if (erase_data && (GetFileAttributesW(lock)!=INVALID_FILE_ATTRIBUTES ||
                       GetFileAttributesW(secondary)!=INVALID_FILE_ATTRIBUTES))
        return error(L"사용자 데이터가 사용 중이거나 앱 잠금이 남아 있어 삭제하지 않았어요. 모든 VoxDesk를 종료하고 다시 시도하세요.");

    remove_bundle_item(L"app",1);
    remove_bundle_item(L"runtime",1);
    remove_bundle_item(L"licenses",1);
    remove_bundle_item(L"Diagnostics.cmd",0);
    remove_bundle_item(L"VoxDesk-VAC-Setup.exe",0);
    remove_bundle_item(L"VoxDesk.exe",0);
    wchar_t residue[CAP];
    if (join(residue,root,L"VoxDesk.exe") && GetFileAttributesW(residue)==INVALID_FILE_ATTRIBUTES)
        remove_startup();
    if (erase_data) {
        remove_data_item(L"profiles",1);
        remove_data_item(L"models",1);
        remove_data_item(L"settings.json",0);
        remove_data_item(L"settings.before-1.0.9.json",0);
    }
    if (cancelled) {
        MessageBoxW(NULL,L"삭제를 중단했어요. 이미 휴지통으로 이동한 항목은 휴지통에서 복원할 수 있어요.",
                    title,MB_OK|MB_ICONINFORMATION);
        return 0;
    }
    if (*summary) {
        wchar_t result[1300];
        wsprintfW(result,L"완료하지 못했거나 확인되지 않은 파일이 있어 다음 항목을 남겼어요.%s\n\n삭제 도구와 안내 파일도 남아 있어요.",summary);
        return error(result);
    }
    MessageBoxW(NULL,L"삭제가 끝났어요. 이 창을 닫은 뒤 필요하면 남은 삭제 도구와 안내 파일을 지워도 돼요.",
                title,MB_OK|MB_ICONINFORMATION);
    return 0;
}

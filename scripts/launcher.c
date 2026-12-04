#ifndef UNICODE
#define UNICODE
#endif
#include <windows.h>
#include <shellapi.h>
#include <wchar.h>

typedef int (__cdecl *PythonMain)(int, wchar_t **);

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR cmd, int show) {
    (void)instance; (void)previous; (void)cmd; (void)show;
    static wchar_t exe[32768], root[32768], runtime[32768], dll[32768],
                   pythonw[32768], entry[32768];
    DWORD length = GetModuleFileNameW(NULL, exe, 32768);
    if (!length || length + 32 >= 32768) return 2;
    wcscpy(root, exe);
    wchar_t *slash = wcsrchr(root, L'\\');
    if (!slash) return 2;
    *slash = L'\0';
    swprintf(runtime, 32768, L"%ls\\runtime", root);
    swprintf(dll, 32768, L"%ls\\python3.dll", runtime);
    swprintf(pythonw, 32768, L"%ls\\pythonw.exe", runtime);
    swprintf(entry, 32768, L"%ls\\app\\run.py", root);

    if (!SetCurrentDirectoryW(root) ||
        !SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) ||
        !AddDllDirectory(runtime)) goto failed;
    HMODULE python = LoadLibraryExW(dll, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                               LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    PythonMain run = python ? (PythonMain)GetProcAddress(python, "Py_Main") : NULL;
    if (!run || GetFileAttributesW(entry) == INVALID_FILE_ATTRIBUTES) goto failed;

    SetEnvironmentVariableW(L"VOXDESK_LAUNCHER", exe);
    SetEnvironmentVariableW(L"ORT_DISABLE_TELEMETRY", L"1");
    SetEnvironmentVariableW(L"QT_PLUGIN_PATH", NULL);
    SetEnvironmentVariableW(L"QT_QPA_PLATFORM_PLUGIN_PATH", NULL);
    SetEnvironmentVariableW(L"QT_QPA_PLATFORM", NULL);

    // Keep the interpreter's program path in the portable runtime. The GUI
    // and its event loop run in this Windows process.
    wchar_t *args[] = {pythonw, entry, NULL, NULL, NULL};
    int argc = 0, count = 2;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return 2;
    int tray = 0, check = 0;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--tray") == 0) tray = 1;
        if (wcscmp(argv[i], L"--self-test") == 0) check = 1;
    }
    LocalFree(argv);
    if (tray) args[count++] = L"--tray";
    if (check) args[count++] = L"--self-test";
    return run(count, args);

failed:
    MessageBoxW(NULL, L"Portable ZIP 전체를 압축 해제한 뒤 VoxDesk.exe를 실행해 주세요.",
                L"VoxDesk 실행 실패", MB_OK | MB_ICONERROR);
    return 3;
}

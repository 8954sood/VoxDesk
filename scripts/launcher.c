#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <shellapi.h>
#include <wchar.h>
#include <wctype.h>

// A portable, non-elevated launcher. Only these switches can affect the child.
int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR cmd, int show) {
    (void) h; (void) p; (void) cmd; (void) show;
    static wchar_t exe[32768], root[32768], py[32768], entry[32768], line[32768];
    DWORD n = GetModuleFileNameW(NULL,exe,32768);
    if (!n || n >= 32767) return 2;
    wcscpy(root,exe);
    wchar_t *slash = wcsrchr(root,L'\\');
    if (!slash || (slash-root)>15000) return 2;
    *slash=L'\0';
    int argc=0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(),&argc);
    int tray=0, check=0;
    for (int i=1; argv && i<argc; ++i) {
        if (wcscmp(argv[i],L"--tray")==0) tray=1;
        if (wcscmp(argv[i],L"--self-test")==0) check=1;
    }
    if(argv) LocalFree(argv);
    wcscpy(py,root); wcscat(py,L"\\runtime\\pythonw.exe");
    wcscpy(entry,root); wcscat(entry,L"\\app\\run.py");
    if (wcslen(py) + wcslen(entry) + 40 >= 32768) return 2;
    wcscpy(line,L"\"");
    wcscat(line,py); wcscat(line,L"\" \""); wcscat(line,entry); wcscat(line,L"\"");
    if(tray) wcscat(line,L" --tray");
    if(check) wcscat(line,L" --self-test");
    SetEnvironmentVariableW(L"VOXDESK_LAUNCHER",exe);
    SetEnvironmentVariableW(L"ORT_DISABLE_TELEMETRY",L"1");
    SetEnvironmentVariableW(L"QT_PLUGIN_PATH",NULL);
    SetEnvironmentVariableW(L"QT_QPA_PLATFORM_PLUGIN_PATH",NULL);
    SetEnvironmentVariableW(L"QT_QPA_PLATFORM",NULL);
    STARTUPINFOW si = {0}; si.cb=sizeof si;
    PROCESS_INFORMATION pi = {0};
    if(!CreateProcessW(py,line,NULL,NULL,FALSE,CREATE_NO_WINDOW,NULL,root,&si,&pi)) {
        MessageBoxW(NULL,L"Portable ZIP 전체를 압축 해제한 뒤 VoxDesk.exe를 실행해 주세요.",L"VoxDesk 실행 실패",MB_OK|MB_ICONERROR);
        return 3;
    }
    CloseHandle(pi.hThread);
    if(check) {
        WaitForSingleObject(pi.hProcess,INFINITE);
        DWORD status=4;
        GetExitCodeProcess(pi.hProcess,&status);
        CloseHandle(pi.hProcess);
        return (int)status;
    }
    CloseHandle(pi.hProcess);
    return 0;
}

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <setupapi.h>
#include <newdev.h>
#include <shellapi.h>
#include <shlobj.h>
#include <sddl.h>
#include <strsafe.h>
#include <wincrypt.h>
#include <wchar.h>
#include <string.h>

// The elevated process accepts only the pinned x64 driver, never a setup command.
static const WCHAR hwid[] = L"VirtualAudioCable_83ed7f0e\0";
static const GUID media = {0x4d36e96c,0xe325,0x11ce,{0xbf,0xc1,0x08,0x00,0x2b,0xe1,0x03,0x18}};
static const struct { const WCHAR *name, *sha; } files[] = {
    {L"vrtaucbl.inf", L"ee5a5daefd917ae2cef34c8cebad515707b3b2edc27abe704e547979565184f1"},
    {L"vrtaucbl.cat", L"a3a8783e1bcbc6dbf9ee58ab9096860f47d403573c420dfe23f0e3dd670b2056"},
    {L"x64\\vrtaucbl.sys", L"e463ddd1379e9ceb7ec0e495f1b14e08805d24df750bc5e9a53cb541f197dbd8"}
};

static DWORD copy_verified(const WCHAR *src, const WCHAR *dest, const WCHAR *hex) {
    BYTE expected[32], actual[32];
    DWORD size = sizeof(expected), hashsize = sizeof(actual), count = 0;
    if (!CryptStringToBinaryW(hex, 0, CRYPT_STRING_HEXRAW, expected, &size, NULL, NULL) || size != 32)
        return ERROR_INVALID_DATA;
    HANDLE in = CreateFileW(src, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (in == INVALID_HANDLE_VALUE) return GetLastError();
    LARGE_INTEGER len;
    DWORD err = ERROR_INVALID_DATA;
    BYTE *buf = NULL;
    if (GetFileType(in) == FILE_TYPE_DISK && GetFileSizeEx(in, &len) && len.QuadPart > 0 && len.QuadPart <= 2*1024*1024) {
        buf = HeapAlloc(GetProcessHeap(), 0, len.LowPart);
        if (!buf) err = ERROR_OUTOFMEMORY;
        else if (ReadFile(in, buf, len.LowPart, &count, NULL) && count == len.LowPart &&
                 CryptHashCertificate2(L"SHA256", 0, NULL, buf, count, actual, &hashsize) &&
                 hashsize == size && !memcmp(actual, expected, size)) {
            HANDLE out = CreateFileW(dest, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
            if (out == INVALID_HANDLE_VALUE) err = GetLastError();
            else {
                DWORD written;
                err = !WriteFile(out, buf, count, &written, NULL) ? GetLastError() :
                      (written == count ? ERROR_SUCCESS : ERROR_WRITE_FAULT);
                CloseHandle(out);
            }
        }
    }
    if (buf) HeapFree(GetProcessHeap(), 0, buf);
    CloseHandle(in);
    return err;
}

static DWORD install_node(const WCHAR *inf) {
    HDEVINFO list = SetupDiGetClassDevsW(&media, NULL, NULL, DIGCF_PRESENT);
    if (list == INVALID_HANDLE_VALUE) return GetLastError();
    SP_DEVINFO_DATA dev = {sizeof(dev)};
    DWORD err = ERROR_SUCCESS;
    for (DWORD i=0; SetupDiEnumDeviceInfo(list, i, &dev); ++i) {
        WCHAR ids[4096] = {0};
        if (!SetupDiGetDeviceRegistryPropertyW(list, &dev, SPDRP_HARDWAREID, NULL,
                (BYTE*)ids, sizeof(ids)-2*sizeof(WCHAR), NULL)) {
            err = GetLastError();
            if (err == ERROR_INVALID_DATA || err == ERROR_FILE_NOT_FOUND) continue;
            goto done;
        }
        for (WCHAR *id=ids; *id; id+=wcslen(id)+1) {
            if (!_wcsicmp(id, hwid) || !_wcsicmp(id, L"ROOT\\VirtualAudioCable_83ed7f0e")) {
                err = ERROR_ALREADY_EXISTS;
                goto done;
            }
        }
    }
    err = GetLastError();
    if (err != ERROR_NO_MORE_ITEMS) goto done;
    // Stage the signed package before creating a device. A deterministic instance
    // ID also prevents two simultaneous installers from registering duplicate nodes.
    if (!SetupCopyOEMInfW(inf, NULL, SPOST_PATH, 0, NULL, 0, NULL, NULL) ||
        !SetupDiCreateDeviceInfoW(list, L"ROOT\\VOXDESK_VACLITE\\0000", &media, NULL, NULL, 0, &dev) ||
        !SetupDiSetDeviceRegistryPropertyW(list, &dev, SPDRP_HARDWAREID, (const BYTE*)hwid, sizeof(hwid)) ||
        !SetupDiCallClassInstaller(DIF_REGISTERDEVICE, list, &dev)) {
        err = GetLastError();
        goto done;
    }
    BOOL reboot = FALSE;
    if (UpdateDriverForPlugAndPlayDevicesW(NULL, hwid, inf, INSTALLFLAG_NONINTERACTIVE, &reboot))
        err = reboot ? ERROR_SUCCESS_REBOOT_REQUIRED : ERROR_SUCCESS;
    else {
        err = GetLastError();
        SetupDiCallClassInstaller(DIF_REMOVE, list, &dev);
    }
done:
    SetupDiDestroyDeviceInfoList(list);
    return err;
}

static DWORD setup(const WCHAR *src) {
    WCHAR base[MAX_PATH], guid[40], stage[MAX_PATH], sub[MAX_PATH], inf[MAX_PATH];
    WCHAR from[MAX_PATH], to[MAX_PATH];
    GUID token;
    if (!src || wcslen(src)<3 || src[1]!=L':' || src[2]!=L'\\') return ERROR_INVALID_PARAMETER;
    if (FAILED(SHGetFolderPathW(NULL, CSIDL_PROGRAM_FILES, NULL, 0, base)) ||
        FAILED(CoCreateGuid(&token)) || !StringFromGUID2(&token, guid, 40) ||
        FAILED(StringCchPrintfW(stage, MAX_PATH, L"%s\\VoxDesk-VAC-%s", base, guid)) ||
        FAILED(StringCchPrintfW(sub, MAX_PATH, L"%s\\x64", stage)) ||
        FAILED(StringCchPrintfW(inf, MAX_PATH, L"%s\\vrtaucbl.inf", stage))) return ERROR_INVALID_NAME;
    PSECURITY_DESCRIPTOR sd = NULL;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            L"O:BAD:P(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)", SDDL_REVISION_1, &sd, NULL)) return GetLastError();
    SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
    DWORD err = CreateDirectoryW(stage, &sa) ? ERROR_SUCCESS : GetLastError();
    LocalFree(sd);
    if (err) return err;
    if (!CreateDirectoryW(sub, NULL)) err = GetLastError();
    for (size_t i=0; !err && i<ARRAYSIZE(files); ++i) {
        if (FAILED(StringCchPrintfW(from, MAX_PATH, L"%s\\%s", src, files[i].name)) ||
            FAILED(StringCchPrintfW(to, MAX_PATH, L"%s\\%s", stage, files[i].name))) err = ERROR_INVALID_NAME;
        else err = copy_verified(from, to, files[i].sha);
    }
    if (!err) err = install_node(inf);
    for (size_t i=0; i<ARRAYSIZE(files); ++i)
        if (SUCCEEDED(StringCchPrintfW(to, MAX_PATH, L"%s\\%s", stage, files[i].name))) DeleteFileW(to);
    RemoveDirectoryW(sub);
    RemoveDirectoryW(stage);
    return err;
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE prev, PWSTR cmd, int show) {
    (void)h; (void)prev; (void)cmd; (void)show;
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    int argc = 0;
    WCHAR **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    DWORD err = argv && argc == 2 ? setup(argv[1]) : ERROR_INVALID_PARAMETER;
    if (argv) LocalFree(argv);
    return (int)err;
}

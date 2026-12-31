@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo ERROR: Visual Studio C++ build tools were not found.
    exit /b 1
)

call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

rem vcvars normally finds the Windows SDK through the registry. Add it by hand
rem if that lookup did not happen (for example on machines with a locked-down registry).
set "SDKROOT=%ProgramFiles(x86)%\Windows Kits\10"
set "SDKVER="
for /f "delims=" %%d in ('dir /b /ad /o-n "%SDKROOT%\Include" 2^>nul') do if not defined SDKVER set "SDKVER=%%d"
if defined SDKVER (
    set "INCLUDE=!INCLUDE!;%SDKROOT%\Include\!SDKVER!\ucrt;%SDKROOT%\Include\!SDKVER!\um;%SDKROOT%\Include\!SDKVER!\shared"
    set "LIB=!LIB!;%SDKROOT%\Lib\!SDKVER!\ucrt\x64;%SDKROOT%\Lib\!SDKVER!\um\x64"
)

cl /nologo /O2 /arch:AVX2 /fp:fast /EHsc /std:c++20 /MT engine.cpp /Fe:engine.exe
if errorlevel 1 exit /b 1
del /q engine.obj 2>nul
echo Built engine.exe

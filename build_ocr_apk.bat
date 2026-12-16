@echo off
chcp 65001 >nul
set "PROJ_DIR=%~dp0"
if "%PROJ_DIR:~-1%"=="\" set "PROJ_DIR=%PROJ_DIR:~0,-1%"
set "JAVA_HOME=C:\Users\xqy\.jdks\jbr-17.0.14"

if exist R:\ subst R: /D >nul
subst R: "%PROJ_DIR%"
pushd R:\
call gradlew.bat :ocrclient:assembleDebug --no-daemon
set "BUILD_ERR=%ERRORLEVEL%"
popd
subst R: /D >nul

echo.
if "%BUILD_ERR%"=="0" (
    echo [SUCCESS] APK generated at:
    echo %PROJ_DIR%\ocrclient\build\outputs\apk\debug\ocrclient-debug.apk
) else (
    echo [FAILED] Build exited with code %BUILD_ERR%
)
pause

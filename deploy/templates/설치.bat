@echo off
rem Silent Talk installer. Needs internet once. Safe to run again (finished parts are skipped).
rem Works in a demo bundle and in a folder downloaded from GitHub (missing parts are downloaded first).
rem Options are passed to deploy\install.py, e.g. --device cpu
chcp 65001 >nul
title Silent Talk 설치
cd /d "%~dp0"

call :findpython
if defined PYEXE goto run

echo.
echo 파이썬 3.11을 찾지 못했습니다. 이 프로그램은 파이썬 3.11로 설치하고 실행합니다.
echo python.org 에서 Python 3.11.9 64-bit 설치 파일 [약 25MB]을 받아 이 사용자 계정에 설치할 수 있습니다.
echo.
where curl.exe >nul 2>&1
if errorlevel 1 goto manual
choice /c YN /n /m "지금 받아서 설치할까요? [Y: 예 / N: 아니오] "
if errorlevel 2 goto manual
call :getpython
if errorlevel 1 goto manual
call :findpython
if not defined PYEXE goto manual

:run
%PYEXE% "%~dp0deploy\install.py" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%

:findpython
set "PYEXE="
py -3.11 -c "import sys" >nul 2>&1 && set "PYEXE=py -3.11"
if defined PYEXE exit /b 0
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1 && set "PYEXE=python"
if defined PYEXE exit /b 0
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set PYEXE="%LocalAppData%\Programs\Python\Python311\python.exe"
exit /b 0

:getpython
set "PYSETUP=%TEMP%\silenttalk-python-3.11.9-amd64.exe"
echo.
echo 받는 중입니다...
curl.exe -L --fail --silent --show-error -o "%PYSETUP%" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
if errorlevel 1 goto getfailed
powershell -NoProfile -Command "if ((Get-FileHash -Algorithm SHA256 -LiteralPath $env:PYSETUP).Hash -ne '5EE42C4EEE1E6B4464BB23722F90B45303F79442DF63083F05322F1785F5FDDE') { exit 1 }"
if errorlevel 1 goto getbad
echo 설치하는 중입니다. 1~2분 걸립니다...
"%PYSETUP%" /passive InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
set "PYRC=%ERRORLEVEL%"
del "%PYSETUP%" >nul 2>&1
if not "%PYRC%"=="0" echo 파이썬 설치가 끝나지 않았습니다. 종료 코드 %PYRC%
exit /b %PYRC%

:getfailed
echo 설치 파일을 받지 못했습니다. 인터넷 연결을 확인하세요.
del "%PYSETUP%" >nul 2>&1
exit /b 1

:getbad
echo 받은 설치 파일이 python.org 원본과 달라 실행하지 않았습니다.
del "%PYSETUP%" >nul 2>&1
exit /b 1

:manual
echo.
echo 파이썬 3.11을 직접 설치하려면:
echo 1) 아래 주소에서 Python 3.11.9 64-bit 설치 파일을 받아 실행하세요.
echo    https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo 2) 설치 첫 화면 아래의 "Add python.exe to PATH"를 체크하고 "Install Now"를 누르세요.
echo 3) 설치가 끝나면 이 창을 닫고 설치.bat을 다시 실행하세요.
echo.
pause
exit /b 1

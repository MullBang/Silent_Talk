@echo off
chcp 65001 >nul
echo 병실도우미 거르기 서버 - 다른 기기(같은 와이파이)에서도 간호사 화면을 열 수 있게 켭니다.
echo 원래 서버가 켜져 있으면 먼저 꺼 주세요. 이 창을 닫으면 꺼집니다.
echo Windows 방화벽이 물으면 "개인 네트워크"만 허용해 주세요.
echo 다른 기기에 줄 화면을 새로 만듭니다 (frontend\dist-relay)...
pushd "%~dp0frontend"
call npm.cmd run build:relay
if errorlevel 1 echo [주의] 화면 빌드에 실패했습니다. 예전에 만든 화면이 있으면 그것을 씁니다.
popd
cd /d "%~dp0server"
py -3.11 -B server.py --lan
pause

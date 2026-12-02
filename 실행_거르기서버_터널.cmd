@echo off
chcp 65001 >nul
echo 병실도우미 거르기 서버 - 터널로 다른 네트워크의 기기에서도 간호사 화면을 열 수 있게 켭니다.
echo 원래 서버가 켜져 있으면 먼저 꺼 주세요. 이 창을 닫으면 서버와 터널이 함께 꺼집니다.
echo cloudflared 가 필요합니다. 설치했거나 cloudflared.exe 를 server 폴더에 두면 자동으로 켭니다.
echo 터널 주소를 아는 사람은 누구나 간호사 화면을 열 수 있습니다. 시연이 끝나면 이 창을 닫아 주세요.
echo 다른 기기에 줄 화면을 새로 만듭니다 (frontend\dist-relay)...
pushd "%~dp0frontend"
call npm.cmd run build:relay
if errorlevel 1 echo [주의] 화면 빌드에 실패했습니다. 예전에 만든 화면이 있으면 그것을 씁니다.
popd
cd /d "%~dp0server"
py -3.11 -B server.py --tunnel
pause

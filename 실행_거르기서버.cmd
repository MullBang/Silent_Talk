@echo off
chcp 65001 >nul
echo 병실도우미 거르기 서버 (거르기 점수 + 화면 중계) - http://127.0.0.1:8000
echo 원래 서버(병실도우미_실행.bat 이 켠 "Silent Talk 서버" 창)가 켜져 있으면 먼저 꺼 주세요. 이 창을 닫으면 꺼집니다.
echo 서버가 준비되면 병실도우미_실행.bat 으로 화면을 여세요 (켜져 있는 이 서버를 그대로 씁니다).
cd /d "%~dp0server"
py -3.11 -B server.py
pause

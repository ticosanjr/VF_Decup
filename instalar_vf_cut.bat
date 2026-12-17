@echo off
setlocal
chcp 65001 >nul
echo vf-cut v6.0.0 - instalador (vf-cut.bat install)
call "%~dp0vf-cut.bat" install %*
exit /b %errorlevel%

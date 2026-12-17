@echo off
setlocal
chcp 65001 >nul
echo vf-cut v6.0.0 - preparar pasta para o MCP (/testarVFDecup)
call "%~dp0vf-cut.bat" prepare %*
exit /b %errorlevel%

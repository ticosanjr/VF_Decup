@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
echo vf-cut v6.0.0 - instalador (vf-cut.bat install)
call "%ROOT%\vf-cut.bat" install %*
if errorlevel 1 exit /b %errorlevel%
echo [install] Verificando torchaudio CUDA e torchaudio.pipelines.MMS_FA...
uv run --project "%ROOT%" --extra align python -m vf_cut.setup_local --check-align
if errorlevel 1 (
    echo ERRO: torchaudio CUDA/MMS_FA ausente ou com indice PyTorch divergente. Rode uv sync --project "%ROOT%" --extra align.
    exit /b 1
)
exit /b 0

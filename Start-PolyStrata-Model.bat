@echo off
setlocal
cd /d "D:\PolyStrata"
title PolyStrata

rem The one launcher: pick a model, pick a context, load. One model at a time (port 8081).

:model
cls
echo.
echo  PolyStrata - pick a model
echo  (one model at a time: they all serve on port 8081; press Ctrl+C to stop the current one)
echo.
echo   1. Qwen3-VL 30B-A3B UD-Q3_K_XL    vision: images and video, encoder on GPU
echo   2. Qwen3.8-Flash-Next IQ2_XS
echo   3. Qwen3.8-Flash-Next IQ2_XS      no uncensored vectors
echo   4. Qwen3.8-Flash-Next Coder IQ1_M
echo   5. Gemma 4 26B-A4B Abliterated UD-Q3_K_M
echo   6. Qwen3.8-Flash-Next IQ2_XS      vision pinned to VRAM (encoder on the GPU)
echo   Q. Quit
echo.
choice /c 123456Q /n /m "Model [1-6, Q]: "
if errorlevel 7 exit /b 0
if errorlevel 6 goto visionpinned
if errorlevel 5 goto gemma
if errorlevel 4 goto coder
if errorlevel 3 goto nounc
if errorlevel 2 goto iq2
goto qwen3vl

:qwen3vl
cls
echo.
echo  Qwen3-VL 30B-A3B UD-Q3_K_XL - pick a context
echo.
echo   1. 122K
echo   2. 256K
echo   3. 512K   YaRN 2x
echo   4. 1M     YaRN 4x
echo   B. Back
echo.
choice /c 1234B /t 15 /d 3 /n /m "Context [1-4, B, Enter=512K in 15s]: "
if errorlevel 5 goto model
if errorlevel 4 (set "CFG=qwen3vl-ud-q3_k_xl-1m") & goto launch
if errorlevel 3 (set "CFG=qwen3vl-ud-q3_k_xl-512k") & goto launch
if errorlevel 2 (set "CFG=qwen3vl-ud-q3_k_xl-256k") & goto launch
(set "CFG=qwen3vl-ud-q3_k_xl-122k") & goto launch

:iq2
cls
echo.
echo  Qwen3.8-Flash-Next IQ2_XS - pick a context
echo.
echo   1. 256K
echo   2. 512K
echo   3. 1M
echo   B. Back
echo.
choice /c 123B /t 15 /d 1 /n /m "Context [1-3, B, Enter=256K in 15s]: "
if errorlevel 4 goto model
if errorlevel 3 (set "CFG=qwen38-iq2_xs-1m") & goto launch
if errorlevel 2 (set "CFG=qwen38-iq2_xs-512k") & goto launch
(set "CFG=qwen38-iq2_xs") & goto launch

:nounc
(set "CFG=qwen38-iq2_xs-no-uncensored") & goto launch

:coder
cls
echo.
echo  Qwen3.8-Flash-Next Coder IQ1_M - pick a context
echo.
echo   1. 256K
echo   2. 512K   YaRN 2x
echo   3. 1M     YaRN 4x
echo   B. Back
echo.
choice /c 123B /t 15 /d 1 /n /m "Context [1-3, B, Enter=256K in 15s]: "
if errorlevel 4 goto model
if errorlevel 3 (set "CFG=qwen38-coder-iq1_m-1m") & goto launch
if errorlevel 2 (set "CFG=qwen38-coder-iq1_m-512k") & goto launch
(set "CFG=qwen38-coder-iq1_m") & goto launch

:gemma
(set "CFG=gemma4-ud-q3_k_m") & goto launch

:visionpinned
cls
echo.
echo  Qwen3.8-Flash-Next IQ2_XS - vision pinned to VRAM - pick a context
echo.
echo   1. 256K
echo   2. 512K
echo   3. 1M
echo   B. Back
echo.
choice /c 123B /t 15 /d 1 /n /m "Context [1-3, B, Enter=256K in 15s]: "
if errorlevel 4 goto model
if errorlevel 3 (set "CFG=qwen38-iq2_xs-1m-vision-gpu") & goto launch
if errorlevel 2 (set "CFG=qwen38-iq2_xs-512k-vision-gpu") & goto launch
(set "CFG=qwen38-iq2_xs-256k-vision-gpu") & goto launch

:launch
title PolyStrata %CFG%
echo.
echo  Starting strata-%CFG% ...
echo.
".venv\Scripts\python.exe" "serve\server.py" --engine strata --config "D:\PolyStrata\strata-%CFG%.json" --port 8081 --open
if errorlevel 1 (
    echo.
    echo  The server exited with an error. See the model's strata-%CFG%.log
    pause
)
goto model

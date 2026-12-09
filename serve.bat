@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

cd /d "%~dp0"

set "EXE=%~dp0target\release\apu_infer.exe"
set "MODELS_DIR=%~dp0models"
set "TOKENIZER=%MODELS_DIR%\tokenizer.json"

if not exist "%EXE%" (
    echo [ERROR] 找不到推理程序: "%EXE%"
    pause
    exit /b 1
)
if not exist "%TOKENIZER%" (
    echo [ERROR] 找不到分词器文件: "%TOKENIZER%"
    pause
    exit /b 1
)

set /a COUNT=0
set "KEYS="
for /f "delims=" %%F in ('dir /b /o:n "%MODELS_DIR%\*.gguf" 2^>nul') do (
    set /a COUNT+=1
    set "NAME_!COUNT!=%%F"
    set "PATH_!COUNT!=%MODELS_DIR%\%%F"
    if !COUNT! leq 9 set "KEYS=!KEYS!!COUNT!"
    for %%A in ("%MODELS_DIR%\%%F") do set "SZ=%%~zA"
    if defined SZ (
        set "MB=!SZ:~0,-6!"
    ) else (
        set "MB=0"
    )
    if "!MB!"=="" set "MB=0"
    set /a "GB100=(!MB! * 100 + 537) / 1074"
    set /a "GB_I=GB100 / 100"
    set /a "GB_F=GB100 %% 100"
    if !GB_F! lss 10 set "GB_F=0!GB_F!"
    set "SIZE_!COUNT!=!GB_I!.!GB_F! GB"
)

if %COUNT% equ 0 (
    echo [ERROR] 在 "%MODELS_DIR%" 下未找到任何 .gguf 模型文件。
    pause
    exit /b 1
)

:select_loop
echo.
echo ============================================================
echo   APU Infer API Server 启动器 (OpenAI / Anthropic 兼容)
echo ============================================================
echo 检测到以下本地模型 [models\]:
for /l %%I in (1,1,%COUNT%) do (
    echo   [%%I] !NAME_%%I!  ^(!SIZE_%%I!^)
)
echo ------------------------------------------------------------

if %COUNT% leq 9 (
    set /a QUIT_IDX=%COUNT%+1
    choice /c !KEYS!Q /n /m "请按键选择要托管的模型编号 [1-%COUNT%] (按 Q 退出): "
    set "PICK=!ERRORLEVEL!"
    if !PICK! equ !QUIT_IDX! exit /b 0
    if !PICK! lss 1 goto select_loop
    if !PICK! gtr %COUNT% goto select_loop
    set "CHOICE=!PICK!"
) else (
    set "CHOICE="
    set /p "CHOICE=请输入模型编号 [1-%COUNT%] (直接回车默认 1，输入 q 退出): "
    if not defined CHOICE set "CHOICE=1"
    if /i "!CHOICE!"=="q" exit /b 0
    if not defined PATH_!CHOICE! (
        echo [提示] 无效编号 "!CHOICE!"，请重新输入。
        goto select_loop
    )
)

set "SELECTED_NAME=!NAME_%CHOICE%!"
set "SELECTED_MODEL=!PATH_%CHOICE%!"
for %%A in ("!SELECTED_MODEL!") do set "MODEL_STEM=%%~nA"
set "ACTIVE_TOKENIZER=%TOKENIZER%"
if exist "%MODELS_DIR%\!MODEL_STEM!.tokenizer.json" set "ACTIVE_TOKENIZER=%MODELS_DIR%\!MODEL_STEM!.tokenizer.json"

echo.
echo 正在启动 API Server: !SELECTED_NAME! ^(!SIZE_%CHOICE%!^) ...
title APU Infer Server - !SELECTED_NAME! (http://127.0.0.1:8080)
"%EXE%" --model "!SELECTED_MODEL!" --tokenizer "!ACTIVE_TOKENIZER!" --apu-offload --prefill-chunk 256 --serve 127.0.0.1:8080 %*

if errorlevel 1 (
    echo.
    echo [ERROR] apu_infer 服务异常退出，错误码 %errorlevel%。
    pause
)
endlocal

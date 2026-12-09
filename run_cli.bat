@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
set "BIN=%ROOT%target\release\apu_infer.exe"

if defined CUDA_PATH if exist "%CUDA_PATH%\bin" set "PATH=%CUDA_PATH%\bin;%PATH%"
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin" set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"

if exist "%BIN%" goto :has_bin
echo [Error] Executable not found: "%BIN%"
echo Please build release first: cargo build --release -p apu_infer
pause
exit /b 1

:has_bin
set "FIRST=%~1"
set "INTERACTIVE_MENU=0"
if not defined FIRST goto :show_menu
if "%FIRST:~0,1%"=="-" goto :passthrough
set "CHOICE=%FIRST%"
goto :dispatch

:passthrough
"%BIN%" %*
exit /b %ERRORLEVEL%

:show_menu
set "INTERACTIVE_MENU=1"
echo ============================================================
echo   APU Infer CLI Launcher
echo ============================================================
echo   [1] Qwen3-30B-A3B 交互式多轮对话 (默认, APU Offload)
echo   [2] Qwen3-30B-A3B + Qwen3-0.6B 投机解码交互式对话
echo   [3] Qwen3-30B-A3B 16K 长上下文 Passkey 压测
echo   [4] Qwen2.5-7B-Instruct 稠密模型交互式对话
echo   [5] Qwen3-30B-A3B 本地 HTTP/SSE 服务 (127.0.0.1:8080)
echo ============================================================
set "CHOICE="
set /p "CHOICE=请选择模式 [1-5, 直接回车默认 1]: "
if not defined CHOICE set "CHOICE=1"

:dispatch
if "%CHOICE%"=="1" goto :mode1
if "%CHOICE%"=="2" goto :mode2
if "%CHOICE%"=="3" goto :mode3
if "%CHOICE%"=="4" goto :mode4
if "%CHOICE%"=="5" goto :mode5

echo [错误] 无效选项: "%CHOICE%" (请输入 1-5 或直接传 CLI 参数如 --help)
if "%INTERACTIVE_MENU%"=="1" pause
exit /b 1

:mode1
echo.
echo [Mode 1] Qwen3-30B-A3B Interactive Chat...
"%BIN%" --model "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf" --tokenizer "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json" --apu-offload -i
goto :done

:mode2
echo.
echo [Mode 2] Qwen3-30B-A3B + Qwen3-0.6B Speculative Interactive Chat...
"%BIN%" --model "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf" --tokenizer "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json" --draft-model "%ROOT%models\drafts\Qwen3-0.6B-Q4_K_M.gguf" --draft-tokens 4 --apu-offload -i
goto :done

:mode3
echo.
echo [Mode 3] Qwen3-30B-A3B 16K Passkey Benchmark...
"%BIN%" --model "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf" --tokenizer "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json" --bench-passkey 16384 --apu-offload --max-tokens 64
goto :done

:mode4
echo.
echo [Mode 4] Qwen2.5-7B-Instruct Interactive Chat...
"%BIN%" --model "%ROOT%models\Qwen2.5-7B-Instruct-Q4_K_M.gguf" --tokenizer "%ROOT%models\tokenizer.json" --apu-offload -i
goto :done

:mode5
echo.
echo [Mode 5] Qwen3-30B-A3B HTTP/SSE Server (http://127.0.0.1:8080)...
"%BIN%" --model "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf" --tokenizer "%ROOT%models\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.tokenizer.json" --apu-offload --serve 127.0.0.1:8080
goto :done

:done
set "RC=%ERRORLEVEL%"
if "%INTERACTIVE_MENU%"=="1" pause
exit /b %RC%

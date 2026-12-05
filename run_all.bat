@echo off
chcp 65001 >nul 2>&1
rem ===========================================================================
rem  run_all.bat  一键跑完 编译 / 硬件探测 / 全量评测 / 出图 / 打包单文件报告
rem
rem  用法:
rem    run_all.bat               全量，重跑所有测试
rem    run_all.bat --reuse       复用 out\report\raw 旧日志，只重画图并打包
rem    run_all.bat --no-hwbench  跳过硬件探测，沿用已有 hwbench.json
rem    run_all.bat --skip-build  跳过 Java 编译，产物已存在时省时间
rem    run_all.bat --open        结束后自动打开生成的 HTML
rem
rem  为什么要有这个脚本:
rem    一次完整评测要按顺序跑 8 个 Java/Python 程序，任何一个用错工作目录或
rem    classpath 都会失败，见 INDEX.md 的「坑」一节。这里把顺序、目录、参数
rem    全部固化，避免手工敲错。
rem
rem  退出码: 0 全通过 / 1 环境缺失 / 2 某一步失败 / 3 报告缺图
rem ===========================================================================

setlocal enabledelayedexpansion

cd /d "%~dp0"
set "ROOT=%CD%"
set "REPORT_DIR=%ROOT%\out\report"

rem Python 子进程的 stdout 编码，必须跟 chcp 65001 对上
set "PYTHONIOENCODING=utf-8"

set "DO_REUSE=0"
set "DO_HWBENCH=1"
set "DO_BUILD=1"
set "DO_OPEN=0"

:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--reuse"      ( set "DO_REUSE=1"   & shift & goto parse )
if /i "%~1"=="--no-hwbench" ( set "DO_HWBENCH=0" & shift & goto parse )
if /i "%~1"=="--skip-build" ( set "DO_BUILD=0"   & shift & goto parse )
if /i "%~1"=="--open"       ( set "DO_OPEN=1"    & shift & goto parse )
if /i "%~1"=="-h"           goto usage
if /i "%~1"=="--help"       goto usage
echo [错误] 不认识的参数: %~1
goto usage

:parsed
echo ===========================================================================
echo  TacticalYuanYuan  一键评测
echo  工作目录 %ROOT%
echo ===========================================================================
echo.

rem ---------------------------------------------------------- 1. 找 Python
set "PY="
if exist "%ROOT%\.venv\Scripts\python.exe" set "PY=%ROOT%\.venv\Scripts\python.exe"
rem 仓库嵌在别的工程里时，虚拟环境常在上一级（.venv / .venv314 之类）
if not defined PY if exist "%ROOT%\..\.venv\Scripts\python.exe" set "PY=%ROOT%\..\.venv\Scripts\python.exe"
if not defined PY if exist "%ROOT%\..\.venv314\Scripts\python.exe" set "PY=%ROOT%\..\.venv314\Scripts\python.exe"
if not defined PY (
    where py >nul 2>&1
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
    where python >nul 2>&1
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [错误] 找不到 Python。请先建虚拟环境:
    echo        python -m venv .venv
    echo        .venv\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)
echo [1/5] Python: %PY%
for /f "delims=" %%v in ('%PY% -c "import sys;print(sys.version.split()[0])" 2^>nul') do set "PYVER=%%v"
echo       版本 !PYVER!

%PY% -c "import matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [错误] 缺少 matplotlib，出图会失败。安装:
    echo        %PY% -m pip install -r requirements.txt
    exit /b 1
)
%PY% -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo [警告] 缺少 torch，留出集评测与 hwbench 会失败。
)

rem ---------------------------------------------------------- 2. 找 Java
echo [2/5] Java 检查
where java >nul 2>&1
if errorlevel 1 (
    if not defined JAVA_HOME (
        echo       [错误] 找不到 Java 17+，评测需要它。
        exit /b 1
    )
    echo       JAVA_HOME=%JAVA_HOME%
) else (
    echo       PATH 上的 java ^(bench\report.py 会优先用 JAVA_HOME 里的真实 JDK^)
)

rem ---------------------------------------------------------- 3. 编译
echo [3/5] 编译 Java 侧
if "%DO_BUILD%"=="0" (
    echo       跳过 ^(--skip-build^)
    goto after_build
)
if not exist "%ROOT%\java\out\classes" (
    echo       out\classes 不存在，必须编译。
)
set "BASH="
if exist "C:\Program Files\Git\bin\bash.exe" set "BASH=C:\Program Files\Git\bin\bash.exe"
if not defined BASH (
    for /f "delims=" %%b in ('where bash 2^>nul') do if not defined BASH set "BASH=%%b"
)
if not defined BASH (
    echo       [错误] 找不到 bash，无法执行 java\build.sh。
    echo              装了 Git for Windows 就有，或加 --skip-build 跳过。
    exit /b 1
)
pushd "%ROOT%\java"
"%BASH%" build.sh
set "BUILD_RC=!errorlevel!"
popd
if not "!BUILD_RC!"=="0" (
    echo       [错误] 编译失败 exit=!BUILD_RC!，中止。
    exit /b 2
)
echo       编译通过

:after_build

rem ---------------------------------------------------------- 4. 硬件探测
echo [4/5] 硬件探测
if "%DO_HWBENCH%"=="0" (
    echo       跳过 ^(--no-hwbench^)
    goto after_hwbench
)
if "%DO_REUSE%"=="1" (
    echo       跳过 ^(--reuse 复用旧 hwbench.json^)
    goto after_hwbench
)
echo       测 CPU / 核显 / 独显 TPS，约 1-3 分钟，核显跑不动会自动记原因
%PY% bench\hwbench.py --threads 1
if errorlevel 1 (
    echo       [警告] hwbench 失败，报告第四节会缺数据，不中止。
)

:after_hwbench

rem ---------------------------------------------------------- 5. 评测与报告
echo [5/5] 全量评测 / 出图 / 打包
if "%DO_REUSE%"=="1" (
    %PY% bench\report.py --reuse
) else (
    %PY% bench\report.py
)
if errorlevel 1 (
    echo [错误] report.py 失败，中止。
    exit /b 2
)

%PY% bench\bundle_report.py
set "BUNDLE_RC=!errorlevel!"
if "!BUNDLE_RC!"=="2" (
    echo [警告] 报告里有图片缺失，见上面输出。
)

echo.
echo ===========================================================================
echo  完成
echo ===========================================================================
if exist "%REPORT_DIR%\REPORT.md" (
    for %%f in ("%REPORT_DIR%\REPORT.md") do echo   Markdown  %%~ff  %%~zf 字节
)
if exist "%REPORT_DIR%\REPORT.html" (
    for %%f in ("%REPORT_DIR%\REPORT.html") do echo   单文件    %%~ff  %%~zf 字节
)
echo   图片      %REPORT_DIR%\fig1_accuracy.png ... fig8_ablation.png
echo.

if "%DO_OPEN%"=="1" (
    if exist "%REPORT_DIR%\REPORT.html" start "" "%REPORT_DIR%\REPORT.html"
)

if "!BUNDLE_RC!"=="2" exit /b 3
exit /b 0

:usage
echo.
echo 用法: run_all.bat [--reuse] [--no-hwbench] [--skip-build] [--open]
echo.
echo   --reuse       复用 out\report\raw 已有日志，只重画图并重新打包
echo   --no-hwbench  跳过硬件探测，沿用已有 out\report\hwbench.json
echo   --skip-build  跳过 Java 编译，out\classes 已存在时可用
echo   --open        结束后自动用默认浏览器打开 REPORT.html
echo.
exit /b 1

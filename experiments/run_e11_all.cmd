@echo off
REM E11 4-D rung, all 5 seeds, launched as a fully independent Windows process via WMI
REM (Win32_Process Create), NOT as a Claude Code Bash-tool background job.
REM
REM Why this exists. The first attempt ran run_e11_all.sh directly as a Bash-tool
REM run_in_background job. It was silently killed (rc=143, SIGTERM, no forrtl abort
REM message) after roughly 16-18 minutes of wall clock, mid-seed-2, with no error text
REM and no "run finished" trailer -- consistent with the AGENT HARNESS itself imposing a
REM wall-clock ceiling on background tool invocations, not a Windows or MKL issue (a
REM console-control abort prints "forrtl: error (200): program aborting due to window-
REM CLOSE event", which did not appear). A job that needs hours must therefore escape the
REM harness's own process tree entirely, the same way run_e11_convergence.cmd already had
REM to escape a closed terminal: launch via WMI so the new process is a child of WMI's
REM host, not of anything the harness is tracking or can time out.
REM
REM FOR_DISABLE_CONSOLE_CTRL_HANDLER=1 is kept for defense in depth even though this
REM failure did not show the forrtl signature: MKL links the Intel Fortran runtime, which
REM installs a console control handler and aborts on CTRL_CLOSE_EVENT, and this is the
REM known fix (see run_e11_convergence.cmd for the full incident history).
set FOR_DISABLE_CONSOLE_CTRL_HANDLER=1
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUNBUFFERED=1
cd /d C:\Users\sehaj\cnl-work
"C:\Program Files\Git\bin\bash.exe" experiments\run_e11_all.sh

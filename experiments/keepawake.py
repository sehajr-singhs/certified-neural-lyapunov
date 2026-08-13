"""Keep Windows awake for the lifetime of a wrapped command.

Why this exists. The first E11 4-D attempt ran overnight and the machine suspended
mid-run. Wall-clock then measures suspended time, not compute: one 300 s-budget
bisection step logged 47072.8 s (13.1 h). That silently corrupts every timing number in
the run, and because certify_box's budget checks are wall-clock based it can also make
the verifier bail early on resume and report "unknown" for boxes it had time to decide.
So the timings AND potentially the verdicts are affected, which is why this is a
correctness fix and not a convenience.

SetThreadExecutionState is process-scoped and reverts when this process exits, so it
changes no system power setting and leaves nothing behind if the run is killed. It
requests that the system stay awake AND that the display stay on, because on this host
the display request is the one that actually prevents suspension (see below).

*** THIS IS NOT SUFFICIENT ON A MODERN STANDBY MACHINE, AND IT FAILS SILENTLY. ***
Measured on this host, 2026-08-04. The E11 convergence run was launched under this
wrapper at 23:13:58 and the system entered Modern Standby at 00:13:40, exactly 60
minutes later, which is the AC "Sleep after" timeout. It stayed down about five hours:
2500-step training took 6674 CPU-seconds over 7.6 hours of wall clock.

The wrapper reported success the whole time. Two reasons the API lies here:
  - ES_AWAYMODE_REQUIRED is a legacy S3 feature. Modern Standby (S0 low power idle)
    ignores it, so the non-zero return below means "flag accepted", not "sleep blocked".
  - ES_SYSTEM_REQUIRED blocks the transition to S3/S4. It does not block the transition
    to S0 low power idle, and the Desktop Activity Moderator throttles the process once
    the machine is there.
So the return value of SetThreadExecutionState cannot be used as evidence that the
machine stayed awake, which is exactly the mistake this file made. The check below is
the one that would have caught it in the first minute instead of the seventh hour.

WHAT DOES NOT FIX IT, measured rather than assumed: powercfg /change standby-timeout-ac 0.
That was tried at 06:52 on 2026-08-04 and the machine entered Modern Standby again at
06:55:52 and stayed down 07:27:01 to 10:17:08. The sleep timer is not what drives DRIPS
entry, so setting it to never buys nothing on this class of machine.

WHAT DOES fix it is keeping the DISPLAY awake, which is now requested below, optionally
backed by a durable setting if the request alone proves insufficient:
    powercfg /change monitor-timeout-ac 0        (restore afterwards)
This wrapper applies the request but never the durable setting. A system power setting
outlives the run, so it stays a decision the operator makes explicitly.

Usage:
    python experiments/keepawake.py -- <command> [args...]
"""
import ctypes, re, subprocess, sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
ES_AWAYMODE_REQUIRED = 0x00000040


def set_state(flags):
    return ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))


def ignore_ctrl_c():
    """Make this process and everything it spawns ignore CTRL_C_EVENT.

    SetConsoleCtrlHandler(NULL, TRUE) sets the process's ignore-Ctrl+C flag, and that
    flag is INHERITED by child processes, which is what makes it useful here: the real
    worker is a grandchild of the launcher.

    Why this is needed on top of FOR_DISABLE_CONSOLE_CTRL_HANDLER. That variable stops
    MKL's Fortran runtime from installing its own handler, which removed the
    'forrtl: error (200)' aborts. It does not stop the DEFAULT console behaviour, so the
    run was still being terminated, just silently: the scheduled task exited
    0xC000013A (STATUS_CONTROL_C_EXIT) twice on 2026-08-04/05 with no forrtl message.
    This closes that path.

    It does NOT defend against CTRL_CLOSE_EVENT, which Windows escalates to a hard kill
    after a few seconds no matter what. The only real defence against that is to run
    outside the interactive session (a task running as SYSTEM), which needs elevation."""
    return ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True)


def _ac_index(sub, setting):
    q = subprocess.run(["powercfg", "-query", "SCHEME_CURRENT", sub, setting],
                       capture_output=True, text=True, timeout=20).stdout
    m = re.search(r"Current AC Power Setting Index:\s*(0x[0-9a-fA-F]+)", q)
    return int(m.group(1), 16) if m else None


def standby_risk():
    """Is this host one where the execution-state request will not actually hold?

    Returns (is_modern_standby, ac_sleep_seconds, ac_monitor_seconds); a timeout of 0
    means never. Checked by asking the system, because the API return value is not
    evidence: this wrapper reported success through a five-hour suspend.

    The MONITOR timeout is the one that matters, which is the counterintuitive part and
    the reason this function reads both. On a Modern Standby host the machine follows
    the screen into DRIPS, so a finite monitor timeout suspends the run even with
    sleep-after set to never. Both were observed on this host on 2026-08-04."""
    try:
        avail = subprocess.run(["powercfg", "/a"], capture_output=True, text=True,
                               timeout=20).stdout
        # The line appears under the SUPPORTED list; the unsupported list names it too,
        # so match the standalone entry rather than the substring.
        modern = bool(re.search(r"^\s*Standby \(S0 Low Power Idle\)", avail, re.M))
        sleep_ac = _ac_index("SUB_SLEEP", "STANDBYIDLE")
        mon_ac = _ac_index("SUB_VIDEO", "VIDEOIDLE")
    except Exception as e:                       # never let the check kill the run
        print(f"[keepawake] could not read power configuration ({e}); "
              f"proceeding unverified", flush=True)
        return False, None, None
    return modern, sleep_ac, mon_ac


def main(argv):
    if "--" in argv:
        cmd = argv[argv.index("--") + 1:]
    else:
        cmd = argv
    if not cmd:
        raise SystemExit("usage: keepawake.py -- <command> [args...]")
    # ES_DISPLAY_REQUIRED is the operative flag on a Modern Standby host, and the reason
    # is not obvious. Measured here 2026-08-04: with AC sleep-after already set to never,
    # the machine STILL entered Modern Standby at 06:55 and again from 07:27 to 10:17.
    # Modern Standby entry is driven by the screen turning off, not by the sleep timer,
    # so a system-required request cannot stop it and neither can standby-timeout-ac 0.
    # Holding a display request keeps the screen on, and the machine cannot enter DRIPS
    # while the screen is on. ES_AWAYMODE_REQUIRED is dropped entirely: it is legacy S3,
    # it is ignored here, and accepting it is what made the old version look like it
    # worked. The cost is a display that stays lit for the length of the run, which is
    # the right trade for a ten-hour verification job whose timings have to mean something.
    print(f"[keepawake] ignore-Ctrl+C flag set: {bool(ignore_ctrl_c())}", flush=True)
    prev = set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    if prev == 0:
        print("[keepawake] WARNING: could not set execution state; the machine MAY "
              "suspend and wall-clock timings would be unreliable", flush=True)
    else:
        print("[keepawake] execution-state request accepted", flush=True)
    # Verify rather than announce. The old message here claimed sleep was suppressed on
    # the strength of the return value alone, and on this host that claim was false for
    # five hours of a seven-hour run.
    modern, sleep_ac, mon_ac = standby_risk()
    if modern:
        print(f"[keepawake] Modern Standby host. AC sleep-after "
              f"{'never' if sleep_ac == 0 else f'{sleep_ac} s'}, AC monitor-off "
              f"{'never' if mon_ac == 0 else f'{mon_ac} s'}.", flush=True)
        # The display request above should hold the screen on by itself. Say so, and say
        # what to watch, rather than asserting a protection that has already failed twice
        # on this host. Whether it held is decidable after the fact from the event log:
        #   Get-WinEvent -FilterHashtable @{LogName='System';
        #     ProviderName='Microsoft-Windows-Kernel-Power'} | Where-Object Id -eq 506
        # Any 506 after the run starts means it did not hold and the timings are suspect.
        if mon_ac:
            print(f"[keepawake] display request is the only thing keeping this host out "
                  f"of DRIPS, since monitor-off is set to {mon_ac // 60} min. If a "
                  f"Kernel-Power 506 appears after this line, the request did not hold; "
                  f"back it with: powercfg /change monitor-timeout-ac 0", flush=True)
    elif prev:
        print("[keepawake] system sleep suppressed for the duration of this command",
              flush=True)
    try:
        return subprocess.call(cmd)
    finally:
        set_state(ES_CONTINUOUS)          # restore normal power behaviour
        print("[keepawake] released", flush=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

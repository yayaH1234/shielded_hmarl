"""lab.py -- what the notebook and run_all.py share: this machine's profile, running a step, resuming.

  python lab.py            print the machine profile (CPU, RAM, GPU, disk, power) and the settings it suggests

Machine profile. CPU threads, RAM, NVIDIA GPUs (name, memory, driver, from nvidia-smi), free disk, and whether the
machine runs on a battery. suggest() turns it into the number of worker processes (one per two CPU threads, at most
one per 1.5 GB of RAM above 3 GB). The experiment runs on the CPU (MuJoCo and the small networks); a GPU is listed but
not used. The number of worker processes never changes a result: every task seeds itself.

Steps and resuming. Steps(work, resume) runs each command of the pipeline in the folder `work` and, once
it finished without error, writes a record (.steps/<hash>.json) of its command line, the SHA-256 of the
code it depends on and of its input files. With resume on, a command whose record matches and whose
outputs are all still there is skipped; any change of command, code or inputs runs it again, and so
does everything downstream whose inputs it rewrote. A laptop that slept, crashed or ran out of battery
continues from the first unfinished step when the notebook (or run_all.py) is started again. The command is
compared without its worker count (--jobs), without the path of the Python that runs it, and with this folder's
path written generically (any letter case), so the notebook finds the steps that run_all.py finished even when
its kernel is another Python installation; the versions each step ran with are in its provenance record.
Steps.many runs independent steps (the seeds) side by side, each with its own log file and record, so an
interrupted batch also resumes from the steps that had not finished.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = {                     # the code each kind of step runs: a change in it runs the step again
    'exp': ('core.py', 'dvrk.py', 'dvrk_env.py', 'learners.py', 'experiment.py', 'dvrk_models/psm/psm.urdf',
            'dvrk_models/ecm/ecm.urdf'),
    'fit': ('fitcheck.py',),
}


# ================================================================== machine profile
def _ram_gb():
    try:
        with open('/proc/meminfo') as f:                       # Linux, WSL
            for line in f:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    if sys.platform == 'win32':
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ('total', 'avail', 'page_total', 'page_avail', 'virt_total',
                                                   'virt_avail', 'ext_avail')]
        st = Status()
        st.dwLength = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.total / 2 ** 30
    if sys.platform == 'darwin':
        try:
            return int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True,
                                      timeout=10).stdout) / 2 ** 30
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _gpus():
    """[(name, memory GB, driver)] of the NVIDIA GPUs nvidia-smi reports; [] without one."""
    exe = shutil.which('nvidia-smi') or ('/usr/lib/wsl/lib/nvidia-smi' if os.path.exists('/usr/lib/wsl/lib/nvidia-smi')
                                         else None)
    if not exe:
        return []
    try:
        out = subprocess.run([exe, '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) >= 3:
            try:
                gpus.append((parts[0], float(parts[1]) / 1024.0, parts[2]))
            except ValueError:
                continue
    return gpus


def _win_power():
    """Windows' SYSTEM_POWER_STATUS as (AC line status, battery flag, percent), or None."""
    import ctypes

    class Power(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte), ('percent', ctypes.c_ubyte),
                    ('saver', ctypes.c_ubyte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]
    p = Power()
    try:
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p)):
            return p.ac, p.flag, p.percent
    except (AttributeError, OSError):
        pass
    return None


def _on_battery_hardware():
    """True when the machine has a battery (a laptop), None when unknown."""
    if sys.platform.startswith('linux'):
        base = '/sys/class/power_supply'
        try:
            return any(n.startswith('BAT') for n in os.listdir(base))
        except OSError:
            return None
    if sys.platform == 'win32':
        p = _win_power()
        return None if p is None else (p[1] & 128) == 0          # 128: no system battery
    return None


def on_mains():
    """True on mains power, False on battery, None when unknown (or no battery to tell)."""
    if sys.platform == 'win32':
        p = _win_power()
        return None if p is None else {0: False, 1: True}.get(p[0])
    if sys.platform.startswith('linux'):
        base = '/sys/class/power_supply'
        try:
            for n in sorted(os.listdir(base)):
                path = os.path.join(base, n, 'online')
                if n.startswith(('AC', 'ADP')) and os.path.exists(path):
                    with open(path) as f:
                        return f.read().strip() == '1'
        except OSError:
            return None
    if sys.platform == 'darwin':
        try:
            out = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return True if 'AC Power' in out else (False if 'Battery Power' in out else None)
    return None


def battery_warning():
    """A warning when this machine runs on battery, else None. Printed when a step starts, so a long run is not
    begun, or continued, on a battery that may run out halfway through a step."""
    if on_mains() is False:
        pct = _win_power()[2] if sys.platform == 'win32' and _win_power() else None
        return ('WARNING: this laptop is running on battery%s. Plug it in: a run stopped by an empty battery '
                'continues later from its last finished step, but loses the step in progress'
                % (' (%d%%)' % pct if pct is not None and pct <= 100 else ''))
    return None


def hardware():
    """This machine: OS, Python, CPU threads, RAM, NVIDIA GPUs, free disk here, battery."""
    try:
        disk = shutil.disk_usage(HERE).free / 2 ** 30
    except OSError:
        disk = None
    gpus = _gpus()
    laptop = _on_battery_hardware()
    if any('laptop' in g[0].lower() for g in gpus):
        laptop = True
    return dict(os=platform.platform(), python=sys.version.split()[0], cpu_threads=os.cpu_count() or 1,
                ram_gb=_ram_gb(), gpus=[dict(name=n, vram_gb=round(m, 1), driver=d) for n, m, d in gpus],
                disk_free_gb=disk, laptop=laptop, mains=on_mains() if laptop else None)


def suggest(hw):
    """Settings for this machine: jobs (CPU worker processes) and notes."""
    threads, ram = hw['cpu_threads'], hw['ram_gb']
    jobs = max(1, threads // 2)
    if ram:
        jobs = max(1, min(jobs, int((ram - 3.0) / 1.5)))
    notes = []
    if hw['gpus']:
        notes.append('the experiment runs on the CPU; the GPU is not used')
    if hw['disk_free_gb'] is not None and hw['disk_free_gb'] < 5:
        notes.append('%.0f GB free on this disk: the full experiment writes about 2 GB' % hw['disk_free_gb'])
    if hw['laptop']:
        notes.append('laptop: keep it on mains power with sleep and hibernation off while runs are going (a run '
                     'that sleeps only pauses, but a shutdown loses the step in progress; RESUME then continues '
                     'from it); give it air: thermal throttling makes runs slower, never different')
    return dict(jobs=jobs, notes=notes)


def describe(hw, sg):
    power = {True: ', on mains power', False: ', ON BATTERY'}.get(hw.get('mains'), '')
    lines = ['machine: %s, Python %s, %d CPU threads, %s RAM, %s free disk%s' % (
        hw['os'], hw['python'], hw['cpu_threads'], '%.0f GB' % hw['ram_gb'] if hw['ram_gb'] else 'unknown',
        '%.0f GB' % hw['disk_free_gb'] if hw['disk_free_gb'] is not None else 'unknown',
        (', laptop' + power) if hw['laptop'] else '')]
    if hw.get('mains') is False:
        lines.append(battery_warning() or 'WARNING: this laptop is running on battery')
    for g in hw['gpus']:
        lines.append('GPU: %s, %.1f GB, driver %s' % (g['name'], g['vram_gb'], g['driver']))
    lines.append('suggested: JOBS = %d' % sg['jobs'])
    lines += ['note: ' + n for n in sg['notes']]
    return '\n'.join(lines)


# ================================================================== running steps
class keep_awake:
    """While a step runs, ask the operating system not to sleep (Windows: SetThreadExecutionState with
    ES_CONTINUOUS | ES_SYSTEM_REQUIRED). A training run gives no keyboard or mouse input, so a laptop would otherwise
    sleep after its idle timeout and pause the run. The request ends with the step and changes no setting; the
    display may still turn off, and closing the lid still follows the lid setting. Elsewhere it does nothing (on
    Linux: systemd-inhibit --what=sleep:idle jupyter lab)."""
    depth = 0

    def __enter__(self):
        keep_awake.depth += 1
        if keep_awake.depth == 1 and sys.platform == 'win32':
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            except (AttributeError, OSError):
                pass
        return self

    def __exit__(self, *exc):
        keep_awake.depth -= 1
        if keep_awake.depth == 0 and sys.platform == 'win32':
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except (AttributeError, OSError):
                pass
        return False


def _own_group():
    """Popen arguments that start a command in a process group of its own, so that _kill_tree can stop it with
    every process it starts."""
    if sys.platform == 'win32':
        return dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return dict(start_new_session=True)


def _contain(proc):
    """Windows: put a command just started into a job object that ends it, with every process it starts, when the
    job's handle closes: when the command has ended (release()), and also when this process ends in any way, for
    instance when the notebook's kernel is restarted or VS Code is closed, where no interrupt reaches run().
    Returns the job handle, or None (other systems, or a job that cannot be created)."""
    if sys.platform != 'win32':
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                    ('SchedulingClass', wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', ctypes.c_ulonglong * 6),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
    try:
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000             # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not (k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))   # extended limits
                and k32.AssignProcessToJobObject(job, int(proc._handle))):
            k32.CloseHandle(job)
            return None
        return job
    except (AttributeError, OSError, ValueError):
        return None


def release(job):
    """Close a job handle of _contain (ending whatever is left of its command); None is ignored."""
    if job:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle(job)


def run(cmd, cwd=None, log=None, env=None):
    """Run a shell command, print its output as it comes (also into the file `log`), raise on failure. Stopping it
    (interrupting the notebook's kernel, or Ctrl+C) stops the command with every process it started: otherwise a
    long step, such as the training with its worker processes, would go on running unseen, and running the
    cell again would start a second copy beside it."""
    print('$', cmd, flush=True)
    full = dict(os.environ)
    full.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    full.update(env or {})
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding='utf-8', errors='replace', env=full, **_own_group())
    job = _contain(proc)
    if log:
        os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    try:
        with open(log, 'a', encoding='utf-8') if log else open(os.devnull, 'w') as out:
            for line in proc.stdout:
                print(line, end='', flush=True)
                out.write(line)
        proc.wait()
    except BaseException:                         # interrupted (KeyboardInterrupt), or the output failed
        _kill_tree(proc)
        print('[stopped] %s' % cmd, flush=True)
        raise
    finally:
        release(job)
    if proc.wait():
        raise RuntimeError('exit code %d: %s' % (proc.returncode, cmd))


def sha256(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


_PYTHON = re.compile(r'python(\d+(\.\d+)*)?(\.exe)?$', re.I)


def step_key(cmd):
    """A command as the resume key: without --jobs (no result depends on the number of workers), without the
    path of the Python that runs it, and with this folder's path written as <lab> in any letter case."""
    cmd = re.sub(r'\s--jobs\s+\d+', '', cmd).strip()
    m = re.match(r'("([^"]+)"|(\S+))\s+', cmd)
    if m and _PYTHON.search((m.group(2) or m.group(3)).strip()):
        cmd = '<python> ' + cmd[m.end():]
    return re.sub(re.escape(HERE), '<lab>', cmd, flags=re.I).replace('\\', '/')


class Steps:
    """The pipeline's commands, run in `work`, skipped on resume when they already ran (module docstring).

    steps(cmd, outputs, code, inputs): outputs and inputs are paths relative to `work`; code names a key of
    CODE or a tuple of file names in this folder. A command without outputs always runs.

    only_finished=True shows finished results and computes nothing new: a step with outputs that has not
    finished with this command, code and inputs is not run (it is listed in .blocked), whatever `resume` says,
    so no model is trained and no result is overwritten. Steps without outputs (pooling, figures, reports and
    checks, which recompute what they write from the finished runs in seconds to minutes) still run."""

    def __init__(self, work, resume=True, log=None, only_finished=False):
        self.work, self.resume, self.log = os.path.abspath(work), resume, log
        self.only_finished = only_finished
        self.dir = os.path.join(self.work, '.steps')
        self.ran, self.skipped, self.blocked = [], [], []

    def _record(self, cmd):
        return os.path.join(self.dir, hashlib.sha256(step_key(cmd).encode('utf-8')).hexdigest()[:20] + '.json')

    def _find(self, cmd):
        """The record of cmd: its own file, else a record of the same command written under another Python, in
        another spelling of this folder, or before the key ignored them (step_key)."""
        path = self._record(cmd)
        if os.path.exists(path):
            return path
        if not os.path.isdir(self.dir):
            return None
        key = step_key(cmd)
        for name in sorted(os.listdir(self.dir)):
            p = os.path.join(self.dir, name)
            try:
                with open(p, encoding='utf-8') as f:
                    if step_key(json.load(f).get('fingerprint', {}).get('cmd', '')) == key:
                        return p
            except (ValueError, OSError, AttributeError):
                continue
        return None

    def fingerprint(self, cmd, code=(), inputs=()):
        files = CODE.get(code, ()) if isinstance(code, str) else tuple(code)
        return dict(cmd=step_key(cmd), code={f: sha256(os.path.join(HERE, f)) for f in files},
                    inputs={p: sha256(os.path.join(self.work, p)) for p in inputs})

    def done(self, cmd, outputs=(), code=(), inputs=()):
        """True when the command ran to completion with this fingerprint and its outputs are all there."""
        path = self._find(cmd) if outputs else None
        if not path:
            return False
        try:
            with open(path, encoding='utf-8') as f:
                old = dict(json.load(f).get('fingerprint') or {})
        except ValueError:
            return False
        old['cmd'] = step_key(old.get('cmd', ''))
        return (old == self.fingerprint(cmd, code, inputs)
                and all(os.path.exists(os.path.join(self.work, o)) for o in outputs))

    def __call__(self, cmd, outputs=(), code=(), inputs=(), cwd=None, log=None, env=None):
        """Run cmd (or skip it, see done()); returns True when it ran."""
        if (self.resume or self.only_finished) and self.done(cmd, outputs, code, inputs):
            print('[resume] finished before with the same code and inputs, skipped: %s' % cmd, flush=True)
            self.skipped.append(cmd)
            return False
        if self.only_finished and outputs:
            print('[results only] not among the finished runs, so not run (nothing is trained or overwritten): %s'
                  % cmd, flush=True)
            self.blocked.append(cmd)
            return False
        warn = battery_warning()
        if warn:
            print(warn, flush=True)
        t0 = time.time()
        with keep_awake():
            run(cmd, cwd=cwd or self.work, log=log or self.log, env=env)
        self._write_record(cmd, outputs, code, inputs, t0)
        self.ran.append(cmd)
        return True

    def _write_record(self, cmd, outputs, code, inputs, t0):
        os.makedirs(self.dir, exist_ok=True)
        with open(self._record(cmd), 'w', encoding='utf-8') as f:
            json.dump(dict(fingerprint=self.fingerprint(cmd, code, inputs), outputs=list(outputs),
                           seconds=round(time.time() - t0, 1), finished=time.strftime('%Y-%m-%d %H:%M:%S')), f,
                      indent=1)

    def many(self, items, parallel=2, label=None, heartbeat=600):
        """Independent steps side by side, at most `parallel` at a time. items: dicts of __call__'s arguments
        (cmd, outputs, code, inputs) plus an optional 'name'. Finished steps are skipped (and, with only_finished,
        unfinished ones are not run) exactly as in __call__. Each command writes its output to its own file,
        <work>/logs/<label>_<name>.log; a line is printed when one starts or ends, and every `heartbeat` seconds the
        last line of each running log. Stopping the cell stops every running command with its worker processes.
        Raises after all have ended if any failed; returns the commands that ran."""
        todo = []
        for it in items:
            cmd, outputs = it['cmd'], tuple(it.get('outputs', ()))
            code, inputs = it.get('code', ()), tuple(it.get('inputs', ()))
            if (self.resume or self.only_finished) and self.done(cmd, outputs, code, inputs):
                print('[resume] finished before with the same code and inputs, skipped: %s' % cmd, flush=True)
                self.skipped.append(cmd)
            elif self.only_finished and outputs:
                print('[results only] not among the finished runs, so not run (nothing is trained or overwritten): %s'
                      % cmd, flush=True)
                self.blocked.append(cmd)
            else:
                todo.append(dict(it, outputs=outputs, code=code, inputs=inputs))
        if not todo:
            return []
        logs = os.path.join(self.work, 'logs')
        os.makedirs(logs, exist_ok=True)
        full = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
        running, failed, ran, queue, last, contained = [], [], [], list(todo), time.time(), {}
        warn = battery_warning()
        if warn:
            print(warn, flush=True)
        print('[many] %d step(s), %d at a time; logs in %s' % (len(todo), parallel, logs), flush=True)
        awake = keep_awake().__enter__()
        try:
            while queue or running:
                while queue and len(running) < max(1, parallel):
                    it = queue.pop(0)
                    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', '%s_%s' % (label or 'step', it.get('name', len(ran) +
                                                                                              len(running))))
                    path = os.path.join(logs, name + '.log')
                    fh = open(path, 'a', encoding='utf-8')
                    fh.write('$ %s\n' % it['cmd'])
                    fh.flush()
                    proc = subprocess.Popen(it['cmd'], shell=True, cwd=self.work, stdout=fh, stderr=subprocess.STDOUT,
                                            env=full, **_own_group())
                    contained[proc.pid] = _contain(proc)
                    running.append((proc, it, fh, path, time.time()))
                    print('[start] %s  (log %s)' % (it['cmd'], os.path.basename(path)), flush=True)
                time.sleep(2.0)
                for entry in list(running):
                    proc, it, fh, path, t0 = entry
                    if proc.poll() is None:
                        continue
                    running.remove(entry)
                    release(contained.pop(proc.pid, None))
                    fh.close()
                    if proc.returncode == 0:
                        self._write_record(it['cmd'], it['outputs'], it['code'], it['inputs'], t0)
                        self.ran.append(it['cmd'])
                        ran.append(it['cmd'])
                        print('[done]  %s  (%.1f min)' % (it['cmd'], (time.time() - t0) / 60.0), flush=True)
                    else:
                        failed.append((it['cmd'], proc.returncode, path))
                        print('[FAILED] exit code %d: %s\n%s' % (proc.returncode, it['cmd'], _tail(path, 15)),
                              flush=True)
                if running and time.time() - last >= heartbeat:
                    last = time.time()
                    for proc, it, fh, path, t0 in running:
                        print('[running %.0f min] %s: %s' % ((time.time() - t0) / 60.0, os.path.basename(path),
                                                             _tail(path, 1).strip()), flush=True)
        finally:
            for proc, it, fh, path, t0 in running:          # interrupted: stop what is still running
                _kill_tree(proc)
                release(contained.pop(proc.pid, None))
                fh.close()
            awake.__exit__(None, None, None)
        if failed:
            raise RuntimeError('%d step(s) failed: %s' % (len(failed), '; '.join('%s (exit %d, log %s)' % f
                                                                               for f in failed)))
        return ran


def _tail(path, n):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            return ''.join(f.readlines()[-n:])
    except OSError:
        return ''


def _kill_tree(proc):
    """Stop a command started by run() or Steps.many with every process it started (its workers included)."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == 'win32':
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True, timeout=30)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        proc.kill()


def script(name):
    """A script of this folder as a command-line argument (quoted when its path has spaces)."""
    path = os.path.join(HERE, name)
    return '"%s"' % path if ' ' in path else path


if __name__ == '__main__':
    h = hardware()
    print(describe(h, suggest(h)))

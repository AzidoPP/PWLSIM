"""The machine a batch of processes runs on: every start of a process is judged by the memory and the cores that are
free at that moment, so that a batch grows while the machine is idle and holds while others use it."""
import time

import psutil

MIN_FREE_GB = 3.0
SPARE_CORES = 4             # left to the rest of the machine


def free_gb():
    return psutil.virtual_memory().available / 2 ** 30


def wait_for_memory(minimum=MIN_FREE_GB):
    """return when `minimum` GB are available; says so once when it has to wait"""
    if free_gb() < minimum:
        print('waiting: %.1f GB of memory available, %.1f needed' % (free_gb(), minimum), flush=True)
        while free_gb() < minimum:
            time.sleep(5.0)


def default_jobs():
    """the most processes a batch runs at a time"""
    return max(1, psutil.cpu_count() - SPARE_CORES)


def room():
    """whether one more process fits beside those that run: MIN_FREE_GB of memory and SPARE_CORES cores stay free (takes
    half a second, in which the last process started shows its load)"""
    idle = psutil.cpu_count() * (1.0 - psutil.cpu_percent(interval=0.5) / 100.0)
    return idle >= SPARE_CORES + 1 and free_gb() >= MIN_FREE_GB


def end_tree(process):
    """end a process of subprocess.Popen and every process it started; returns when all have ended"""
    try:
        started = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        started = []
    for p in [process, *started]:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait()
    psutil.wait_procs(started, timeout=30.0)

"""The machine a batch of processes runs on: a start waits while less physical memory than MIN_FREE_GB is available, and
the number of processes follows the free cores and the free memory."""
import time

import psutil

MIN_FREE_GB = 3.0
WORKER_GB = 0.5             # one process of a batch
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
    """processes a batch may use now, at least 1: by the idle cores less SPARE_CORES and the memory above MIN_FREE_GB"""
    idle = psutil.cpu_count() * (1.0 - psutil.cpu_percent(interval=0.5) / 100.0)
    return int(max(1, min(idle - SPARE_CORES, (free_gb() - MIN_FREE_GB) / WORKER_GB)))


def end_tree(process):
    """end a process of subprocess.Popen and every process it started"""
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

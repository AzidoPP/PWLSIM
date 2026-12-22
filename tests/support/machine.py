"""The machine a batch of processes runs on: a start waits while less physical memory than MIN_FREE_GB is available."""
import time

import psutil

MIN_FREE_GB = 3.0


def free_gb():
    return psutil.virtual_memory().available / 2 ** 30


def wait_for_memory(minimum=MIN_FREE_GB):
    """return when `minimum` GB are available; says so once when it has to wait"""
    if free_gb() < minimum:
        print('waiting: %.1f GB of memory available, %.1f needed' % (free_gb(), minimum), flush=True)
        while free_gb() < minimum:
            time.sleep(5.0)

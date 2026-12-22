"""Independent calls spread over worker processes; a call that kills its worker or does not return is a failure of that
call alone."""
import multiprocessing
from multiprocessing.connection import wait
import time

from .machine import MIN_FREE_GB, free_gb, wait_for_memory


def _serve(connection, function):
    while True:
        try:
            item = connection.recv()
        except EOFError:
            return
        connection.send(function(*item))


class _Worker:
    def __init__(self, context, function):
        self.connection, theirs = context.Pipe()
        self.process = context.Process(target=_serve, args=(theirs, function), daemon=True)
        self.process.start()
        theirs.close()
        self.item = None

    def give(self, item):
        self.item, self.started = item, time.perf_counter()
        self.connection.send(item)

    def result(self, limit):
        """(finished, result, why there is none)"""
        try:
            if self.connection.poll():
                return True, self.connection.recv(), None
        except (EOFError, OSError):
            self.process.join(10.0)
            return True, None, 'the worker process ended with exit code %s' % self.process.exitcode
        if time.perf_counter() - self.started > limit(self.item):
            return True, None, 'not finished after %d s' % limit(self.item)
        return False, None, None

    def end(self):
        self.connection.close()
        self.process.kill()
        self.process.join()


def run_each(function, plan, jobs, limit):
    """yield (item, function(*item), None), or (item, None, reason) for a call whose process ended or that ran longer
    than limit(item) seconds, in the order they finish; the calls start in the order of the plan, a further worker only
    while the machine has the memory for it"""
    context = multiprocessing.get_context('spawn')
    waiting, workers = list(plan), []
    wait_for_memory()
    try:
        while waiting or workers:
            if waiting and len(workers) < max(1, jobs) and (not workers or free_gb() >= MIN_FREE_GB):
                workers.append(_Worker(context, function))
                workers[-1].give(waiting.pop(0))
                continue
            wait([w.connection for w in workers], timeout=1.0)
            for w in list(workers):
                finished, result, reason = w.result(limit)
                if not finished:
                    continue
                item = w.item
                if waiting and not reason:
                    w.give(waiting.pop(0))
                else:
                    workers.remove(w)
                    w.end()
                yield item, result, reason
    finally:
        for w in workers:
            w.end()

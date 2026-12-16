import time
from contextlib import contextmanager


def start(phases, name):
    phases.setdefault(name, {"start": time.time(), "start_mono": time.monotonic()})


def end(phases, name):
    phase = phases[name]
    phase.update(end=time.time(), end_mono=time.monotonic())
    phase["seconds"] = phase["end_mono"] - phase["start_mono"]


@contextmanager
def phase(phases, name):
    start(phases, name)
    try:
        yield
    finally:
        end(phases, name)

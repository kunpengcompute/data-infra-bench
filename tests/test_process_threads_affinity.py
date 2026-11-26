import os
import subprocess
import sys
import time

import pytest

from runner.process_threads import ProcessTreeSampler

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="Linux /proc required")


def _child():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])


def test_affinity_of_every_descendant_thread_is_checked_against_the_job_range():
    child = _child()
    try:
        time.sleep(0.3)
        sampler = ProcessTreeSampler(os.getpid(), interval_s=0.2)
        sampler._sample()
        summary = sampler.summary()
        assert summary["affinity"]["threads_checked"] >= 1
        assert summary["affinity"]["inherited"] is True and summary["affinity"]["threads_outside_job"] == 0
        own = os.sched_getaffinity(child.pid)
        sampler.job_cpus = frozenset(sorted(own)[:1]) if len(own) > 1 else frozenset({-1})   # narrower job range
        sampler.procs.clear()
        sampler._sample()
        out = sampler.summary()["affinity"]
        assert out["threads_outside_job"] >= 1 and out["inherited"] is False
        assert out["outside_examples"][0]["pid"] == child.pid
    finally:
        child.kill()
        child.wait()

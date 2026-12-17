import os
import subprocess
import sys

import pytest

from runner.process_threads import ProcessTreeSampler

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="Linux /proc required")


_CHILD_TREE = """
import subprocess
import sys

with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                      stdin=subprocess.PIPE) as child:
    print(child.pid, flush=True)
    sys.stdin.read()
"""


def test_affinity_of_every_descendant_thread_is_checked_against_the_job_range():
    with subprocess.Popen([sys.executable, "-c", _CHILD_TREE], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as root:
        try:
            child_pid = int(root.stdout.readline())
            sampler = ProcessTreeSampler(root.pid, interval_s=0.2)
            sampler._sample()
            affinity = sampler.summary()["affinity"]
            assert affinity["threads_checked"] >= 1
            assert affinity["inherited"] is True and affinity["threads_outside_job"] == 0

            own = os.sched_getaffinity(child_pid)
            sampler.job_cpus = frozenset(sorted(own)[:1]) if len(own) > 1 else frozenset({-1})
            sampler._sample(check_all=True)
            affinity = sampler.summary()["affinity"]
            assert affinity["threads_outside_job"] >= 1 and affinity["inherited"] is False
            assert affinity["outside_examples"][0]["pid"] == child_pid
        finally:
            root.stdin.close()

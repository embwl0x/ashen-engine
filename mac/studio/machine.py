"""What this machine has, asked when it is needed, and what a piece of work made of it. No number about any machine stands here."""
from contextlib import contextmanager, suppress
import ctypes as ct
from functools import cache
from itertools import islice
import mmap
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import monotonic, process_time

TRIAL = os.environ.get("ASHEN_CREW")         # "4+4,8" tries how work would be spread with 4 fast and 4 slow cores and 8 GB


def asked(name, kind=ct.c_uint64):
    value, size = kind(), ct.c_size_t(ct.sizeof(kind))
    if sys.platform != "darwin" or ct.CDLL(None).sysctlbyname(name.encode(), ct.byref(value), ct.byref(size), None, 0):
        return None
    return value.value


@cache
def host():
    return ct.CDLL(None).mach_host_self()


def free_pages():
    """HOST_VM_INFO counts speculative pages as free. Leave those out."""
    stats = (ct.c_uint*15)()
    count = ct.c_uint(len(stats))
    if ct.CDLL(None).host_statistics(host(), 2, stats, ct.byref(count)):
        return 0
    return max(0, stats[0]-stats[14])


def groups(name):
    """What the control groups of a container say about this process, from its own up to the outermost."""
    with suppress(OSError):
        own = [line[3:].strip() for line in open("/proc/self/cgroup") if line.startswith("0::")]
        place = Path("/sys/fs/cgroup", *(k.lstrip("/") for k in own))
        for one in (place, *place.parents):
            with suppress(OSError):
                yield one, (one/name).read_text().split()


@cache
def cores():
    """Real cores, fast and slow. Two threads of one core do not calculate twice as much. A slow one shows in its pace."""
    if TRIAL:
        return sum(map(int, TRIAL.split(",")[0].split("+")))
    if own := asked("hw.physicalcpu", ct.c_int):
        return own
    here = os.sched_getaffinity(0)
    with suppress(OSError):
        here = {Path(f"/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list").read_text() for k in here}
    shares = [int(q[0])//int(q[1]) for _, q in groups("cpu.max") if q[0] != "max"]
    return max(1, min([len(here), *shares]))


def memory():
    """All of it, and what can be had without pushing anything out."""
    if TRIAL:
        whole = int(float(TRIAL.split(",")[1])*2**30)
        return whole, whole*2//3
    if whole := asked("hw.memsize"):
        level = asked("kern.memorystatus_level", ct.c_int)
        return whole, whole*level//100 if level is not None else free_pages()*mmap.PAGESIZE
    has = {k: int(v.split()[0])*1024 for k, v in (line.split(":") for line in open("/proc/meminfo"))}
    whole, free = has["MemTotal"], has["MemAvailable"]
    for place, most in groups("memory.max"):
        if most[0] != "max":
            whole, free = min(whole, int(most[0])), min(free, int(most[0])-int((place/"memory.current").read_text()))
    return whole, free


def weight():
    """What this process holds, on the chip too."""
    if sys.platform != "darwin":
        return int(Path("/proc/self/statm").read_text().split()[1])*mmap.PAGESIZE
    out = (ct.c_uint64*64)()
    ct.CDLL(None).proc_pid_rusage(os.getpid(), 0, out)
    return out[9] or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def ran(process):
    """How long a process of this user has calculated, in a unit of the system. It only tells whether that goes on."""
    if sys.platform != "darwin":
        return Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()[11:13]
    out = (ct.c_uint64*64)()
    ct.CDLL(None).proc_pid_rusage(process, 0, out)
    return out[2:4]


def taken(k):
    """A core for a helper, if no other helper of this user has it. The system frees it when the file closes, however this process ends."""
    import fcntl
    with suppress(OSError):                                      # nor one whose file somebody else has put there, or cannot be opened
        file = os.open(f"{tempfile.gettempdir()}/ashen-core-{os.getuid()}-{k}", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return file
        except OSError:
            os.close(file)


def seat():
    """A core that no helper has now, or None."""
    return next((file for k in range(cores()-1) if (file := taken(k)) is not None), None)


@contextmanager
def held(most):
    """Cores that no helper has now, at most so many of them, for as long as this goes on. Gives how many there are."""
    files = [*islice((file for k in range(cores()-1) if (file := taken(k)) is not None), max(0, most))]
    try: yield len(files)
    finally:
        for file in files: os.close(file)


def seats():
    """How many cores no helper has now."""
    return sum((file := taken(k)) is not None and not os.close(file) for k in range(cores()-1))


def union(spans, low=0., high=float("inf")):
    """Seconds in which at least one of some spans ran."""
    total = 0.
    for a, b in sorted(spans):
        a, low = max(a, low), max(low, min(b, high))
        total += max(0., low-a)
    return total


class Machine:
    """What a piece of work made of this machine, from the first line to the last."""
    accounts = []                                                # those that are open

    def __enter__(self):
        self.began, self.cpu, self.spans, self.helpers = monotonic(), process_time(), [], 0
        self.frame_helpers = 0
        self.accounts.append(self)
        return self

    def __exit__(self, *problem):
        self.accounts.remove(self)

    @classmethod
    def note(cls, cpu, spans):
        """Seconds of a core that a helper used, and when the chip worked."""
        for one in cls.accounts:
            one.cpu -= cpu
            one.spans.extend(spans)

    @classmethod
    def most(cls, helpers, frames=False):
        for one in cls.accounts:
            one.helpers = max(one.helpers, helpers)
            if frames: one.frame_helpers = max(one.frame_helpers, helpers)

    def told(self):
        """How many cores were at work on average, the most helpers at once, and the part of the time the chip had work."""
        wall = monotonic()-self.began
        out = {"cores": round((process_time()-self.cpu)/wall, 1), "helpers": self.helpers, "frame_helpers": self.frame_helpers}
        return {**out, "chip": round(union(self.spans, self.began)/wall, 2)} if self.spans else out

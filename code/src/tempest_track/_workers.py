"""Shared worker-count resolution and single-threaded-BLAS process pool helper."""
from __future__ import annotations

import atexit
import ctypes
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")
R = TypeVar("R")

THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

_ENV_LOCK = threading.Lock()
_ENV_REFCOUNT = 0
_SAVED_THREAD_ENV: dict[str, str | None] | None = None

_BLAS_LOCK = threading.Lock()
_BLAS_REFCOUNT = 0
_SAVED_BLAS_THREADS: list[tuple[Any, int]] = []
_BLAS_FUNCS: list[tuple[Any, Any]] | None = None
_BLAS_SYM_PAIRS = (
    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
    ("openblas_get_num_threads", "openblas_set_num_threads"),
    ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
    ("mkl_get_max_threads", "mkl_set_num_threads"),
)


def _discover_blas_funcs() -> list[tuple[Any, Any]]:
    global _BLAS_FUNCS
    if _BLAS_FUNCS is not None:
        return _BLAS_FUNCS
    found: list[tuple[Any, Any]] = []
    seen: set[str] = set()
    try:
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        maps_text = ""
    for line in maps_text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        lib_path = parts[-1]
        low = lib_path.lower()
        if lib_path in seen or not (lib_path.startswith("/") and ("openblas" in low or "mkl_rt" in low or "libblis" in low)):
            continue
        seen.add(lib_path)
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError:
            continue
        for get_name, set_name in _BLAS_SYM_PAIRS:
            get_fn = getattr(lib, get_name, None)
            set_fn = getattr(lib, set_name, None)
            if get_fn is not None and set_fn is not None:
                get_fn.restype = ctypes.c_int
                set_fn.argtypes = [ctypes.c_int]
                found.append((get_fn, set_fn))
                break
    _BLAS_FUNCS = found
    return found


@contextmanager
def single_thread_blas() -> Iterator[None]:
    """Pin loaded OpenBLAS/MKL thread pools to 1 thread for deterministic serial reductions."""
    global _BLAS_REFCOUNT, _SAVED_BLAS_THREADS
    with _BLAS_LOCK:
        if _BLAS_REFCOUNT == 0:
            saved: list[tuple[Any, int]] = []
            for get_fn, set_fn in _discover_blas_funcs():
                try:
                    prev = int(get_fn())
                    if prev > 1:
                        set_fn(1)
                        saved.append((set_fn, prev))
                except Exception:
                    pass
            _SAVED_BLAS_THREADS = saved
        _BLAS_REFCOUNT += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS_REFCOUNT -= 1
            if _BLAS_REFCOUNT == 0:
                for set_fn, prev in _SAVED_BLAS_THREADS:
                    try:
                        set_fn(prev)
                    except Exception:
                        pass
                _SAVED_BLAS_THREADS = []


def _effective_budget() -> int:
    """Effective CPU budget: min(SLURM_CPUS_PER_TASK when set, affinity count); never os.cpu_count()."""
    caps: list[int] = []
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
    if slurm:
        try:
            if (n := int(slurm)) >= 1:
                caps.append(n)
        except ValueError:
            pass
    if hasattr(os, "sched_getaffinity"):
        caps.append(max(1, len(os.sched_getaffinity(0))))
    return min(caps) if caps else 1


def resolve_workers(workers: int | None = None) -> int:
    """Resolve worker count bounded by Slurm allocation (when set) and affinity count (never cpu_count)."""
    budget = _effective_budget()
    if workers is not None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"--workers must be an integer >= 1, got {workers!r}")
        return min(workers, budget)
    return budget


def _worker_init() -> None:
    for k in THREAD_ENV:
        os.environ[k] = "1"


_STACK_CACHE: dict[str, tuple[tuple[Any, ...], Any]] = {}


def _stat_fp(path: Path) -> tuple[int, int, int, int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size)


def _evict_cached_stack(mp_key: str) -> None:
    entry = _STACK_CACHE.pop(mp_key, None)
    if entry is not None:
        try:
            entry[1].__exit__(None, None, None)
        except Exception:
            pass


def close_cached_stacks() -> None:
    """Close and clear all process-local cached FrameStack handles."""
    for mp_key in list(_STACK_CACHE):
        _evict_cached_stack(mp_key)


atexit.register(close_cached_stacks)


def get_cached_stack(manifest_path: Path | str) -> Any:
    """Return a process-local open FrameStack preserving supplied symlink/parent path and full stat fingerprint."""
    from tempest_track.contracts import resolve_local_path, validate_format
    from tempest_track.ingest import open_stack
    raw_mp = os.fspath(manifest_path)
    # Anchor relative paths without collapsing `..` lexically before parent symlinks.
    mp = Path(raw_mp) if os.path.isabs(raw_mp) else Path(os.path.join(os.getcwd(), raw_mp))
    mp_key = str(mp)
    try:
        m_fp = _stat_fp(mp)
        man = validate_format("manifest", mp)
        ap = resolve_local_path(man["source"]["path"], mp)
        a_fp = _stat_fp(ap)
        ft_rel = man["timing"].get("frame_times_npy")
        if ft_rel:
            ftp = resolve_local_path(ft_rel, mp)
            ft_fp: tuple[str, tuple[int, int, int, int, int]] | None = (str(ftp), _stat_fp(ftp))
        else:
            ft_fp = None
    except Exception:
        _evict_cached_stack(mp_key)
        raise
    fp = (m_fp, str(ap), a_fp, ft_fp)
    if (cur := _STACK_CACHE.get(mp_key)) is not None and cur[0] == fp:
        return cur[1]
    _evict_cached_stack(mp_key)
    st = open_stack(mp)
    st.__enter__()
    _STACK_CACHE[mp_key] = (fp, st)
    return st


@contextmanager
def worker_pool(max_workers: int) -> Iterator[ProcessPoolExecutor]:
    """Yield a spawned ProcessPoolExecutor with BLAS and OpenMP threads pinned to 1."""
    global _ENV_REFCOUNT, _SAVED_THREAD_ENV
    with _ENV_LOCK:
        if _ENV_REFCOUNT == 0:
            _SAVED_THREAD_ENV = {k: os.environ.get(k) for k in THREAD_ENV}
            for k in THREAD_ENV:
                os.environ[k] = "1"
        _ENV_REFCOUNT += 1
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx, initializer=_worker_init) as ex:
            yield ex
    finally:
        with _ENV_LOCK:
            _ENV_REFCOUNT -= 1
            if _ENV_REFCOUNT == 0 and _SAVED_THREAD_ENV is not None:
                for k, v in _SAVED_THREAD_ENV.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                _SAVED_THREAD_ENV = None


def map_pool(fn: Callable[[T], R], tasks: Iterable[T], max_workers: int) -> list[R]:
    """Run fn across spawned workers with BLAS and OpenMP threads pinned to 1."""
    with worker_pool(max_workers) as ex:
        return list(ex.map(fn, tasks))

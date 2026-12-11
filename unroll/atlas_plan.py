import bisect
import ctypes as ct
import itertools
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np


def positions(begin, end, tile, step):
    last = max(begin, end - tile)
    return sorted(set(range(begin, last + 1, step)) | {last})


def intersect(a, b):
    return tuple(
        (max(lo, l), min(hi, h)) for (lo, hi), (l, h) in zip(a, b, strict=True)
    )


def relative(box, origin):
    return tuple(slice(lo - o, hi - o) for (lo, hi), o in zip(box, origin, strict=True))


def trace_tiles(unit):
    for core in itertools.product(
        *(
            range(lo, hi, size)
            for (lo, hi), size in zip(unit, (160, 480, 480), strict=True)
        )
    ):
        yield tuple(
            (max(lo, start - 20), min(hi, start + size + 20))
            for (lo, hi), start, size in zip(unit, core, (160, 480, 480), strict=True)
        )


def masked(mask, box):
    return mask[
        tuple(
            slice(min(lo // 16, n - 1), min((hi - 1) // 16, n - 1) + 1)
            for (lo, hi), n in zip(box, mask.shape, strict=True)
        )
    ].any()


def chunks_for(box, chunks):
    return itertools.product(
        *(
            range(lo // n, (hi - 1) // n + 1)
            for (lo, hi), n in zip(box, chunks, strict=True)
        )
    )


class CT:
    def __init__(self, library, url, workers):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.hx_ct_open.argtypes = (ct.c_char_p, ct.c_int)
        self.lib.hx_ct_open.restype = ct.c_void_p
        self.lib.hx_ct_info.argtypes = (ct.c_void_p,) * 4
        self.lib.hx_ct_read.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p)
        self.lib.hx_ct_region.argtypes = (ct.c_void_p,) * 6
        self.lib.hx_ct_close.argtypes = (ct.c_void_p,)
        self.lib.hx_ct_close.restype = None
        self.handle = self.lib.hx_ct_open(url.encode(), workers)
        if not self.handle:
            raise ValueError(f"cannot open CT at {url}")
        shape = (ct.c_int64 * 3)()
        self.chunk = (ct.c_int32 * 3)()
        fill = ct.c_uint8()
        self.lib.hx_ct_info(self.handle, shape, self.chunk, ct.byref(fill))
        self.shape = tuple(shape)
        self.read_group = min(workers * 2, 64, (256 << 20) // math.prod(self.chunk))
        self.store = {}
        self.count = Counter()
        self.fetched = 0

    def close(self):
        self.lib.hx_ct_close(self.handle)
        self.handle = None

    def plan(self, keys, mask):
        self.omit = set()
        for key in keys:
            for k in chunks_for(key, self.chunk):
                if k in self.omit:
                    continue
                if k not in self.count:
                    bounds = tuple(
                        (i * n, min((i + 1) * n, hi))
                        for i, n, hi in zip(k, self.chunk, self.shape, strict=True)
                    )
                    if not masked(mask, bounds):
                        self.omit.add(k)
                        continue
                self.count[k] += 1
        self.upcoming = deque(self.count)
        self.ahead = set()

    def prepare(self, keys, output):
        covered = [list(chunks_for(key, self.chunk)) for key in keys]
        self.ahead.difference_update(*covered)
        needed = dict.fromkeys(
            k for group in covered for k in group if k not in self.store and k not in self.omit
        )
        while needed and len(needed) < self.read_group and len(self.ahead) < self.read_group and self.upcoming:
            key = self.upcoming.popleft()
            if key in self.count and key not in self.store and key not in needed:
                self.ahead.add(key)
                needed[key] = None
        missing = list(needed)
        for i in range(0, len(missing), 64):
            batch = missing[i : i + 64]
            indices = np.array(batch, dtype=np.int32)
            blocks = np.empty((len(batch), *self.chunk), dtype=np.uint8)
            if self.lib.hx_ct_read(
                self.handle, indices.ctypes.data, len(batch), blocks.ctypes.data
            ):
                raise OSError("failed to decode CT chunks")
            self.fetched += len(batch)
            for key, block in zip(batch, blocks, strict=True):
                self.store[key] = block.copy() if key in self.ahead or self.count[key] > 1 else block
        valid = []
        triple = ct.c_int32 * 3
        for key, group in zip(keys, covered, strict=True):
            ptrs = (ct.c_void_p * len(group))(
                *(self.store[k].ctypes.data if k in self.store else None for k in group)
            )
            start = triple(
                *(lo % side for (lo, _), side in zip(key, self.chunk, strict=True))
            )
            extent = triple(*(hi - lo for lo, hi in key))
            any_ct = self.lib.hx_ct_region(
                self.chunk,
                start,
                extent,
                triple(*output.shape[1:]),
                ptrs,
                output[len(valid)].ctypes.data,
            )
            if any_ct < 0:
                raise ValueError("invalid CT crop")
            if any_ct:
                valid.append(key)
            for k in group:
                if k in self.omit:
                    continue
                self.count[k] -= 1
                if not self.count[k]:
                    del self.store[k]
                    del self.count[k]
        return valid

"""A minimal packed-bytes format for random access to many small blobs (encoded images).

<dir>/<name>.bin       all blobs concatenated
<dir>/<name>.idx.npy   int64 offsets, length N+1
<dir>/<name>.meta.pkl  per-sample metadata (list or array of length N)
"""
import pickle
from pathlib import Path

import numpy as np


class PackedWriter:
    def __init__(self, directory, name):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._tmp = self.dir / f"{name}.bin.partial"
        self._f = open(self._tmp, "wb")
        self.offsets = [0]
        self.meta = []

    def add(self, blob: bytes, meta):
        self._f.write(blob)
        self.offsets.append(self.offsets[-1] + len(blob))
        self.meta.append(meta)

    def __len__(self):
        return len(self.meta)

    def close(self):
        self._f.close()
        np.save(self.dir / f"{self.name}.idx.npy", np.asarray(self.offsets, dtype=np.int64))
        with open(self.dir / f"{self.name}.meta.pkl", "wb") as f:
            pickle.dump(self.meta, f, protocol=pickle.HIGHEST_PROTOCOL)
        self._tmp.rename(self.dir / f"{self.name}.bin")  # .bin appears last: marks the split complete


def packed_exists(directory, name):
    d = Path(directory)
    return all((d / f"{name}{s}").exists() for s in (".bin", ".idx.npy", ".meta.pkl"))


class PackedReader:
    """Picklable reader; the memmap is opened lazily in each DataLoader worker."""

    def __init__(self, directory, name):
        self.path = Path(directory) / f"{name}.bin"
        self.offsets = np.load(Path(directory) / f"{name}.idx.npy")
        with open(Path(directory) / f"{name}.meta.pkl", "rb") as f:
            self.meta = pickle.load(f)
        self._mm = None

    def __len__(self):
        return len(self.offsets) - 1

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_mm"] = None
        return s

    def blob(self, i) -> bytes:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm[self.offsets[i]:self.offsets[i + 1]].tobytes()

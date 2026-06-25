"""Local in-process Mooncake stand-ins for mooncake_dataproto smoke tests.

Used when Mooncake remote tensor helpers (Mooncake#2050) are not installed.
Production deployments should use the real ``mooncake.dataproto_transfer`` package.

When Ray is initialized, ``setup_dummy`` uses a named Ray actor so rollout and
training workers on different processes can share the same in-memory blob store.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_DUMMY_STORE_ACTOR_NAME = "vime_mooncake_inmemory_store"


class InMemoryMooncakeStore:
    def __init__(self) -> None:
        self._blobs: dict[str, memoryview] = {}

    def get_hostname(self) -> str:
        return "localhost"

    def register_buffer(self, ptr: int, size: int) -> int:
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        return 0

    def put_from(self, key: str, buffer_ptr: int, size: int, config: Any = None) -> int:
        raw = (ctypes.c_ubyte * size).from_address(buffer_ptr)
        self._blobs[key] = memoryview(bytearray(raw))
        return 0

    def get_into(self, key: str, ptr: int, size: int) -> int:
        blob = self._blobs[key]
        if len(blob) != size:
            raise RuntimeError(f"get_into size mismatch for {key}: expected {size}, got {len(blob)}")
        ctypes.memmove(ptr, ctypes.addressof((ctypes.c_ubyte * size).from_buffer(blob)), size)
        return size

    def get_tensor_dim_selection_into(
        self,
        key: str,
        ptr: int,
        size: int,
        shape: list[int],
        dtype: str,
        dim: int,
        selections: list[tuple[int, int]],
        data_offset: int = 0,
    ) -> int:
        del dim, selections, data_offset
        full = self._tensor_from_key(key, shape, dtype)
        required = int(np.prod(shape, dtype=np.int64)) * full.element_size()
        if required != size:
            raise RuntimeError(f"selection size mismatch for {key}: expected {size}, got {required}")
        ctypes.memmove(ptr, full.numpy().ctypes.data, size)
        return size

    def remove(self, key: str, force: bool = True) -> int:
        del force
        self._blobs.pop(key, None)
        return 0

    def _tensor_from_key(self, key: str, shape: list[int], dtype: str) -> torch.Tensor:
        dtype_name = str(dtype).removeprefix("torch.").lower()
        torch_dtype = getattr(torch, dtype_name)
        count = int(np.prod(shape, dtype=np.int64))
        blob = self._blobs[key]
        return torch.frombuffer(blob, dtype=torch_dtype, count=count).reshape(shape).clone()


def create_shared_dummy_store():
    """Return a store visible to all Ray workers (for disaggregated smoke tests)."""
    import ray

    try:
        actor = ray.get_actor(_DUMMY_STORE_ACTOR_NAME)
    except ValueError:
        actor = _InMemoryMooncakeStoreActor.options(name=_DUMMY_STORE_ACTOR_NAME).remote()
    return RayProxiedInMemoryMooncakeStore(actor)


class RayProxiedInMemoryMooncakeStore:
    """Client wrapper that forwards Mooncake store ops to a Ray actor."""

    def __init__(self, actor: Any) -> None:
        self._actor = actor

    def get_hostname(self) -> str:
        import ray

        return ray.get(self._actor.get_hostname.remote())

    def register_buffer(self, ptr: int, size: int) -> int:
        del ptr, size
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        del ptr
        return 0

    def put_from(self, key: str, buffer_ptr: int, size: int, config: Any = None) -> int:
        import ray

        raw = bytes((ctypes.c_ubyte * size).from_address(buffer_ptr))
        return ray.get(self._actor.put_from_bytes.remote(key, raw, config))

    def get_into(self, key: str, ptr: int, size: int) -> int:
        import ray

        data = ray.get(self._actor.get_bytes.remote(key))
        if len(data) != size:
            raise RuntimeError(f"get_into size mismatch for {key}: expected {size}, got {len(data)}")
        ctypes.memmove(ptr, (ctypes.c_ubyte * size).from_buffer_copy(data), size)
        return size

    def get_tensor_dim_selection_into(
        self,
        key: str,
        ptr: int,
        size: int,
        shape: list[int],
        dtype: str,
        dim: int,
        selections: list[tuple[int, int]],
        data_offset: int = 0,
    ) -> int:
        import ray

        data = ray.get(
            self._actor.get_tensor_bytes.remote(key, shape, dtype, dim, selections, data_offset)
        )
        if len(data) != size:
            raise RuntimeError(f"selection size mismatch for {key}: expected {size}, got {len(data)}")
        ctypes.memmove(ptr, (ctypes.c_ubyte * size).from_buffer_copy(data), size)
        return size

    def remove(self, key: str, force: bool = True) -> int:
        import ray

        del force
        return ray.get(self._actor.remove.remote(key))


def _try_create_ray_shared_dummy_store() -> RayProxiedInMemoryMooncakeStore | None:
    try:
        import ray
    except ImportError:
        return None
    if not ray.is_initialized():
        return None
    return create_shared_dummy_store()


@dataclass(frozen=True)
class TensorFieldRef:
    key: str
    shape: tuple[int, ...]
    dtype: str
    data_offset: int = 0


@dataclass
class _ReadRequest:
    name: str
    ref: TensorFieldRef
    dim: int = 0

    def output_nbytes(self) -> int:
        dtype_name = str(self.ref.dtype).removeprefix("torch.").lower()
        torch_dtype = getattr(torch, dtype_name)
        return int(np.prod(self.ref.shape, dtype=np.int64)) * torch_dtype.itemsize

    def output_shape(self) -> tuple[int, ...]:
        return tuple(self.ref.shape)

    def store_selections(self) -> list[tuple[int, int]]:
        return []


class RemoteTensorBatch:
    def __init__(self, fields: dict[str, TensorFieldRef], batch_size: int) -> None:
        self.fields = fields
        self.batch_size = batch_size

    def __len__(self) -> int:
        return self.batch_size

    def keys(self) -> list[str]:
        return list(self.fields.keys())

    def read_requests(self, fields: list[str] | None = None) -> list[_ReadRequest]:
        selected = self.keys() if fields is None else fields
        return [_ReadRequest(name=name, ref=self.fields[name]) for name in selected]


def normalize_dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def payload_to_buffer(tensor: torch.Tensor) -> tuple[memoryview, memoryview, int]:
    arr = tensor.numpy()
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    view = memoryview(arr)
    return view, view, 0


class _BufferLease:
    def __init__(self, size: int) -> None:
        self._buf = bytearray(size)
        self._view = memoryview(self._buf)
        self._c_buf = (ctypes.c_ubyte * size).from_buffer(self._view)

    @property
    def ptr(self) -> int:
        return ctypes.addressof(self._c_buf)

    @property
    def size(self) -> int:
        return len(self._buf)

    @property
    def buffer(self) -> memoryview:
        return self._view

    def view_region(self) -> _BufferLease:
        return self

    def release(self) -> None:
        self._c_buf = None
        self._view.release()


class _RegisteredBufferPool:
    def __init__(self) -> None:
        self._leases: list[_BufferLease] = []

    def acquire(self, size: int) -> _BufferLease:
        lease = _BufferLease(size)
        self._leases.append(lease)
        return lease


_POOLS: dict[int, _RegisteredBufferPool] = {}


def get_registered_buffer_pool(store: Any) -> _RegisteredBufferPool:
    pool = _POOLS.get(id(store))
    if pool is None:
        pool = _RegisteredBufferPool()
        _POOLS[id(store)] = pool
    return pool


try:
    import ray

    @ray.remote(num_cpus=0)
    class _InMemoryMooncakeStoreActor:
        def __init__(self) -> None:
            self._store = InMemoryMooncakeStore()

        def get_hostname(self) -> str:
            return self._store.get_hostname()

        def put_from_bytes(self, key: str, data: bytes, config: Any = None) -> int:
            buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
            return self._store.put_from(key, ctypes.addressof(buf), len(data), config)

        def get_bytes(self, key: str) -> bytes:
            return bytes(self._store._blobs[key])

        def get_tensor_bytes(
            self,
            key: str,
            shape: list[int],
            dtype: str,
            dim: int,
            selections: list[tuple[int, int]],
            data_offset: int,
        ) -> bytes:
            del dim, selections, data_offset
            tensor = self._store._tensor_from_key(key, shape, dtype)
            return tensor.numpy().tobytes()

        def remove(self, key: str) -> int:
            return self._store.remove(key, True)

except ImportError:
    pass

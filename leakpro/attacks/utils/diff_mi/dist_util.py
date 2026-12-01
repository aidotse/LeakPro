#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#

"""Helpers for distributed training."""

import io
import os
import socket
from typing import Iterable

import blobfile as bf
import torch as th
import torch.distributed as dist

from leakpro.utils.device import get_device

try:
    from mpi4py import MPI
except Exception:  # pragma: no cover - optional dependency
    MPI = None

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 1


def setup_dist() -> None:
    """Set up a distributed process group."""
    if dist.is_initialized():
        return
    if MPI is None:
        return

    comm = MPI.COMM_WORLD
    backend = "gloo" if not th.cuda.is_available() else "nccl"
    hostname = "localhost" if backend == "gloo" else socket.gethostbyname(socket.getfqdn().split(".")[0])
    os.environ["MASTER_ADDR"] = comm.bcast(hostname, root=0)
    os.environ["RANK"] = str(comm.rank)
    os.environ["WORLD_SIZE"] = str(comm.size)

    port = comm.bcast(_find_free_port(), root=0)
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=backend, init_method="env://")


def dev() -> th.device:
    """Get the device to use for torch.distributed."""
    device = get_device()
    if device.type == "cuda":
        if MPI is not None:
            return th.device(f"cuda:{MPI.COMM_WORLD.Get_rank() % GPUS_PER_NODE}")
        if dist.is_initialized():
            return th.device(f"cuda:{th.cuda.current_device()}")
        return th.device("cuda:0")
    if device.type == "hpu" and MPI is not None and MPI.COMM_WORLD.Get_size() > 1:
        # Unlike the CUDA branch above, plain torch.device("hpu") carries no
        # per-rank index, so every MPI rank would silently collide on the same
        # physical card instead of getting its own. Fail loudly rather than
        # let multiple ranks train against one device.
        raise NotImplementedError(
            "Multi-rank distributed training is not supported on HPU: every MPI "
            "rank would collide on the same device. Run with a single rank "
            "(WORLD_SIZE=1), or add per-rank HPU device selection before enabling "
            "multi-rank here.",
        )
    return device


def load_state_dict(path: str, **kwargs: object) -> object:
    """Load a PyTorch file without redundant fetches across MPI ranks.

    Always ``weights_only=True``: model and optimizer state dicts load fine that way, and anything
    else in the file (a pickled class, a ``__reduce__`` payload) is rejected instead of executed.
    """
    if kwargs.pop("weights_only", True) is not True:
        raise ValueError("dist_util.load_state_dict only loads with weights_only=True")
    if MPI is None:
        return th.load(path, weights_only=True, **kwargs)
    chunk_size = 2 ** 30  # MPI has a relatively small size limit
    if MPI.COMM_WORLD.Get_rank() == 0:
        with bf.BlobFile(path, "rb") as f:
            data = f.read()
        num_chunks = len(data) // chunk_size
        if len(data) % chunk_size:
            num_chunks += 1
        MPI.COMM_WORLD.bcast(num_chunks)
        for i in range(0, len(data), chunk_size):
            MPI.COMM_WORLD.bcast(data[i : i + chunk_size])
    else:
        num_chunks = MPI.COMM_WORLD.bcast(None)
        data = bytes()
        for _ in range(num_chunks):
            data += MPI.COMM_WORLD.bcast(None)

    return th.load(io.BytesIO(data), weights_only=True, **kwargs)


def get_rank() -> int:
    """Get the current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    if MPI is not None:
        return MPI.COMM_WORLD.Get_rank()
    return 0


def get_world_size() -> int:
    """Get the world size for distributed training."""
    if dist.is_initialized():
        return dist.get_world_size()
    if MPI is not None:
        return MPI.COMM_WORLD.Get_size()
    return 1


def barrier() -> None:
    """Synchronize processes if distributed is initialized."""
    if dist.is_initialized():
        dist.barrier()


def sync_params(params: Iterable[th.Tensor]) -> None:
    """Synchronize a sequence of Tensors across ranks from rank 0."""
    if not dist.is_initialized() or get_world_size() <= 1:
        return
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port() -> int:
    s = None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        if s is not None:
            s.close()

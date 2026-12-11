"""Python-owned Aravis receive buffers that NumPy can view without copying."""
import atexit
import logging
import threading

import gi
import numpy as np

gi.require_version("Aravis", "0.8")
from gi.repository import Aravis


# Pools whose memory a stream's receive thread may still fill. Holding them here keeps
# that memory alive even if a camera is dropped without stopping its stream.
_ATTACHED = set()


@atexit.register
def _close_attached_pools():
    # Interpreter teardown would otherwise free the blocks under running receive threads.
    for pool in list(_ATTACHED):
        stream = pool._stream
        try:
            pool.close()
            if stream is not None:
                stream.start_thread()  # Left idle, as after a ROI change, for Aravis to finalize.
        except Exception:
            logging.getLogger(__name__).exception("Could not empty a zero-copy stream at exit")


def check_zero_copy_support():
    """Raise RuntimeError unless Aravis.Buffer.new accepts the address of Python-owned memory.

    Whether Aravis then receives into that memory can only be seen on a filled buffer,
    so the camera checks the first frame of every pool.
    """
    probe = np.empty(64, dtype=np.uint8)
    try:
        Aravis.Buffer.new(probe.nbytes, probe.ctypes.data)
    except Exception as exc:
        raise RuntimeError(f"Aravis.Buffer.new rejected a preallocated address: {exc}") from exc


class _Lease:
    """Owns one frame's pixels. Dropping the last view of the frame returns its buffer."""

    __slots__ = ("__array_interface__", "_pool", "_buffer", "_block")

    def __init__(self, block, shape, dtype):
        self._pool = None  # Set once the frame exists. Until then the caller still owns the buffer.
        dtype = np.dtype(dtype)
        if shape[0] * shape[1] * dtype.itemsize > block.nbytes:
            raise ValueError(f"A {shape[0]}x{shape[1]} {dtype} image does not fit "
                             f"in a {block.nbytes}-byte receive buffer")
        self._block = block
        self.__array_interface__ = {"version": 3, "shape": shape, "typestr": dtype.str,
                                    "data": (block.ctypes.data, True)}  # True: read-only

    def __del__(self):
        pool = self._pool
        if pool is not None:
            pool._give_back(self._buffer)


class ReceiveBufferPool:
    """The receive buffers of one stream configuration, each backed by a NumPy block.

    A frame leases its buffer. The buffer stays out of the stream, so Aravis cannot
    refill it, until every view of the frame is gone, on whichever thread that happens.
    close() retires the pool. Buffers released afterwards are dropped and can never
    reach a stream that has since been resized.
    """

    def __init__(self, stream, payload, count, new_buffer=Aravis.Buffer.new):
        self.payload = payload
        self.held = self.peak_held = 0
        self.verified = False  # Set once a received frame is seen in the memory supplied here.
        # Reentrant: the garbage collector can finalize a lease on a thread that is already inside.
        self._lock = threading.RLock()
        self._stream = stream  # None once retired.
        self._blocks = {}
        _ATTACHED.add(self)
        for _ in range(count):
            block = np.empty(payload, dtype=np.uint8)
            buffer = new_buffer(payload, block.ctypes.data)
            self._blocks[buffer] = block
            stream.push_buffer(buffer)  # Straight away: the receive thread may already be running.

    def block(self, buffer):
        """The bytes Aravis fills for this buffer, or None if the pool does not own it."""
        return self._blocks.get(buffer)

    def lease(self, buffer, block, shape, dtype):
        """Return a read-only, C-contiguous image over the start of a popped buffer and its block."""
        lease = _Lease(block, shape, dtype)
        frame = np.asarray(lease)
        with self._lock:
            self.held += 1
            self.peak_held = max(self.peak_held, self.held)
            # Armed last: after any earlier error the caller still recycles the buffer.
            lease._buffer, lease._pool = buffer, self
        return frame

    def recycle(self, buffer):
        """Return a popped buffer that no frame views."""
        with self._lock:
            if self._stream is not None and buffer in self._blocks:
                self._stream.push_buffer(buffer)

    def _give_back(self, buffer):
        with self._lock:
            self.held -= 1
            if self._stream is not None:
                self._stream.push_buffer(buffer)

    def close(self):
        """Stop the receive thread and empty the stream. Leased frames stay readable."""
        with self._lock:
            # Retire first: a frame released from here on must not re-enter the stream.
            stream, self._stream = self._stream, None
        if stream is None:
            return
        stream.stop_thread(True)
        # Nothing can write into the blocks now. Each leased frame keeps its own block.
        self._blocks = {}
        _ATTACHED.discard(self)

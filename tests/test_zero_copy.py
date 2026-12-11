import ctypes
from functools import partial
import gc
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

from click.testing import CliRunner
import numpy as np
import zmq

from cammy.camera import buffers
from cammy.camera.aravis import Aravis, AravisCamera, acquisition_loop
from cammy.camera.buffers import ReceiveBufferPool, check_zero_copy_support
from cammy.cli import ZERO_COPY_SPARE_BUFFERS, check_zero_copy_buffers, cli
from cammy.record.video import RawVideoRecorder


def wait_until(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


class FakeStream:
    """Records stream calls in order. A pushed buffer is free to be delivered again."""

    def __init__(self):
        self.calls = []
        self.free = []
        self.completed = []
        self.on_stop = None

    def push_buffer(self, buffer):
        self.calls.append(("push", buffer, threading.current_thread()))
        self.free.append(buffer)

    def timeout_pop_buffer(self, timeout=0):
        return self.completed.pop(0) if self.completed else None

    try_pop_buffer = timeout_pop_buffer

    def stop_thread(self, delete_buffers):
        if self.on_stop is not None:
            self.on_stop()
        self.calls.append(("stop", delete_buffers))
        if delete_buffers:
            self.free.clear()
            self.completed.clear()

    def start_thread(self):
        self.calls.append(("start",))

    def get_n_buffers(self):
        return len(self.free), len(self.completed)

    def pushes(self, buffer=None):
        return sum(1 for call in self.calls if call[0] == "push" and buffer in (None, call[1]))


def mock_buffer(size, address):
    buffer = Mock(name="ArvBuffer")
    buffer.get_status.return_value = Aravis.BufferStatus.SUCCESS
    buffer.get_image_pixel_format.return_value = Aravis.PIXEL_FORMAT_MONO_8
    buffer.get_image_padding.return_value = (0, 0)
    # Aravis's own snapshot of the buffer: a copy of whatever the block holds.
    buffer.get_data.side_effect = lambda: ctypes.string_at(address, size)
    return buffer


def snapshot_count(camera):
    return sum(buffer.get_data.call_count for buffer in camera._pool._blocks)


def bare_camera(stream, payload, count, zero_copy=True):
    camera = AravisCamera.__new__(AravisCamera)
    camera.id = "mock"
    camera.logger = logging.getLogger("test-zero-copy")
    camera.zero_copy = zero_copy
    camera.buffer_size = count
    camera.stream = stream
    camera.camera = Mock()
    camera.camera.get_payload.return_value = payload
    camera.camera.get_region.return_value = (0, 0, 4, 3)
    camera._frame_id_modulus = None
    camera._last_frame_id = None
    camera._last_framegrab = [np.nan]
    camera._tick_frequency = 1e9
    camera.fps = np.nan
    camera.frame_count = camera.missed_frames = camera.total_frames = 0
    camera._spoof_cameras = []
    camera.display_frame = (None, None)
    return camera


class MockBufferCase(unittest.TestCase):
    def make_camera(self, payload=12, count=3):
        camera = bare_camera(FakeStream(), payload, count)
        self.allocate(camera)
        return camera

    def allocate(self, camera):
        with patch("cammy.camera.aravis.ReceiveBufferPool", partial(ReceiveBufferPool, new_buffer=mock_buffer)):
            camera._allocate_stream_buffers()
        self.addCleanup(camera._pool.close)

    def deliver(self, camera, pixels, *, frame_id=1, timestamp=0, padding=0, status=Aravis.BufferStatus.SUCCESS,
                pixel_format=None, pool=None):
        """Fill the next free buffer as Aravis would and queue it for the reader."""
        buffer = camera.stream.free.pop(0)
        pixels = np.asarray(pixels)
        height, width = pixels.shape
        block = (pool or camera._pool).block(buffer)
        rows = np.zeros((height, width * pixels.itemsize + padding), dtype=np.uint8)
        rows[:, :width * pixels.itemsize] = pixels.view(np.uint8).reshape(height, -1)
        block[:rows.size] = rows.ravel()
        if pixel_format is None:
            pixel_format = Aravis.PIXEL_FORMAT_MONO_8 if pixels.dtype == np.uint8 else Aravis.PIXEL_FORMAT_MONO_16
        buffer.get_image_pixel_format.return_value = pixel_format
        buffer.get_image_height.return_value = height
        buffer.get_image_width.return_value = width
        buffer.get_image_padding.return_value = (padding, 0)
        buffer.get_status.return_value = status
        buffer.get_frame_id.return_value = frame_id
        buffer.get_timestamp.return_value = timestamp
        buffer.get_system_timestamp.return_value = timestamp + 5
        camera.stream.completed.append(buffer)
        return buffer


class BufferLifetimeTests(MockBufferCase):
    def test_frame_views_the_receive_buffer_for_every_supported_format(self):
        for pixel_format, dtype in [
            (Aravis.PIXEL_FORMAT_MONO_8, np.uint8),
            (Aravis.PIXEL_FORMAT_MONO_12, np.uint16),
            (Aravis.PIXEL_FORMAT_MONO_16, np.uint16),
            (Aravis.PIXEL_FORMAT_COORD3D_C_16, np.uint16),
        ]:
            with self.subTest(pixel_format=pixel_format):
                expected = np.arange(12, dtype=dtype).reshape(3, 4)
                camera = self.make_camera(payload=expected.nbytes)
                buffer = self.deliver(camera, expected, pixel_format=pixel_format)
                frame, _ = camera.try_pop_frame()
                np.testing.assert_array_equal(frame, expected)
                self.assertEqual(frame.dtype, dtype)
                self.assertTrue(frame.flags.c_contiguous)
                self.assertFalse(frame.flags.writeable)
                with self.assertRaises(ValueError):
                    frame[0, 0] = 1
                self.assertTrue(np.shares_memory(frame, camera._pool.block(buffer)))
                # What Aravis writes next would show through, so the buffer must stay out of the stream.
                camera._pool.block(buffer)[:dtype().itemsize] = 255
                self.assertEqual(frame[0, 0], np.iinfo(dtype).max)
                self.assertEqual(camera.stream.pushes(buffer), 1)  # Only the initial push.

    def test_only_the_first_frame_of_a_pool_is_compared_with_a_snapshot(self):
        camera = self.make_camera()
        self.assertFalse(camera._pool.verified)
        for frame_id in range(1, 6):
            self.deliver(camera, np.full((3, 4), frame_id, dtype=np.uint8), frame_id=frame_id)
            frame, _ = camera.try_pop_frame()
            self.assertEqual(int(frame[2, 3]), frame_id)
            self.assertTrue(camera._pool.verified)
            self.assertEqual(snapshot_count(camera), 1)

    def test_falls_back_to_copying_if_aravis_did_not_receive_into_the_supplied_memory(self):
        camera = self.make_camera(count=2)
        pool = camera._pool
        received = [np.full((3, 4), value, dtype=np.uint8) for value in (7, 8, 9)]
        with self.assertLogs("test-zero-copy", level="ERROR") as logs:
            for frame_id, pixels in enumerate(received, start=1):
                buffer = self.deliver(camera, np.zeros((3, 4), dtype=np.uint8), frame_id=frame_id, pool=pool)
                # The binding kept its own allocation: the supplied block never sees the pixels.
                buffer.get_data.side_effect = None
                buffer.get_data.return_value = pixels.tobytes()
                frame, timestamps = camera.try_pop_frame()
                np.testing.assert_array_equal(frame, pixels)
                self.assertFalse(np.shares_memory(frame, pool.block(buffer)))
                self.assertEqual(timestamps["frame_id"], frame_id)
                # Each buffer goes straight back, exactly once, as in the copying reader.
                self.assertEqual(camera.stream.pushes(buffer), 2 + (frame_id == 3))
                self.assertEqual(camera.stream.free.count(buffer), 1)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Copying frames instead", logs.output[0])
        self.assertFalse(camera.zero_copy)
        self.assertIsNone(camera._pool)
        self.assertEqual(pool.held, 0)
        self.assertEqual((camera.frame_count, camera.missed_frames), (3, 0))
        # The stream still fills the pool's buffers, so their memory stays pinned.
        self.assertIn(pool, buffers._ATTACHED)

    def test_buffer_returns_once_after_the_last_view_is_dropped(self):
        camera = self.make_camera()
        buffer = self.deliver(camera, np.arange(12, dtype=np.uint8).reshape(3, 4))
        frame, _ = camera.try_pop_frame()
        views = {
            "slice": frame[1:, ::2],
            "transpose": frame.T,
            "memoryview": memoryview(frame),
            "frombuffer": np.frombuffer(frame, dtype=np.uint8),
            "preview tuple": (frame, {"frame_id": 1}),
        }
        del frame
        gc.collect()
        self.assertEqual(camera._pool.held, 1)
        for name in list(views):
            self.assertEqual(camera.stream.pushes(buffer), 1, f"returned before dropping the {name}")
            self.assertNotIn(buffer, camera.stream.free)
            del views[name]
        self.assertEqual(camera.stream.pushes(buffer), 2)
        self.assertEqual((camera._pool.held, camera._pool.peak_held), (0, 1))

    def test_each_held_frame_keeps_its_own_buffer_until_dropped(self):
        camera = self.make_camera(count=3)
        frames = []
        for i in range(3):
            self.deliver(camera, np.full((3, 4), i, dtype=np.uint8), frame_id=i + 1)
            frames.append(camera.try_pop_frame()[0])
        self.assertEqual(camera.stream.get_n_buffers(), (0, 0))
        self.assertEqual((camera._pool.held, camera.stream.pushes()), (3, 3))
        self.assertEqual([int(f[0, 0]) for f in frames], [0, 1, 2])
        middle = frames.pop(1)
        owner = next(b for b in camera._pool._blocks if np.shares_memory(middle, camera._pool.block(b)))
        del middle
        self.assertEqual(camera.stream.free, [owner])
        self.assertEqual(camera._pool.held, 2)
        # The freed buffer carries the next frame without touching the two still held.
        self.deliver(camera, np.full((3, 4), 9, dtype=np.uint8), frame_id=4)
        frames.append(camera.try_pop_frame()[0])
        self.assertEqual([int(f[0, 0]) for f in frames], [0, 2, 9])
        self.assertEqual(camera._pool.peak_held, 3)

    def test_release_on_another_thread_returns_the_buffer(self):
        camera = self.make_camera()
        buffer = self.deliver(camera, np.zeros((3, 4), dtype=np.uint8))
        holder = [camera.try_pop_frame()[0]]
        worker = threading.Thread(target=holder.clear)
        worker.start()
        worker.join()
        self.assertEqual(camera.stream.calls[-1], ("push", buffer, worker))

    def test_trailing_chunk_bytes_are_excluded_without_copying(self):
        camera = self.make_camera(payload=12 + 5)
        buffer = self.deliver(camera, np.arange(12, dtype=np.uint8).reshape(3, 4))
        frame, _ = camera.try_pop_frame()
        self.assertEqual(frame.shape, (3, 4))
        self.assertEqual(frame.tobytes(), bytes(range(12)))
        self.assertTrue(np.shares_memory(frame, camera._pool.block(buffer)))

    def test_padded_rows_reach_consumers_as_contiguous_pixels_and_free_the_buffer(self):
        for dtype in (np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                pixels = np.arange(6, dtype=dtype).reshape(2, 3) + 1
                camera = self.make_camera(payload=2 * (pixels.itemsize * 3 + 2))
                with self.assertLogs("test-zero-copy", level="WARNING") as logs:
                    for frame_id in (1, 2):
                        buffer = self.deliver(camera, pixels, padding=2, frame_id=frame_id)
                        frame, _ = camera.try_pop_frame()
                        np.testing.assert_array_equal(frame, pixels)
                        self.assertTrue(frame.flags.c_contiguous)
                        self.assertEqual(frame.tobytes(), pixels.tobytes())
                        self.assertFalse(np.shares_memory(frame, camera._pool.block(buffer)))
                        # The copy owns its pixels, so the buffer is back before the frame is dropped.
                        self.assertEqual(camera.stream.pushes(buffer), 2)
                        self.assertEqual(camera._pool.held, 0)
                        buffer.get_data.assert_not_called()  # One copy, straight from the receive memory.
                self.assertEqual(len(logs.output), 1, "The padding fallback is reported once")
                self.assertIn("2 padding bytes", logs.output[0])

    def test_every_error_path_returns_the_buffer_exactly_once(self):
        pixels = np.zeros((3, 4), dtype=np.uint8)
        cases = {
            "incomplete": (dict(status=Aravis.BufferStatus.TIMEOUT), None),
            "unknown status": (dict(status=Aravis.BufferStatus.FILLING), RuntimeError),
            "unsupported format": (dict(pixel_format=0), RuntimeError),
            "timestamp failure": ({}, OSError),
        }
        for name, (options, error) in cases.items():
            with self.subTest(name):
                camera = self.make_camera()
                buffer = self.deliver(camera, pixels, **options)
                if name == "timestamp failure":
                    # The frame already exists here, so its lease returns the buffer.
                    buffer.get_timestamp.side_effect = OSError("lost device")
                if error is None:
                    self.assertEqual(camera.try_pop_frame(), (None, None))
                else:
                    with self.assertRaises(error):
                        camera.try_pop_frame()
                gc.collect()
                self.assertEqual(camera.stream.pushes(buffer), 2)
                self.assertEqual(camera.stream.free.count(buffer), 1)
                self.assertEqual(camera._pool.held, 0)
                self.assertEqual((camera.frame_count, camera.total_frames), (0, 0))

    def test_image_larger_than_the_buffer_is_rejected_before_reading_outside_it(self):
        camera = self.make_camera(payload=12)
        buffer = self.deliver(camera, np.zeros((3, 4), dtype=np.uint8))
        buffer.get_image_height.return_value = 4
        with self.assertRaisesRegex(ValueError, "does not fit"):
            camera.try_pop_frame()
        self.assertEqual(camera.stream.pushes(buffer), 2)
        self.assertEqual(camera._pool.held, 0)

    def test_failure_while_creating_the_view_leaves_the_buffer_with_the_caller(self):
        camera = self.make_camera()
        buffer = self.deliver(camera, np.zeros((3, 4), dtype=np.uint8))
        with patch("cammy.camera.buffers.np.asarray", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                camera.try_pop_frame()
        gc.collect()
        self.assertEqual(camera.stream.pushes(buffer), 2)
        self.assertEqual(camera._pool.held, 0)

    def test_buffer_from_outside_the_pool_is_dropped(self):
        camera = self.make_camera()
        stranger = mock_buffer(12, 0)
        stranger.get_image_height.return_value, stranger.get_image_width.return_value = 3, 4
        camera.stream.completed.append(stranger)
        with self.assertLogs("test-zero-copy", level="WARNING"):
            self.assertEqual(camera.try_pop_frame(), (None, None))
        self.assertEqual(camera.stream.pushes(stranger), 0)
        self.assertEqual(camera._pool.held, 0)

    def test_frame_ids_timestamps_and_fps_match_the_copying_reader(self):
        deliveries = [(1, 0), (2, 10_000_000), (5, 40_000_000), (6, 50_000_000), (3, 60_000_000)]
        results = {}
        for zero_copy in (False, True):
            if zero_copy:
                camera = self.make_camera()
            else:
                camera = bare_camera(FakeStream(), 12, 3, zero_copy=False)
                for _ in range(3):
                    buffer = mock_buffer(12, 0)
                    buffer.get_data.side_effect = None
                    buffer.get_data.return_value = bytes(12)
                    camera.stream.push_buffer(buffer)
            seen = []
            for frame_id, timestamp in deliveries:
                buffer = camera.stream.free.pop(0)
                buffer.get_image_height.return_value, buffer.get_image_width.return_value = 3, 4
                buffer.get_frame_id.return_value = frame_id
                buffer.get_timestamp.return_value = timestamp
                buffer.get_system_timestamp.return_value = timestamp + 5
                camera.stream.completed.append(buffer)
                frame, timestamps = camera.try_pop_frame()
                seen.append((frame.shape, str(frame.dtype), timestamps, camera.fps))
            results[zero_copy] = (seen, camera.frame_count, camera.missed_frames, camera.total_frames)
            self.assertEqual(camera.stream.get_n_buffers(), (2 if zero_copy else 3, 0))  # One frame is still held.
        self.assertEqual(results[True], results[False])
        self.assertEqual(results[True][1:], (5, 2, 7))

    def test_stream_statistics_report_held_buffers(self):
        camera = self.make_camera(count=3)
        frames = []
        for i in range(2):
            self.deliver(camera, np.zeros((3, 4), dtype=np.uint8), frame_id=i + 1)
            frames.append(camera.try_pop_frame()[0])
        del frames[0]
        with patch.object(Aravis.Stream, "get_statistics", return_value=(2, 0, 0)), \
                self.assertLogs("test-zero-copy", level="INFO") as logs:
            camera.log_stream_statistics()
        self.assertIn("mock stream: free_buffers=2 queued_buffers=0 held_buffers=1 held_peak=2 completed=2 failures=0 "
                      "underruns=0 acquired=2 missed=0 written=0 recording_drops=0", logs.output[0])
        self.assertEqual(camera.stream.pushes(), 4)  # Sampling neither pops nor pushes.

    def test_tune_trial_reset_recycles_queued_buffers_and_keeps_the_pool(self):
        camera = self.make_camera(count=3)
        self.deliver(camera, np.zeros((3, 4), dtype=np.uint8))
        camera.display_frame = camera.try_pop_frame()
        stale = self.deliver(camera, np.ones((3, 4), dtype=np.uint8), frame_id=2)
        pool = camera._pool
        camera.reset_tune_trial(2)
        self.assertIs(camera._pool, pool)
        self.assertEqual(camera.stream.get_n_buffers(), (3, 0))
        self.assertEqual(camera.stream.pushes(stale), 2)
        self.assertEqual(pool.held, 0)


class RegionChangeTests(MockBufferCase):
    def change_region(self, camera, payload):
        def set_region(native, region):
            native.get_payload.return_value = payload

        with patch("cammy.camera.aravis.set_region", side_effect=set_region), \
                patch("cammy.camera.aravis.ReceiveBufferPool", partial(ReceiveBufferPool, new_buffer=mock_buffer)):
            camera.change_region((0, 0, 8, 3))
        self.addCleanup(camera._pool.close)

    def test_old_buffers_never_enter_the_resized_stream(self):
        camera = self.make_camera(payload=12, count=3)
        old_pool = camera._pool
        old_buffers = list(old_pool._blocks)
        for i in range(3):
            self.deliver(camera, np.arange(12, dtype=np.uint8).reshape(3, 4) + 50 * i, frame_id=i + 1)
        held, _ = camera.try_pop_frame()
        racing = [camera.try_pop_frame()]
        camera.display_frame = camera.try_pop_frame()
        snapshot = held.copy()
        self.assertEqual(old_pool.held, 3)
        # A consumer on another thread drops its frame while the stream is being stopped.
        camera.stream.on_stop = racing.clear

        self.change_region(camera, payload=24)

        kinds = [call[0] for call in camera.stream.calls]
        stop = kinds.index("stop")
        self.assertEqual(camera.stream.calls[stop], ("stop", True))
        self.assertEqual(kinds[stop:], ["stop", "push", "push", "push", "start"])
        new_buffers = list(camera._pool._blocks)
        self.assertEqual([call[1] for call in camera.stream.calls[stop + 1:-1]], new_buffers)
        self.assertFalse(set(new_buffers) & set(old_buffers))
        self.assertEqual({camera._pool.block(b).nbytes for b in new_buffers}, {24})
        self.assertEqual(camera.display_frame, (None, None))
        self.assertEqual(old_pool.held, 1)

        # The frame held across the change is still readable and was never handed back to Aravis.
        np.testing.assert_array_equal(held, snapshot)
        pushes = camera.stream.pushes()
        del held
        gc.collect()
        self.assertEqual(camera.stream.pushes(), pushes)
        self.assertEqual(old_pool.held, 0)
        self.assertEqual(sorted(map(id, camera.stream.free)), sorted(map(id, new_buffers)))
        self.assertEqual((camera._pool.held, camera._pool.peak_held), (0, 0))

    def test_closing_releases_unleased_memory_and_keeps_leased_frames_alive(self):
        camera = self.make_camera(count=3)
        pool = camera._pool
        self.assertIn(pool, buffers._ATTACHED)
        self.deliver(camera, np.arange(12, dtype=np.uint8).reshape(3, 4))
        frame, _ = camera.try_pop_frame()
        camera.discard_stream_buffers()
        self.assertIsNone(camera._pool)
        self.assertNotIn(pool, buffers._ATTACHED)
        self.assertEqual(pool._blocks, {})
        self.assertEqual(frame.tobytes(), bytes(range(12)))
        pool.close()  # Closing again must be harmless.
        self.assertEqual([call[0] for call in camera.stream.calls].count("stop"), 1)

    def test_memory_stays_pinned_if_the_stream_could_not_be_stopped(self):
        camera = self.make_camera(count=2)
        pool = camera._pool
        camera.stream.on_stop = Mock(side_effect=OSError("receive thread did not stop"))
        with self.assertRaises(OSError):
            camera.discard_stream_buffers()
        # The stream may still fill these blocks, so they must outlive the camera.
        self.assertIn(pool, buffers._ATTACHED)
        self.assertEqual(len(pool._blocks), 2)
        pushes = camera.stream.pushes()
        pool.recycle(next(iter(pool._blocks)))
        self.assertEqual(camera.stream.pushes(), pushes)
        buffers._ATTACHED.discard(pool)

    def test_rejected_region_leaves_an_empty_running_stream_for_the_caller_to_restore(self):
        camera = self.make_camera(count=2)
        with patch("cammy.camera.aravis.set_region", side_effect=ValueError("bad region")):
            with self.assertRaises(ValueError):
                camera.change_region((0, 0, 5, 3))
        self.assertEqual([call[0] for call in camera.stream.calls[-2:]], ["stop", "start"])
        self.assertIsNone(camera._pool)
        self.assertEqual(camera.try_pop_frame(), (None, None))
        self.change_region(camera, payload=12)
        self.assertEqual(len(camera.stream.free), 2)

    def test_releases_racing_with_close_never_push_after_the_stream_stops(self):
        for _ in range(20):
            stream = FakeStream()
            pool = ReceiveBufferPool(stream, 12, 64, new_buffer=mock_buffer)
            frames = [pool.lease(buffer, pool.block(buffer), (3, 4), np.uint8) for buffer in stream.free]
            stream.free.clear()
            start = threading.Barrier(5)

            def release(mine):
                start.wait()
                while mine:
                    mine.pop()

            workers = [threading.Thread(target=release, args=(frames[i::4],)) for i in range(4)]
            del frames
            for worker in workers:
                worker.start()
            start.wait()
            pool.close()
            for worker in workers:
                worker.join()
            kinds = [call[0] for call in stream.calls]
            self.assertNotIn("push", kinds[kinds.index("stop"):])
            self.assertEqual(pool.held, 0)


class SupportCheckTests(unittest.TestCase):
    def test_installed_aravis_accepts_a_python_memory_address(self):
        check_zero_copy_support()

    def test_binding_that_rejects_the_address_is_reported(self):
        with patch.object(buffers.Aravis.Buffer, "new", side_effect=ValueError("Pointer arguments are restricted")):
            with self.assertRaisesRegex(RuntimeError, "rejected a preallocated address"):
                check_zero_copy_support()


def real_camera(test, name, buffer_size, zero_copy=True, fps=200.0):
    native = Aravis.Camera.new_with_device(Aravis.FakeDevice.new(name))
    native.set_frame_rate(fps)
    with patch.object(Aravis.Camera, "new", return_value=native), patch("builtins.print"):
        camera = AravisCamera(name, buffer_size=buffer_size, zero_copy=zero_copy)
    camera.initialize_acquisition_stream()

    def close():
        camera.stop_acquisition()
        camera.display_frame = (None, None)
        camera.discard_stream_buffers()
        camera.stream.start_thread()  # Aravis finalizes a stream with its thread running.

    test.addCleanup(close)
    return camera


def pop(test, camera, attempts=100):
    for _ in range(attempts):
        frame, timestamps = camera.try_pop_frame()
        if frame is not None:
            return frame, timestamps
    test.fail("The fake camera delivered no frame")


class RealAravisTests(unittest.TestCase):
    def owner(self, camera, frame):
        owners = [b for b, block in camera._pool._blocks.items() if np.shares_memory(frame, block)]
        self.assertEqual(len(owners), 1)
        return owners[0]

    def test_aravis_receives_into_the_memory_the_frame_views(self):
        camera = real_camera(self, "zc-view", buffer_size=4)
        for block in camera._pool._blocks.values():
            block[:] = 0xA5
        camera.start_acquisition()
        frame, timestamps = pop(self, camera)
        camera.stop_acquisition()
        self.assertEqual((frame.shape, frame.dtype), ((512, 512), np.uint8))
        self.assertEqual(frame.nbytes, camera._payload)
        self.assertTrue(frame.flags.c_contiguous)
        self.assertFalse(frame.flags.writeable)
        buffer = self.owner(camera, frame)
        self.assertEqual(buffer.get_frame_id(), timestamps["frame_id"])
        # Aravis filled the sentinel block, and its own snapshot of the buffer equals the view.
        self.assertFalse(np.all(frame == 0xA5))
        self.assertEqual(buffer.get_data(), frame.tobytes())
        # Aravis filling the same buffer again changes the frame in place: it is the receive memory.
        before = frame.copy()
        fake = Aravis.FakeCamera.new("zc-view-fill")
        self.assertEqual(fake.get_payload(), camera._payload)
        fake.fill_buffer(buffer)
        fake.fill_buffer(buffer)
        self.assertFalse(np.array_equal(frame, before))
        self.assertEqual(buffer.get_data(), frame.tobytes())

    def test_running_stream_never_refills_a_held_frame_and_reuses_it_once_dropped(self):
        camera = real_camera(self, "zc-held", buffer_size=4)
        camera.start_acquisition()
        held = [pop(self, camera)[0] for _ in range(2)]
        snapshots = [frame.copy() for frame in held]
        held_buffers = [self.owner(camera, frame) for frame in held]
        for _ in range(30):
            frame, _ = pop(self, camera)
            self.assertNotIn(self.owner(camera, frame), held_buffers)
            del frame
        for frame, snapshot in zip(held, snapshots):
            np.testing.assert_array_equal(frame, snapshot)
        self.assertEqual(camera._pool.held, 2)

        # Holding every buffer starves the stream. Statistics show where the buffers went.
        while len(held) < 4:
            held.append(pop(self, camera)[0])
        snapshots = [frame.copy() for frame in held]
        underruns = Aravis.Stream.get_statistics(camera.stream)[2]
        self.assertTrue(wait_until(lambda: Aravis.Stream.get_statistics(camera.stream)[2] > underruns))
        self.assertEqual(camera.try_pop_frame(), (None, None))
        self.assertEqual(tuple(camera.stream.get_n_buffers()), (0, 0))
        with self.assertLogs(camera.logger, level="INFO") as logs:
            camera.log_stream_statistics()
        self.assertIn("free_buffers=0 queued_buffers=0 held_buffers=4 held_peak=4", logs.output[0])
        for frame, snapshot in zip(held, snapshots):
            np.testing.assert_array_equal(frame, snapshot)

        # Dropping one frame hands exactly that buffer back, and acquisition resumes in it.
        released = self.owner(camera, held[1])
        del held[1], snapshots[1], frame, snapshot
        resumed, _ = pop(self, camera)
        self.assertIs(self.owner(camera, resumed), released)
        for frame, snapshot in zip(held, snapshots):
            np.testing.assert_array_equal(frame, snapshot)

    def test_region_change_with_a_held_preview_frame(self):
        camera = real_camera(self, "zc-roi", buffer_size=4)
        stream = camera.stream
        original = tuple(camera.camera.get_region())
        camera.start_acquisition()
        held, _ = pop(self, camera)
        camera.display_frame = pop(self, camera)
        camera.stop_acquisition()
        snapshot = held.copy()
        for region in [(48, 28, 128, 64), original]:
            old_pool = camera._pool
            old_buffers = list(old_pool._blocks)
            camera.change_region(region)
            # The stream gave up every old buffer, so only Python keeps them and their memory alive.
            self.assertEqual([b.__grefcount__ for b in old_buffers], [1] * 4)
            self.assertNotIn(old_pool, buffers._ATTACHED)
            self.assertIn(camera._pool, buffers._ATTACHED)
            self.assertIs(camera.stream, stream)
            self.assertEqual(tuple(stream.get_n_buffers()), (4, 0))
            del old_buffers
            camera.start_acquisition()
            try:
                for _ in range(8):  # Twice around the new pool.
                    frame, _ = pop(self, camera)
                    self.assertEqual(frame.shape, (region[3], region[2]))
                    self.assertEqual(frame.nbytes, camera._payload)
                    self.assertFalse(np.shares_memory(frame, held))
                    self.owner(camera, frame)
                    del frame
            finally:
                camera.stop_acquisition()
            np.testing.assert_array_equal(held, snapshot)
        # Dropping the stale frame gives nothing back to the resized stream.
        while (buffer := stream.try_pop_buffer()) is not None:
            stream.push_buffer(buffer)
        del held, buffer
        gc.collect()
        self.assertEqual(sum(stream.get_n_buffers()), 4)
        self.assertEqual(camera._pool.held, 0)

    def test_frames_outlive_the_stream_buffers(self):
        camera = real_camera(self, "zc-close", buffer_size=3)
        camera.start_acquisition()
        frames = [pop(self, camera)[0] for _ in range(2)]
        snapshots = [frame.copy() for frame in frames]
        pool = camera._pool
        camera.stop_acquisition()
        camera.discard_stream_buffers()
        camera.stream.start_thread()
        self.assertEqual(pool._blocks, {})
        gc.collect()
        for frame, snapshot in zip(frames, snapshots):
            np.testing.assert_array_equal(frame, snapshot)
        del frame
        frames.clear()
        self.assertEqual(pool.held, 0)
        self.assertEqual(tuple(camera.stream.get_n_buffers()), (0, 0))

    def test_interpreter_exit_with_a_running_stream_and_held_frames(self):
        script = (
            "import atexit\n"
            "# Registered before Cammy's own exit hook, so it runs after it.\n"
            "atexit.register(lambda: print('emptied', tuple(stream.get_n_buffers()), pool._blocks,\n"
            "                              pool in buffers._ATTACHED, [f.tobytes() for f in held] == kept))\n"
            "from unittest.mock import patch\n"
            "from cammy.camera import buffers\n"
            "from cammy.camera.aravis import Aravis, AravisCamera\n"
            "native = Aravis.Camera.new_with_device(Aravis.FakeDevice.new('zc-exit'))\n"
            "native.set_frame_rate(200.0)\n"
            "with patch.object(Aravis.Camera, 'new', return_value=native), patch('builtins.print'):\n"
            "    camera = AravisCamera('zc-exit', buffer_size=4, zero_copy=True)\n"
            "camera.initialize_acquisition_stream()\n"
            "camera.start_acquisition()\n"
            "held = []\n"
            "while len(held) < 2:\n"
            "    frame, _ = camera.try_pop_frame()\n"
            "    if frame is not None:\n"
            "        held.append(frame)\n"
            "kept = [f.tobytes() for f in held]\n"
            "stream, pool = camera.stream, camera._pool\n"
            "del camera  # The pool must keep its memory alive under the running stream.\n"
            "assert pool in buffers._ATTACHED and len(pool._blocks) == 4\n"
        )
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.strip(), "emptied (0, 0) {} False True")


class ZmqReleaseTests(MockBufferCase):
    def setUp(self):
        self.context = zmq.Context()
        self.addCleanup(self.context.term)
        self.publisher = self.context.socket(zmq.PUSH)
        self.receiver = self.context.socket(zmq.PULL)
        for socket in (self.publisher, self.receiver):
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, 2000)
            socket.setsockopt(zmq.RCVTIMEO, 2000)
            self.addCleanup(socket.close)
        self.publisher.bind("inproc://zero-copy")
        self.receiver.connect("inproc://zero-copy")

    def test_buffer_returns_only_after_the_receiver_drops_the_frame(self):
        # Large enough that pyzmq sends by reference rather than copying a small message.
        pixels = np.random.default_rng(0).integers(0, 256, (300, 400), dtype=np.uint8)
        self.assertGreater(pixels.nbytes, zmq.COPY_THRESHOLD)
        camera = self.make_camera(payload=pixels.nbytes, count=2)
        camera.zmq_publisher = self.publisher
        buffer = self.deliver(camera, pixels)
        block = camera._pool.block(buffer)
        shutdown = threading.Event()
        pop_frame = camera.try_pop_frame

        def pop_once():
            frame = pop_frame()
            if frame[0] is None:
                shutdown.set()
            return frame

        camera.try_pop_frame = pop_once
        acquisition_loop(camera, shutdown, publish_preview=False)
        self.assertEqual(camera.recording_drops, 0)

        # The reader is done with the frame. Only the queued message holds the buffer now.
        gc.collect()
        time.sleep(0.2)
        self.assertEqual((camera._pool.held, camera.stream.pushes(buffer)), (1, 1))
        metadata = self.receiver.recv_json()
        message = self.receiver.recv(copy=False)
        self.assertEqual(metadata["shape"], [300, 400])
        received = np.frombuffer(message.buffer, dtype=np.uint8)
        self.assertTrue(np.shares_memory(received, block), "The recorder reads the receive buffer itself")
        self.assertEqual(received.tobytes(), pixels.tobytes())
        time.sleep(0.2)
        self.assertEqual((camera._pool.held, camera.stream.pushes(buffer)), (1, 1))

        # Writer batches hold frames like this until the batch has been written.
        del received, message
        self.assertTrue(wait_until(lambda: camera.stream.pushes(buffer) == 2), "Buffer never returned")
        self.assertEqual(camera._pool.held, 0)
        self.assertIsNot(camera.stream.calls[-1][2], threading.current_thread())

    def test_frame_rejected_by_a_full_queue_returns_its_buffer(self):
        self.publisher.close()
        self.publisher = self.context.socket(zmq.PUSH)
        self.addCleanup(self.publisher.close)
        self.publisher.setsockopt(zmq.LINGER, 0)
        self.publisher.setsockopt(zmq.SNDHWM, 1)
        self.receiver.close()
        self.publisher.bind("inproc://zero-copy-full")  # No receiver: every send would block.
        pixels = np.zeros((300, 400), dtype=np.uint8)
        camera = self.make_camera(payload=pixels.nbytes, count=2)
        camera.zmq_publisher = self.publisher
        for frame_id in (1, 2):
            self.deliver(camera, pixels, frame_id=frame_id)
        shutdown = threading.Event()
        pop_frame = camera.try_pop_frame

        def pop_once():
            frame = pop_frame()
            if frame[0] is None:
                shutdown.set()
            return frame

        camera.try_pop_frame = pop_once
        acquisition_loop(camera, shutdown, publish_preview=False)
        self.assertEqual(camera.recording_drops, 2)
        self.assertEqual(camera._pool.held, 0)
        self.assertEqual(camera.stream.get_n_buffers(), (2, 0))


class RecordingTests(unittest.TestCase):
    def test_writer_batches_hold_receive_buffers_and_write_the_received_pixels(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        video = Path(directory.name) / "video.dat"
        context = zmq.Context()
        self.addCleanup(context.term)
        camera = real_camera(self, "zc-record", buffer_size=16)
        camera.zmq_publisher = context.socket(zmq.PUSH)
        self.addCleanup(camera.zmq_publisher.close, 0)
        camera.zmq_publisher.bind("inproc://zero-copy-record")
        pool = camera._pool
        blocks = list(pool._blocks.values())
        recorder = RawVideoRecorder(filename=str(video), write_dtype="uint8", batch_size=3,
                                    timestamp_fields=["frame_id"], zmq_address="inproc://zero-copy-record")
        recorder.daemon = True
        expected, batches, held_while_writing = [], [], []
        write_batch = recorder.write_batch

        def checked_write(frames, timestamps):
            batches.append([any(np.shares_memory(np.frombuffer(frame.buffer, dtype=np.uint8), block)
                                for block in blocks) for frame in frames])
            held_while_writing.append(pool.held)
            write_batch(frames, timestamps)

        shutdown = threading.Event()
        pop_frame = camera.try_pop_frame

        def pop_and_checksum():
            frame, timestamps = pop_frame()
            if frame is not None:
                expected.append((timestamps["frame_id"], frame.tobytes()))
                if len(expected) == 20:
                    shutdown.set()
            return frame, timestamps

        camera.try_pop_frame = pop_and_checksum
        with patch("cammy.record.base.zmq.Context.instance", return_value=context), \
                patch.object(recorder, "write_batch", side_effect=checked_write), patch("os.nice", create=True):
            recorder.start()
            self.assertTrue(recorder.ready.wait(3))
            camera.start_acquisition()
            reader = threading.Thread(target=acquisition_loop, args=(camera, shutdown), daemon=True)
            reader.start()
            reader.join(10)
            self.assertFalse(reader.is_alive())
            camera.stop_acquisition()
            recorder.stop()
            recorder.join(10)
        self.assertFalse(recorder.is_alive())
        self.assertIsNone(recorder.error)
        self.assertEqual((recorder.frames_written, camera.recording_drops), (20, 0))
        self.assertEqual(video.read_bytes(), b"".join(pixels for _, pixels in expected))
        self.assertEqual(video.with_suffix(".txt").read_text().split()[1:], [str(i) for i, _ in expected])
        # Every frame in every batch was a view of a receive buffer, held until its write finished.
        self.assertTrue(all(all(batch) for batch in batches))
        self.assertEqual([len(batch) for batch in batches[:6]], [3] * 6)
        self.assertTrue(all(held >= 3 for held in held_while_writing[:6]), held_while_writing)
        # Once the reader and preview let go, every buffer is back in the stream.
        camera.display_frame = (None, None)
        self.assertTrue(wait_until(lambda: pool.held == 0), f"{pool.held} buffers never returned")
        self.assertEqual(sum(camera.stream.get_n_buffers()), 16)
        self.assertGreaterEqual(pool.peak_held, 3)


class CommandLineTests(unittest.TestCase):
    def test_flag_is_opt_in(self):
        for args, expected in [([], False), (["--zero-copy"], True)]:
            with self.subTest(args=args), cli.commands["run"].make_context("run", args) as context:
                self.assertEqual(context.params["zero_copy"], expected)

    def test_requires_an_aravis_camera(self):
        result = CliRunner().invoke(cli, ["run", "--zero-copy", "--interface", "fake_custom"])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("--zero-copy requires an Aravis camera", result.output)

    def test_unsupported_binding_stops_before_any_camera_is_opened(self):
        dpg = MagicMock()
        with patch.dict("sys.modules", {"dearpygui": Mock(dearpygui=dpg), "dearpygui.dearpygui": dpg}), \
                patch("cammy.cli.get_cpu_affinity", return_value=(None, [None], [None])), \
                patch("cammy.camera.buffers.check_zero_copy_support", side_effect=RuntimeError("no pointers")), \
                patch("cammy.cli.get_all_camera_ids") as find_cameras:
            result = CliRunner().invoke(cli, ["run", "--zero-copy"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("--zero-copy is unavailable with this Aravis/PyGObject: no pointers", result.output)
        find_cameras.assert_not_called()

    def test_buffer_size_warning_accounts_for_recording_queues_and_the_writer_batch(self):
        spare = ZERO_COPY_SPARE_BUFFERS
        for size, queue, batch, needed in [(512, 512, 20, 1044 + spare), (1044 + spare - 1, 512, 20, 1044 + spare),
                                           (5, 0, 0, spare), (200, 64, 1, 129 + spare)]:
            with self.subTest(size=size, queue=queue, batch=batch), self.assertLogs("cammy.cli", level="INFO") as logs:
                self.assertEqual(check_zero_copy_buffers(size, queue, batch), needed)
                record, = logs.records
                self.assertEqual(record.levelno, logging.INFO if size >= needed else logging.WARNING)
                if size < needed:
                    message = record.getMessage()
                    self.assertIn(f"--buffer-size {size} is too small", message)
                    self.assertIn(f"Use --buffer-size {needed} or more", message)
                    self.assertEqual("--record-queue-frames" in message, bool(queue))
        with self.assertLogs("cammy.cli", level="INFO") as logs:
            check_zero_copy_buffers(1044 + spare, 512, 20)
        self.assertEqual(logs.records[0].levelno, logging.INFO)

    def test_record_run_writes_frames_and_reports_held_buffers(self):
        dpg = MagicMock()
        dpg.get_value.side_effect = lambda tag: 0 if tag.endswith("_min") else 255
        batches = []
        write_batch = RawVideoRecorder.write_batch

        def write_and_count(recorder, frames, timestamps):
            write_batch(recorder, frames, timestamps)
            batches.append(len(frames))

        def running():
            self.assertTrue(wait_until(lambda: len(batches) >= 3, timeout=10), "Fake camera did not record")
            return dpg.render_dearpygui_frame.call_count < 2

        dpg.is_dearpygui_running.side_effect = running
        native = Aravis.Camera.new_with_device(Aravis.FakeDevice.new("zc-cli"))
        native.set_region(0, 0, 256, 256)
        attached = set(buffers._ATTACHED)
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as directory, \
                patch("os.path.abspath", side_effect=lambda path: str(Path(directory) / path)), \
                patch.dict("sys.modules", {"dearpygui": Mock(dearpygui=dpg), "dearpygui.dearpygui": dpg}), \
                patch("cammy.cli.get_all_camera_ids", return_value={"Fake": "aravis"}), \
                patch.object(Aravis.Camera, "new", return_value=native), \
                patch("cammy.cli.get_cpu_affinity", return_value=(None, [None], [None])), \
                patch("cammy.cli.mpl_to_cv2_colormap", return_value=2), \
                patch("cammy.cli.time.sleep"), patch("os.nice", create=True), \
                patch.object(RawVideoRecorder, "write_batch", write_and_count), \
                patch("cammy.camera.aravis.AravisCamera.get_all_features", return_value={"PixelFormat": "Mono8"}), \
                self.assertLogs(level="INFO") as logs:
            result = runner.invoke(cli, ["run", "--record", "--zero-copy", "--stream-stats", "--buffer-size", "32",
                                         "--record-queue-frames", "8", "--frame-writer-batch-size", "2",
                                         "--camera-options", str(Path(directory) / "missing.toml")],
                                   catch_exceptions=False)
            self.assertEqual(result.exit_code, 0, result.output)
            session, = Path(directory).glob("session_*")
            frame_count = len((session / "Fake.txt").read_text().splitlines()) - 1
            self.assertGreaterEqual(frame_count, 6)
            self.assertEqual((session / "Fake.dat").stat().st_size, frame_count * 256 * 256)
            self.assertIn("zero_copy = true", (session / "metadata.toml").read_text())
        messages = "\n".join(record.getMessage() for record in logs.records)
        self.assertIn("Fake zero-copy receive pool: 32 buffers of 65536 bytes (2 MiB)", messages)
        self.assertIn("frames in use can hold up to 26 of the 32 receive buffers", messages)
        self.assertRegex(messages, r"Fake stream: free_buffers=\d+ queued_buffers=-?\d+ held_buffers=\d+ held_peak=\d+ completed=")
        self.assertNotIn("too small", messages)
        # The run's streams are emptied at interpreter exit. Empty this one now, as that hook would.
        for pool in buffers._ATTACHED - attached:
            stream = pool._stream
            pool.close()
            stream.start_thread()


if __name__ == "__main__":
    unittest.main()

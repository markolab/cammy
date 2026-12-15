import logging
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from click.testing import CliRunner

from cammy.camera.aravis import (
    Aravis, AravisCamera, plan_receive_socket_buffer, report_receive_socket_buffer,
)
from cammy.cli import cli

MIB = 2**20
STOCK = 212992  # Linux's default for both net.core.rmem_default and rmem_max.


def kernel(default, limit):
    return patch("cammy.camera.aravis._net_core_bytes", side_effect={"rmem_default": default, "rmem_max": limit}.get)


class PlanTests(unittest.TestCase):
    def test_request_follows_the_kernel_limits(self):
        for requested, default, limit, expected in [
            (32 * MIB, STOCK, 32 * MIB, (32 * MIB, 32 * MIB)),      # Raised limit: ask for all of it.
            (32 * MIB, STOCK, 8 * MIB, (32 * MIB, 8 * MIB)),        # Partly raised: the kernel caps the request.
            (32 * MIB, STOCK, STOCK, (0, STOCK)),                   # Stock kernel: asking gains nothing.
            (32 * MIB, 32 * MIB, STOCK, (0, 32 * MIB)),             # Asking would shrink a large default.
            (32 * MIB, 32 * MIB, 32 * MIB, (0, 32 * MIB)),          # Already large enough by default.
            (0, STOCK, 32 * MIB, (0, STOCK)),                       # Disabled.
        ]:
            with self.subTest(requested=requested, default=default, limit=limit), kernel(default, limit):
                self.assertEqual(plan_receive_socket_buffer(requested), expected)

    def test_request_is_passed_through_where_the_limits_cannot_be_read(self):
        with patch("cammy.camera.aravis._net_core_bytes", side_effect=FileNotFoundError):
            self.assertEqual(plan_receive_socket_buffer(32 * MIB), (32 * MIB, None))
            self.assertEqual(plan_receive_socket_buffer(0), (0, None))


class StreamTests(unittest.TestCase):
    def make_camera(self, stream, socket_buffer_bytes):
        camera = AravisCamera.__new__(AravisCamera)
        camera.id = "test"
        camera.logger = logging.getLogger("test-socket-buffer")
        camera.buffer_size = 2
        camera.socket_buffer_bytes = socket_buffer_bytes
        camera.camera = Mock()
        camera.camera.is_gv_device.return_value = True
        camera.camera.gv_get_packet_size.return_value = 8192
        camera.camera.get_payload.return_value = 16
        camera.camera.get_region.return_value = (0, 0, 4, 4)
        camera.camera.create_stream.return_value = stream
        return camera

    def test_gige_stream_gets_the_requested_size_before_any_buffer_is_queued(self):
        stream = Mock(spec=Aravis.GvStream)
        self.make_camera(stream, 32 * MIB).initialize_acquisition_stream()
        self.assertEqual(stream.method_calls[:2], [
            call.set_property("socket-buffer", Aravis.GvStreamSocketBuffer.FIXED),
            call.set_property("socket-buffer-size", 32 * MIB),
        ])
        self.assertEqual(stream.push_buffer.call_count, 2)

    def test_default_and_non_gige_streams_are_left_alone(self):
        for stream, size in [(Mock(spec=Aravis.GvStream), 0), (Mock(spec=Aravis.Stream), 32 * MIB)]:
            with self.subTest(stream=stream, size=size):
                self.make_camera(stream, size).initialize_acquisition_stream()
                stream.set_property.assert_not_called()

    def test_class_default_keeps_the_system_socket(self):
        self.assertEqual(AravisCamera.__new__(AravisCamera).socket_buffer_bytes, 0)


class ReportTests(unittest.TestCase):
    def camera(self, payload=3_600_000, gige=True):
        camera = AravisCamera.__new__(AravisCamera)
        camera.stream = Mock(spec=Aravis.GvStream if gige else Aravis.Stream)
        camera._payload = payload
        return camera

    def report(self, cameras, requested, capacity):
        with self.assertLogs("cammy.camera.aravis", level="INFO") as logs:
            report_receive_socket_buffer(cameras, requested, capacity)
        record, = logs.records
        return record.levelno, record.getMessage()

    def test_capped_request_names_the_sysctl_to_raise(self):
        level, message = self.report([self.camera(), self.camera()], 32 * MIB, STOCK)
        self.assertEqual(level, logging.WARNING)
        self.assertIn(f"requested {32 * MIB} bytes per camera but the kernel allows {STOCK}", message)
        self.assertIn(f"sudo sysctl -w net.core.rmem_max={32 * MIB}", message)

    def test_default_smaller_than_a_frame_is_reported_even_when_disabled(self):
        level, message = self.report([self.camera(1_000_000), self.camera()], 0, STOCK)
        self.assertEqual(level, logging.WARNING)
        self.assertIn(f"{STOCK} bytes per camera holds less than one 3600000-byte frame", message)
        self.assertIn("--socket-buffer-mib 4 or more", message)

    def test_sufficient_buffer_is_logged_once(self):
        level, message = self.report([self.camera(), self.camera()], 32 * MIB, 32 * MIB)
        self.assertEqual(level, logging.INFO)
        self.assertEqual(message, f"GigE receive socket buffer: {32 * MIB} bytes per camera (9.3 frames)")

    def test_silent_without_gige_cameras_or_readable_limits(self):
        for cameras, capacity in [([self.camera(gige=False), Mock()], STOCK), ([self.camera()], None), ([], STOCK)]:
            with self.subTest(cameras=cameras, capacity=capacity), \
                    patch.object(logging.getLogger("cammy.camera.aravis"), "_log") as log:
                report_receive_socket_buffer(cameras, 32 * MIB, capacity)
                log.assert_not_called()


class CommandLineTests(unittest.TestCase):
    def test_option_default_and_range(self):
        for args, expected in [([], 32), (["--socket-buffer-mib", "0"], 0), (["--socket-buffer-mib", "64"], 64)]:
            with self.subTest(args=args), cli.commands["run"].make_context("run", args) as context:
                self.assertEqual(context.params["socket_buffer_mib"], expected)
        for value in ("-1", "2048", "big"):
            with self.subTest(value=value):
                result = CliRunner().invoke(cli, ["run", "--socket-buffer-mib", value])
                self.assertEqual(result.exit_code, 2)
                self.assertIn("--socket-buffer-mib", result.output)

    def test_cameras_receive_the_planned_request(self):
        dpg = MagicMock()
        for limit, request in [(64 * MIB, 16 * MIB), (STOCK, 0)]:
            with self.subTest(limit=limit), kernel(STOCK, limit), \
                    patch.dict("sys.modules", {"dearpygui": Mock(dearpygui=dpg), "dearpygui.dearpygui": dpg}), \
                    patch("cammy.cli.get_cpu_affinity", return_value=(None, [None], [None])), \
                    patch("cammy.cli.mpl_to_cv2_colormap", return_value=2), \
                    patch("cammy.cli.get_all_camera_ids", return_value={"Basler": "aravis"}), \
                    patch("cammy.cli.initialize_cameras", return_value={}) as initialize:
                result = CliRunner().invoke(cli, ["run", "--socket-buffer-mib", "16"])
                self.assertIn("No cameras could be initialized", result.output)
                self.assertEqual(initialize.call_args.kwargs["socket_buffer_bytes"], request)


if __name__ == "__main__":
    unittest.main()

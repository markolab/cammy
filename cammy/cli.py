import click
import numpy as np
import toml
import logging
import sys
import os
import time
import cv2
import threading
import gc
from contextlib import contextmanager
from itertools import cycle
import platform
# gc.disable()

logging.basicConfig(
    stream=sys.stdout,
    level=logging.DEBUG,
    format="[%(asctime)s]:%(levelname)s:%(name)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


from typing import Optional, Iterable
from cammy.util import (
    get_all_camera_ids,
    intensity_to_rgba,
    intensity_to_rgba_lut,
    initialize_cameras,
    get_output_format,
    get_pixel_format_bit_depth,
    mpl_to_cv2_colormap,
    get_cpu_affinity,
    check_counters_equal,
    shared_asset,
)
from cammy.record.base import RECORD_QUEUE_FRAMES
from cammy.record.buffered import BufferedRawVideoRecorder
from cammy.record.video import FfmpegVideoRecorder, RawVideoRecorder
from cammy.camera.spoof import SpoofCamera
from cammy.roi import HORIZONTAL_POSITIONS, VERTICAL_POSITIONS, crop_region, set_region
from cammy.tune import tune


@click.group()
def cli():
    pass


cli.add_command(tune)


def apply_transmission_stagger(cameras, step_us):
    """Apply a run-scoped GevSCFTD override after the camera TOML and ROI."""
    from cammy.camera.aravis import AravisCamera

    applied = {}
    for key, cam in sorted(cameras.items()):
        if not isinstance(cam, AravisCamera) or not cam.camera.is_gv_device():
            continue
        delay_us = len(applied) * step_us
        try:
            native = cam.camera
            hz = cam.device.get_timestamp_tick_frequency()
            if hz <= 0:
                raise ValueError("camera reported no timestamp tick frequency")
            ticks = (delay_us * hz + 500_000) // 1_000_000
            low, high = native.get_integer_bounds("GevSCFTD")
            if not low <= ticks <= high:
                raise ValueError(f"{ticks} ticks outside camera range {low}–{high}")
            original = native.get_integer("GevSCFTD")
            if original != ticks:
                native.set_integer("GevSCFTD", ticks)
                click.get_current_context().call_on_close(
                    lambda c=native, value=original: c.set_integer("GevSCFTD", value))
            actual = native.get_integer("GevSCFTD")
            if actual != ticks:
                raise ValueError(f"requested {ticks} ticks, read back {actual}")
            applied[key] = actual
            logger.info("%s GevSCFTD: %d µs requested, %d ticks read back (%d Hz)", key, delay_us, actual, hz)
        except Exception as exc:
            raise click.ClickException(f"{key}: could not set GevSCFTD for {delay_us} µs: {exc}") from exc
    if not applied:
        raise click.ClickException("--transmission-stagger-us requires a GigE camera")
    return applied


# Buffers a zero-copy reader, preview and GUI snapshot can hold at once, plus a few to receive into.
ZERO_COPY_SPARE_BUFFERS = 8


def check_zero_copy_buffers(buffer_size, record_queue_frames=0, writer_batch=0):
    """Warn if zero-copy consumers can hold every receive buffer. Returns the smallest safe count."""
    recording = 2 * record_queue_frames + writer_batch
    needed = recording + ZERO_COPY_SPARE_BUFFERS
    if buffer_size >= needed:
        logger.info("--zero-copy: frames in use can hold up to %d of the %d receive buffers per camera",
                    needed, buffer_size)
    else:
        holders = "the preview"
        if recording:
            holders = (f"recording ({recording}: 2 x --record-queue-frames {record_queue_frames} "
                       f"+ {writer_batch} in the writer) and the preview")
        logger.warning(
            "--zero-copy: --buffer-size %d is too small. Receive buffers stay out of the stream while %s "
            "hold their frames, so a backlog shows up as buffer underruns and missed frames. "
            "Use --buffer-size %d or more%s.", buffer_size, holders, needed,
            ", or lower --record-queue-frames" if recording else "")
    return needed


slider_defaults_min = {
    "default_value": 1800,
    "min_value": 0,
    "max_value": 5000,
}

slider_defaults_max = {
    "default_value": 2200,
    "min_value": 0,
    "max_value": 5000,
}
colormap_default = "gray"
gui_ncols = 3  # number of cols before we start new row
# for labeling videos
font = cv2.FONT_HERSHEY_SIMPLEX
white = (255, 255, 255)
txt_pos = (25, 25)


# TODO:
# 1) ADD OPTION TO READ COUNTERS WITH COLUMN NAME?
# 2) PTPENABLE FOR TIME CLOCK SYNC?
# fmt: off
@cli.command(name="run", context_settings={'show_default': True})
@click.option("--interface", type=click.Choice(["aravis", "fake_custom", "all"]), default="all")
@click.option("--buffer-size", "-b", type=click.IntRange(min=1), default=5, help="Aravis receive buffers per camera (frames).")
@click.option("--socket-buffer-mib", type=click.IntRange(0, 2047), default=32,
              help="GigE receive socket buffer per camera in MiB. Linux grants at most net.core.rmem_max. "
                   "0 keeps the system default.")
@click.option("--zero-copy", is_flag=True,
              help="Aravis only: view each frame in its receive buffer instead of copying it. A buffer returns "
                   "to the stream once the preview and recording drop the frame, so with --record set "
                   "--buffer-size to at least 2 x --record-queue-frames + --frame-writer-batch-size + 8.")
@click.option("--n-fake-cameras", type=int, default=1)
@click.option("--record", is_flag=True, help="Save frames to disk")
@click.option("--acquisition-cores", type=click.IntRange(min=1),
              help="Linux physical cores for acquisition. Defaults to the available non-writer worker cores.")
@click.option(
    "--writer-cores",
    type=click.IntRange(min=1),
    default=None,
    help="Linux physical cores reserved for writers. Requires --record. Defaults to the cores left by "
         "--acquisition-cores, or half the worker cores if neither count is set."
)
@click.option("--jumbo-frames", default=True, type=bool, help="Turn on jumbo frames (GigE only)")
@click.option("--transmission-stagger-us", type=click.IntRange(min=0),
              help="GigE frame transmission delay step in µs across sorted camera IDs (0, step, 2×step, …). "
                   "Omit to keep configured delays. 0 sets every delay to zero.")
@click.option(
    "--share-gui-core",
    is_flag=True,
    help="Let Linux Aravis receivers also use the GUI core. Requires --display-time-downsample 0.",
)
@click.option("--shared-gui-cores", type=click.IntRange(min=0),
              help="Physical cores shared by the GUI and Aravis receivers. 0 isolates the GUI. "
                   "1 shares its usual core. Higher counts also let the GUI use acquisition cores.")
@click.option(
    "--receiver-realtime-priority",
    type=click.IntRange(min=0, max=99),
    default=0,
    help="Linux GigE receiver SCHED_RR priority (1-99; 0 disables). Try 10. "
         "Requires realtime scheduling permission."
)
@click.option(
    "--stream-stats",
    is_flag=True,
    help="Poll and log Aravis buffer, frame, packet, and recording counters."
)
@click.option("--stream-stats-interval", type=click.IntRange(1, 2**31 - 1), default=1,
              help="Seconds between polls when --stream-stats is enabled.")
@click.option(
    "--save-engine",
    type=click.Choice(["ffmpeg", "raw"]),
    default="raw",
    help="Save raw frames or compressed frames using ffmpeg",
)
@click.option(
    "--display-downsample",
    type=int,
    default=1,
    help="Downsample frames for display (full data is saved)",
)
@click.option("--display-colormap", type=str, default="turbo", help="Look-up-table")
@click.option("--hw-trigger", is_flag=True, help="Trigger frames using an Arduino microcontroller")
@click.option("--trigger-device", type=click.Choice(["arduino", "nucleo"]), default="arduino", help="Trigger firmware to use")
@click.option("--trigger-port", type=str, default=None, help="Serial port of the trigger controller")
@click.option("--light-mode", type=click.Choice(["surface", "fluorescence", "alternate"]), default=None, help="Nucleo light mode (defaults to --alternate-mode: 0, 1, or 2)")
@click.option("--surface-illumination-percent", type=click.FloatRange(0, 100), default=100, help="Nucleo: percent of each surface exposure illuminated")
@click.option("--fluorescence-illumination-percent", type=click.FloatRange(0, 100), default=100, help="Nucleo: percent of each fluorescence exposure illuminated")
@click.option("--surface-voltage", type=click.FloatRange(0.7, 10), default=0.7, help="Nucleo: surface brightness voltage after 3.3x gain")
@click.option("--surface-polarity", type=click.Choice(["low", "high"]), default="low",
              help="Nucleo D2 level that turns the surface light on. High requires updated firmware.")
@click.option("--fluorescence-voltage", type=click.FloatRange(0.7, 10), default=0.7, help="Nucleo: fluorescence brightness voltage after 3.3x gain")
@click.option("--light-settle-us", type=click.IntRange(min=0), default=200, help="Nucleo: light settling time before D4 rises, included in pulse-low time")
@click.option("--hw-trigger-rate", type=float, default=0.0, help="Trigger rate")
@click.option(
    "--hw-trigger-pin-last", type=int, default=13, help="Final dig out pin to use on Arduino"
)
@click.option(
    "--hw-trigger-pulse-width",
    type=float,
    multiple=True,
    # default=[.02],
    help="Hardware trigger pulse hi width (secs)"
)
@click.option(
    "--hw-trigger-pulse-low",
    type=float,
    multiple=True,
    # default=.002,
    help="Hardware trigger pulse low width (secs)"
)
@click.option("--record-counters", type=int, default=0, help="Record counter data")
@click.option("--gain-db", type=click.FloatRange(min=0), help="Override the camera TOML with a manual GenICam gain in dB.")
@click.option("--roi-width", type=click.IntRange(min=0), help="Override TOML width in pixels. 0 uses the full width.")
@click.option("--roi-height", type=click.IntRange(min=0), help="Override TOML height in pixels. 0 uses the full height.")
@click.option("--roi-horizontal", type=click.Choice(HORIZONTAL_POSITIONS),
              help="Position the ROI on the full sensor. Defaults to center when specifying a width.")
@click.option("--roi-vertical", type=click.Choice(VERTICAL_POSITIONS),
              help="Position the ROI on the full sensor. Defaults to center when specifying a height.")
@click.option("--duration", type=float, default=0, help="Run for N minutes")
@click.option(
    "--camera-options",
    type=click.Path(resolve_path=True),
    default="camera_options.toml",
    help="TOML file with camera options",
)
@click.option(
    "--server",
    is_flag=True,
    help="Activate ZMQ server to send data to and control other python scripts",
)
@click.option(
    "--alternate-mode",
    type=int,
    default=0,
    help="Alternate mode (0 for first set of lights constant, 1 for second lights constant, 2 for alternation)"
)
@click.option(
    "--prefix",
    type=str,
    default=None,
    help="Only uses cameras whose IDs start with this string (None to use all IDs)"
)
@click.option(
    "--display-time-downsample",
    type=click.IntRange(0, 2**31 - 1),
    default=1,
    help="Display every Nth new preview frame. 0 pauses image updates."
)
@click.option(
    "--record-queue-frames",
    type=click.IntRange(min=1),
    default=RECORD_QUEUE_FRAMES,
    help="Recording queue frames per camera on each side of the connection. "
         "Queue RAM is roughly 2 x this value x frame bytes, plus writer batches."
)
@click.option(
    "--writer-buffer-mib", type=click.IntRange(min=0), default=0,
    help="Preallocated raw recording buffer per camera in MiB, in addition to ZMQ. "
         "A positive size enables a separate disk thread. 0 uses the original writer.",
)
@click.option(
    "--frame-writer-batch-size",
    type=int,
    default=20,
    help="Number of frames to accumulate before writing out to file"
)
@click.option(
    "-v", "--verbose",
    type=bool,
    is_flag=True,
    help="Verbose logging"
)
# fmt: on
def simple_preview(
    interface: str,
    buffer_size: int,
    socket_buffer_mib: int,
    zero_copy: bool,
    n_fake_cameras: int,
    camera_options: Optional[str],
    gain_db: Optional[float],
    roi_width: Optional[int],
    roi_height: Optional[int],
    roi_horizontal: Optional[str],
    roi_vertical: Optional[str],
    record: bool,
    writer_cores: Optional[int],
    acquisition_cores: Optional[int],
    jumbo_frames: bool,
    transmission_stagger_us: Optional[int],
    share_gui_core: bool,
    shared_gui_cores: Optional[int],
    receiver_realtime_priority: int,
    stream_stats: bool,
    stream_stats_interval: int,
    save_engine: str,
    display_downsample: int,
    display_colormap: Optional[str],
    hw_trigger: bool,
    trigger_device: str,
    trigger_port: Optional[str],
    light_mode: Optional[str],
    surface_illumination_percent: float,
    fluorescence_illumination_percent: float,
    surface_voltage: float,
    surface_polarity: str,
    fluorescence_voltage: float,
    light_settle_us: int,
    hw_trigger_rate: float,
    hw_trigger_pin_last: int,
    hw_trigger_pulse_width: Iterable[float],
    hw_trigger_pulse_low: Iterable[float],
    record_counters: int,
    duration: float,
    server: bool,
    alternate_mode: int,
    prefix: Optional[str],
    display_time_downsample: int,
    record_queue_frames: int,
    writer_buffer_mib: int,
    frame_writer_batch_size: int,
    verbose: bool,
    tuning=None,
):
    
    cli_params = locals().copy()
    del cli_params["tuning"]
    if writer_buffer_mib and (not record or save_engine != "raw"):
        raise click.UsageError("--writer-buffer-mib requires --record with the raw save engine")

    if gain_db is not None and (not np.isfinite(gain_db) or interface == "fake_custom"):
        raise click.UsageError("--gain-db requires a finite gain and an Aravis camera")
    if writer_cores is not None and not record:
        raise click.UsageError("--writer-cores requires --record")
    if zero_copy and interface == "fake_custom":
        raise click.UsageError("--zero-copy requires an Aravis camera")
    if share_gui_core and display_time_downsample != 0:
        raise click.UsageError("--share-gui-core requires --display-time-downsample 0")
    if share_gui_core and shared_gui_cores not in (None, 1):
        raise click.UsageError("--share-gui-core conflicts with --shared-gui-cores other than 1")
    if shared_gui_cores is None:
        shared_gui_cores = int(share_gui_core)
    if trigger_device == "nucleo" and not hw_trigger:
        raise click.UsageError("--trigger-device nucleo requires --hw-trigger")
    if trigger_device == "nucleo" and light_mode is None:
        light_mode = {0: "surface", 1: "fluorescence", 2: "alternate"}.get(alternate_mode)
        if light_mode is None:
            raise click.UsageError("Nucleo --alternate-mode must be 0, 1, or 2; or use --light-mode")
    if trigger_device != "nucleo" and light_mode is not None:
        raise click.UsageError("--light-mode requires --trigger-device nucleo")
    if trigger_device != "nucleo" and surface_polarity == "high":
        raise click.UsageError("--surface-polarity high requires --trigger-device nucleo")

    alternating = light_mode == "alternate" if trigger_device == "nucleo" else alternate_mode in (2, 3)
    fps_stride = 2 if hw_trigger and alternating else 1
    fps_unit = "FPS/channel" if fps_stride == 2 else "FPS"

    if verbose:
        logging.info("Setting logging to verbose")
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.INFO)

    try:
        gui_cpus, acquire_cpus, write_cpus = get_cpu_affinity(
            record, writer_cores=writer_cores, acquisition_cores=acquisition_cores, shared_gui_cores=shared_gui_cores)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if gui_cpus is not None:
        allowed = os.sched_getaffinity(0)
        click.get_current_context().call_on_close(lambda: os.sched_setaffinity(0, allowed))
        receiver_cpus = set(acquire_cpus)
        if shared_gui_cores:
            receiver_cpus.update(gui_cpus)
        logger.info("CPU affinity: GUI=%s, acquisition=%s, recording=%s", sorted(gui_cpus), acquire_cpus, write_cpus)
        logger.info("Aravis receiver CPUs: %s (shared GUI cores=%d)", sorted(receiver_cpus), shared_gui_cores)
    else:
        logger.info("CPU affinity is managed by the OS outside Linux")

    import dearpygui.dearpygui as dpg
    import cv2
    import socket
    import datetime
    import zmq
    from cammy.camera.aravis import (
        AravisCamera, acquisition_loop, plan_receive_socket_buffer, report_receive_socket_buffer,
        set_receiver_realtime_priority,
    )

    socket_buffer_request, socket_buffer_capacity = plan_receive_socket_buffer(socket_buffer_mib * 2**20)

    if zero_copy:
        from cammy.camera.buffers import check_zero_copy_support

        try:
            check_zero_copy_support()
        except RuntimeError as exc:
            raise click.ClickException(f"--zero-copy is unavailable with this Aravis/PyGObject: {exc}") from exc
        if record:
            # The buffered writer copies each frame out as it arrives, so it holds one at a time.
            check_zero_copy_buffers(buffer_size, record_queue_frames,
                                    1 if writer_buffer_mib else frame_writer_batch_size)
        else:
            check_zero_copy_buffers(buffer_size)

    basedir = os.path.dirname(os.path.abspath(__file__))
    font_path = str(shared_asset("assets/OpenSans-VariableFont_wdth,wght.ttf"))
    hostname = socket.gethostname()

    if server:
        context = zmq.Context()
        zsocket = context.socket(zmq.PAIR)
        zsocket.bind("tcp://*:50165")

        # communicate state of program
        logger.info("Sending CLI parameters to client...")
        zsocket.send_pyobj(cli_params)
        logger.info("Done")
    else:
        zsocket = None

    if display_colormap is None:
        display_colormap = mpl_to_cv2_colormap(colormap_default)
    else:
        display_colormap = mpl_to_cv2_colormap(display_colormap)

    if (camera_options is not None) and os.path.exists(camera_options):
        logging.info(f"Loading camera options from {camera_options}")
        camera_dct = toml.load(camera_options)
    else:
        camera_dct = {}

    cameras = {}
    ids = get_all_camera_ids(interface, n_cams=n_fake_cameras, prefix=prefix)
    if not ids:
        raise click.ClickException(
            f"No cameras found for interface={interface!r}, prefix={prefix!r}"
        )

    # TODO: TURN INTO AN AUTOMATIC CHECK, IF NO FRAMES ARE GETTING
    # ACQUIRED, PAUSE FOR 1 SEC AND RE-INITIALIZE
    # don't initialize streams, just alter settings
    override_x = roi_width is not None or roi_horizontal is not None
    override_y = roi_height is not None or roi_vertical is not None
    if override_x or override_y:
        roi_flags = (f"--{name.replace('_', '-')} {value}" for name, value in cli_params.items()
                     if name.startswith("roi_") and value is not None)
        logger.info("Requested ROI: %s", " ".join(roi_flags))
    skip_features = set()
    if override_x:
        skip_features.update(("OffsetX", "CenterX"))
    if override_y:
        skip_features.update(("OffsetY", "CenterY"))
    if roi_width is not None:
        skip_features.add("Width")
    if roi_height is not None:
        skip_features.add("Height")
    cameras = initialize_cameras(
        ids,
        camera_dct,
        skip_features=skip_features,
        jumbo_frames=jumbo_frames,
        record_counters=record_counters,
        buffer_size=buffer_size,
        fps_stride=fps_stride,
        zero_copy=zero_copy,
        socket_buffer_bytes=socket_buffer_request,
    )
    if not cameras:
        raise click.ClickException(
            "No cameras could be initialized; see the camera initialization errors above."
        )

    # de-reference, then initialize again, now with updated settings...
    del cameras
    gc.collect()
    time.sleep(2)

    cameras_metadata = {}
    bit_depth = {}
    spoof_cameras = {}
    trigger_pins = []
    cameras = initialize_cameras(
        ids,
        camera_dct,
        skip_features=skip_features,
        jumbo_frames=jumbo_frames,
        record_counters=record_counters,
        buffer_size=buffer_size,
        fps_stride=fps_stride,
        zero_copy=zero_copy,
        socket_buffer_bytes=socket_buffer_request,
    )
    if not cameras:
        raise click.ClickException(
            "No cameras could be initialized; see the camera initialization errors above."
        )
    if gain_db is not None:
        for camera_id, camera in cameras.items():
            try:
                camera.set_feature("GainAuto", "Off")
                camera.set_feature("Gain", str(gain_db))
            except Exception as exc:
                raise click.ClickException(f"{camera_id}: could not set gain to {gain_db} dB: {exc}") from exc
    if tuning is not None or override_x or override_y:
        # Restore even if stream allocation or a later camera fails during startup.
        for key, cam in cameras.items():
            try:
                native = cam.camera
                original = tuple(native.get_region())
                x, y, w, h = original
                ctx = click.get_current_context()
                for name in ("CenterX", "CenterY"):
                    if name in skip_features and native.is_feature_available(name) and native.get_boolean(name):
                        ctx.call_on_close(lambda c=native, n=name: c.set_boolean(n, True))
                        native.set_boolean(name, False)
                ctx.call_on_close(lambda c=native, r=original: set_region(c, r))
                # Bounds can shrink at a nonzero offset and reflect the current binning/decimation.
                if (override_x and x) or (override_y and y):
                    native.set_region(0 if override_x else -1, 0 if override_y else -1, -1, -1)
                full_width, full_height = native.get_width_bounds()[1], native.get_height_bounds()[1]
                bounds = (0 if override_x else x, 0 if override_y else y,
                          full_width if override_x else w, full_height if override_y else h)
                region = crop_region(native, bounds, w if roi_width is None else roi_width,
                                     h if roi_height is None else roi_height,
                                     roi_horizontal or "center", roi_vertical or "center")
                set_region(native, region)
                if tuning is not None:
                    tuning.sensor_regions[key] = (0, 0, full_width, full_height)
            except Exception as exc:
                raise click.ClickException(f"Could not crop {key}: {exc}") from exc
    transmission_delays = (apply_transmission_stagger(cameras, transmission_stagger_us)
                           if transmission_stagger_us is not None else {})

    @contextmanager
    def receiver_affinity():
        # Native Aravis receive threads inherit this mask on startup and after a crop.
        try:
            if gui_cpus is not None:
                os.sched_setaffinity(0, receiver_cpus)
            yield
        finally:
            if gui_cpus is not None:
                os.sched_setaffinity(0, gui_cpus)

    with receiver_affinity():
        for camera in cameras.values():
            camera.initialize_acquisition_stream()
    set_receiver_realtime_priority(receiver_realtime_priority)
    report_receive_socket_buffer(cameras.values(), socket_buffer_mib * 2**20, socket_buffer_capacity)
    for i, (k, v) in enumerate(cameras.items()):
        feature_dct = v.get_all_features()
        if k in transmission_delays:
            feature_dct["GevSCFTD"] = transmission_delays[k]
        feature_dct = dict(sorted(feature_dct.items()))

        # make sure we set so we know how to decode frame buffers
        # v._pixel_format = feature_dct["PixelFormat"]
        _bit_depth, _spoof_ims = get_pixel_format_bit_depth(feature_dct["PixelFormat"])
        bit_depth[k] = _bit_depth
        cameras_metadata[k] = feature_dct
        trigger_pins.append(hw_trigger_pin_last - i)  # work backwards from last
        for _spoof_name, _spoof_bit_depth in _spoof_ims.items():
            new_id = f"{k}-{_spoof_name}"
            spoof_cameras[new_id] = SpoofCamera(id=new_id)
            spoof_cameras[new_id]._width = v._width
            spoof_cameras[new_id]._height = v._height
            bit_depth[new_id] = _spoof_bit_depth
            v._spoof_cameras.append(spoof_cameras[new_id])

    # merge in spoof cameras, should be no key collisions
    cameras = cameras | spoof_cameras
    ids = ids | {_id: "spoof" for _id in spoof_cameras.keys()}

    cameras = dict(sorted(cameras.items()))
    ids = dict(sorted(ids.items()))

    recorders = []
    write_dtype = {}

    if hw_trigger:
        if len(hw_trigger_pulse_width) == 0 and tuning is None:
            if trigger_device == "nucleo" and hw_trigger_rate > 0:
                use_rate = hw_trigger_rate
            else:
                use_rate = np.round(
                    list(cameras.values())[0].get_feature("AcquisitionFrameRate")
                )
            use_period = 1 / use_rate
            print(f"Setting hw trigger pulse width to {use_period}")
            if trigger_device == "nucleo" and hw_trigger_pulse_low:
                if len(hw_trigger_pulse_low) != 1:
                    raise click.UsageError("Supply exposure widths when using multiple low intervals")
            else:
                hw_trigger_pulse_low = [.005]
            hw_trigger_pulse_width = [use_period - hw_trigger_pulse_low[0]]
            hw_trigger_rate = use_rate
        if trigger_device == "nucleo":
            from cammy.trigger.nucleo import NucleoTriggerDevice

            for camera_id, features in cameras_metadata.items():
                if (
                    features.get("ExposureMode") != "TriggerWidth"
                    or features.get("TriggerSelector") != "FrameStart"
                    or features.get("TriggerMode") != "On"
                    or features.get("TriggerActivation") != "RisingEdge"
                    or features.get("TriggerSource") in (None, "Software")
                ):
                    raise click.UsageError(
                        f"{camera_id}: Nucleo requires ExposureMode=TriggerWidth, "
                        "TriggerSelector=FrameStart, TriggerMode=On, "
                        "TriggerActivation=RisingEdge and a hardware "
                        "TriggerSource wired to D4 in the camera options TOML"
                    )
            if not hw_trigger_pulse_low:
                hw_trigger_pulse_low = [.002]
            try:
                trigger_dev = tuning.initial_trigger(cameras_metadata) if tuning is not None else NucleoTriggerDevice(
                    com=trigger_port,
                    mode=light_mode,
                    pulse_widths=hw_trigger_pulse_width,
                    pulse_widths_low=hw_trigger_pulse_low,
                    surface_illumination_percent=surface_illumination_percent,
                    fluorescence_illumination_percent=fluorescence_illumination_percent,
                    surface_voltage=surface_voltage,
                    surface_polarity=surface_polarity,
                    fluorescence_voltage=fluorescence_voltage,
                    light_settle_us=light_settle_us,
                )
            except ValueError as exc:
                raise click.UsageError(str(exc)) from exc
        else:
            from cammy.trigger.trigger import TriggerDevice

            hw_trigger_pulse_low = hw_trigger_pulse_low or [.002]
            if len(hw_trigger_pulse_low) == 1:
                hw_trigger_pulse_low = hw_trigger_pulse_low * len(hw_trigger_pulse_width)
            if len(hw_trigger_pulse_low) != len(hw_trigger_pulse_width):
                raise click.UsageError("Supply one low interval or one per exposure width")
            trigger_dev = TriggerDevice(
                com=trigger_port,
                pins=trigger_pins,
                duration=duration,
                alternate_mode=alternate_mode,
                pulse_widths=hw_trigger_pulse_width,
                pulse_widths_low=hw_trigger_pulse_low,
            )
    else:
        trigger_dev = None
        logger.info("Hardware triggering by Cammy is disabled.")

    zmq_addresses = {}
    if record:
        metadata_path = os.path.join(basedir, "metadata.toml")
        show_fields = toml.load(metadata_path)["show_fields"]
        init_timestamp = datetime.datetime.now()

        for key, features in cameras_metadata.items():
            if ids[key] in ("aravis", "all"):
                x, y, width, height = cameras[key].camera.get_region()
                features.update(OffsetX=x, OffsetY=y, Width=width, Height=height)
        recording_metadata = {
            "codec": "raw",
            "start_time": init_timestamp.isoformat(),
            "cameras": ids,
            "bit_depth": bit_depth,
            "camera_metadata": cameras_metadata,
            "cli_parameters": cli_params,
        }

        write_dtype, codec = get_output_format(save_engine, bit_depth)
        writer_buffer_bytes = writer_buffer_mib * 1024**2
        frame_bytes = {}
        if writer_buffer_bytes:
            for key, camera in cameras.items():
                size = camera._width * camera._height * np.dtype(write_dtype[key]).itemsize
                if not 0 < size * frame_writer_batch_size <= writer_buffer_bytes:
                    raise click.UsageError(f"{key}: a batch of {frame_writer_batch_size} frames "
                                           f"of {size} bytes must fit in --writer-buffer-mib {writer_buffer_mib}")
                frame_bytes[key] = size
        recording_metadata["codec"] = codec
        recording_metadata["pixel_format"] = write_dtype

        init_timestamp_str = init_timestamp.strftime("%Y%m%d%H%M%S-%f")

        save_path = os.path.abspath(f"session_{init_timestamp_str} ({hostname})")

        dpg.create_context()

        # https://github.com/hoffstadt/DearPyGui/issues/1380
        with dpg.font_registry():
            # Download font here: https://fonts.google.com/specimen/Open+Sans
            default_font_large = dpg.add_font(font_path, 24 * 2, tag="ttf-font-large")
            default_font_small = dpg.add_font(font_path, 20 * 2, tag="ttf-font-small")

        settings_tags = {}
        settings_vals = {}

        with dpg.window(width=500, height=300, no_resize=True, tag="settings"):
            for k, v in show_fields.items():
                settings_tags[k] = dpg.add_input_text(default_value=v, label=k)
            dpg.add_spacer(height=5)
            dpg.add_spacing(count=5)

            def button_callback(sender, app_data):
                for k, v in settings_tags.items():
                    settings_vals[k] = dpg.get_value(v)
                dpg.stop_dearpygui()

            dpg.add_button(label="START EXPERIMENT", callback=button_callback)
            dpg.bind_font(default_font_large)
            dpg.set_global_font_scale(0.5)

        dpg.create_viewport(width=300, height=300, title="Settings")
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("settings", True)
        dpg.start_dearpygui()
        dpg.destroy_context()

        recording_metadata["user_input"] = settings_vals

        if os.path.exists(save_path):
            raise RuntimeError(f"Directory {save_path} already exists")
        else:
            # dump in metadata
            os.makedirs(save_path)
            with open(os.path.join(save_path, "metadata.toml"), "w") as f:
                toml.dump(recording_metadata, f)

        # dump settings to toml file (along with start time of recording and hostname)
        for i, (_id, _cam) in enumerate(cameras.items()):
            zmq_addresses[_id] = f"inproc://recording-{i}"
            logger.debug(f"Setting zmq endpoint for {_id} to {zmq_addresses[_id]}")
            try:
                # Keep recording transport's native I/O threads off GUI/receive cores.
                if gui_cpus is not None:
                    os.sched_setaffinity(0, set(write_cpus))
                # inproc publishers and recorders must share the same context.
                cameras[_id].zmq_context = zmq.Context.instance()
                cameras[_id].zmq_publisher = cameras[_id].zmq_context.socket(zmq.PUSH)
                cameras[_id].zmq_publisher.setsockopt(zmq.SNDHWM, record_queue_frames)
                cameras[_id].zmq_publisher.setsockopt(zmq.LINGER, 0)     # Don't block on close
                cameras[_id].zmq_publisher.bind(zmq_addresses[_id])
            finally:
                if gui_cpus is not None:
                    os.sched_setaffinity(0, gui_cpus)
        
            timestamp_fields = ["frame_id", "device_timestamp", "system_timestamp"]
            if save_engine == "ffmpeg":
                _recorder = FfmpegVideoRecorder(
                    width=cameras[_id]._width,
                    height=cameras[_id]._height,
                    filename=os.path.join(save_path, f"{_id}.mkv"),
                    pixel_format=write_dtype[_id],
                    timestamp_fields=timestamp_fields,
                    batch_size=frame_writer_batch_size,
                )
            elif save_engine == "raw":
                raw_writer = RawVideoRecorder
                buffer_options = {}
                if writer_buffer_mib:
                    raw_writer = BufferedRawVideoRecorder
                    buffer_options = dict(frame_bytes=frame_bytes[_id], buffer_bytes=writer_buffer_bytes)
                _recorder = raw_writer(
                    filename=os.path.join(save_path, f"{_id}.dat"),
                    write_dtype=write_dtype[_id],
                    timestamp_fields=timestamp_fields,
                    batch_size=frame_writer_batch_size,
                    cpu_id=write_cpus[i % len(write_cpus)],
                    zmq_address=zmq_addresses[_id],
                    queue_frames=record_queue_frames,
                    **buffer_options,
                )
            else:
                raise RuntimeError(
                    f"Did not understanding VideoRecorder option {save_engine}"
                )

            _recorder.daemon = False
            _cam.recorder = _recorder
            recorders.append(_recorder)
    else:
        show_fields = {}
        save_path = None
        recording_metadata = None

    if server and (zsocket is not None):
        #  wait for ready signal
        # msg = zsocket.recv_pyobj()
        # communicate save path (by now it's been created)
        logger.info("Sending save path to client...")
        zsocket.send_pyobj(save_path)
        logger.info("Done")

    threads = {}
    acquisition_thread_shutdown_event = threading.Event()
    display_baseline = {}
    display_changed_at = None

    def start_readers():
        nonlocal display_changed_at
        display_changed_at = None
        display_baseline.clear()
        acquisition_thread_shutdown_event.clear()
        for i, (key, camera) in enumerate(cameras.items()):
            if tuning is not None and key in cameras_metadata:
                camera.reset_tune_trial(2 if trigger_dev.mode == "alternate" else 1)
            thread = threading.Thread(
                target=acquisition_loop, daemon=True,
                args=(camera, acquisition_thread_shutdown_event, acquire_cpus[i % len(acquire_cpus)]),
                kwargs={"publish_preview": key in texture_sizes},
            )
            threads[key] = thread
            thread.start()

    def stop_readers():
        acquisition_thread_shutdown_event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join()

    @contextmanager
    def pause_tune_readers():
        stop_readers()
        yield
        start_readers()

    def apply_regions(regions):
        """Reconfigure the affected streams while neither trigger nor readers are running."""
        previous = {}
        rejected = None
        try:
            trigger_dev.stop()
            stop_readers()
            for key in regions:
                cameras[key].stop_acquisition()
            with receiver_affinity():
                try:
                    for key, region in regions.items():
                        camera = cameras[key]
                        previous[key] = tuple(camera.camera.get_region())
                        camera.change_region(region)
                except Exception as exc:
                    rejected = f"Could not crop {key}. {exc}"
                    for key, region in previous.items():
                        cameras[key].change_region(region)
            for key in regions:
                camera = cameras[key]
                for name in ("SensorReadoutTime", "ReadoutTimeAbs", "ExposureOverlapTimeMax"):
                    if name in cameras_metadata[key]:
                        cameras_metadata[key][name] = camera.get_feature(name)
                update_tune_canvas(key)
                camera.start_acquisition()
            next_saturation.clear()
            start_readers()
            trigger_dev.start()
        except Exception as exc:
            raise click.ClickException(f"Could not resume ROI preview. Closing preview: {exc}") from exc
        if rejected:
            raise ValueError(rejected)

    # A tune texture spans all possible sensor-relative crops.
    display_sizes = {key: (c._width, c._height) for key, c in cameras.items()}
    display_offsets = {}
    tune_canvases = {}

    def update_tune_canvas(key):
        cam = cameras[key]
        x, y, _, _ = cam.camera.get_region()
        for image in [cam, *cam._spoof_cameras]:
            display_sizes[image.id] = tuning.sensor_regions[key][2:]
            display_offsets[image.id] = (x // display_downsample, y // display_downsample)
            if image.id in tune_canvases:
                canvas = tune_canvases[image.id]
                canvas[:, :, :3] = 0
                dpg.set_value(f"saturation_{image.id}", "Saturated pixels: —")

    # start a new context for acquisition
    dpg.create_context()
    images_on = tuning is None or tuning.display_on
    adjustable_display = not record and not share_gui_core
    menu_height = 28 if adjustable_display else 0
    if adjustable_display:
        def change_display_stride(sender, value):
            nonlocal display_time_downsample
            was_paused = display_time_downsample == 0
            display_time_downsample = value
            if tuning is not None:
                tuning.values["PREVIEW_TIME_DOWNSAMPLE"] = str(value)
                if not value or was_paused:
                    change_tune_display(sender, bool(value))

        with dpg.viewport_menu_bar():
            with dpg.menu(label="Display"):
                dpg.add_input_int(label="Every Nth frame (0 pauses images)", tag="preview_time_downsample", width=110,
                                  default_value=display_time_downsample, min_value=0, min_clamped=True,
                                  callback=change_display_stride)
    if tuning is not None:
        dpg.configure_app(manual_callback_management=True)
        tuning.pause_readers = pause_tune_readers
        gain_cameras = {key: cameras[key] for key in cameras_metadata}
        trial_camera = {image.id: cam for cam in gain_cameras.values() for image in (cam, *cam._spoof_cameras)}

        def trial_elapsed(now):
            return now - (trigger_dev.started_at if display_changed_at is None else display_changed_at)

        def change_tune_display(sender, enabled):
            nonlocal images_on, display_changed_at, display_time_downsample
            if enabled == images_on:
                return
            # Take a baseline without stopping acquisition or resetting the camera's frame-ID history.
            now = time.perf_counter()
            elapsed = trial_elapsed(now)
            display_changed_at = now
            for key, cam in gain_cameras.items():
                received, missed = cam.frame_count, cam.missed_frames
                prev_received, prev_missed = display_baseline.get(key, (0, 0))
                drops = missed - prev_missed
                total = received - prev_received + drops
                logger.info("%s %s display %s: %d missed / %d total (%.2f%% missed), %.1f received FPS",
                            key, tuning.mode, "on" if images_on else "off", drops, total,
                            100 * drops / total if total else 0, (received - prev_received) / elapsed if elapsed > 0 else 0)
                display_baseline[key] = (received, missed)
            images_on = enabled
            tuning.values["TUNE_DISPLAY"] = "on" if enabled else "off"
            if enabled and not display_time_downsample:
                display_time_downsample = 1
                dpg.set_value("preview_time_downsample", 1)
            dpg.set_value("tune_display", enabled)
            for key in cameras:
                dpg.configure_item(f"tune_images_{key}", show=enabled)
                # The texture registry uploads raw textures even for hidden image widgets.
                dpg.move_item(f"texture_{key}", parent=live_textures if enabled else parked_textures)
            last_seen_frame.clear()
            next_saturation.clear()

        for key in gain_cameras:
            update_tune_canvas(key)
        tuning.build_panel(dpg, gain_cameras, cameras_metadata, apply_regions, top=menu_height,
                           change_display=change_tune_display)

    # https://github.com/hoffstadt/DearPyGui/issues/1380
    with dpg.font_registry():
        # Download font here: https://fonts.google.com/specimen/Open+Sans
        default_font_large = dpg.add_font(font_path, 20 * 2, tag="ttf-font-large")
        default_font_small = dpg.add_font(font_path, 16 * 2, tag="ttf-font-small")

    # A status-only recording never enables preview, so it needs no camera textures.
    texture_sizes = display_sizes if tuning is not None or adjustable_display or display_time_downsample else {}
    parked_textures = dpg.add_stage() if texture_sizes else None
    with dpg.texture_registry(show=False) as live_textures:
        for _id, (width, height) in texture_sizes.items():
            blank_data = np.zeros(
                (
                    max(1, height // display_downsample),
                    max(1, width // display_downsample),
                    4,
                ),
                dtype="float32",
            )
            if tuning is not None:
                blank_data[:, :, 3] = 1
                tune_canvases[_id] = blank_data
            dpg.add_raw_texture(
                blank_data.shape[1],
                blank_data.shape[0],
                blank_data,
                tag=f"texture_{_id}",
                format=dpg.mvFormat_Float_rgba,
                parent=live_textures if images_on else parked_textures,
            )

    miss_status = {}
    fps_status = {}
    for _id, _cam in cameras.items():
        use_config = {}
        for k, v in camera_dct.get("display", {}).items():
            if k in _id:
                use_config = v

        with dpg.window(
            label=f"Camera {_id}",
            tag=f"Camera {_id}",
            no_collapse=True,
            no_scrollbar=True,
            autosize=tuning is not None or not texture_sizes,
        ):
            if tuning is not None:
                with dpg.group(tag=f"tune_images_{_id}", show=images_on):
                    dpg.add_image(f"texture_{_id}")
                    dpg.add_text("Saturated pixels: —", tag=f"saturation_{_id}")
            elif _id in texture_sizes:
                dpg.add_image(f"texture_{_id}")
                with dpg.group(horizontal=True):
                    dpg.add_slider_float(
                        tag=f"texture_{_id}_min",
                        width=(_cam._width // display_downsample) // 3,
                        **{**slider_defaults_min, **use_config.get("slider_defaults_min", {})},
                    )
                    dpg.add_slider_float(
                        tag=f"texture_{_id}_max",
                        width=(_cam._width // display_downsample) // 3,
                        **{**slider_defaults_max, **use_config.get("slider_defaults_max", {})},
                    )
            miss_status[_id] = dpg.add_text("0 missed frames / 0 total")
            fps_status[_id] = dpg.add_text(f"0 {fps_unit}")
            # add sliders/text boxes for exposure time and fps
            dpg.bind_font(default_font_small)
            dpg.set_global_font_scale(0.5)

    gui_x_offset = 0
    gui_y_offset = menu_height + (tuning.PANEL_HEIGHT if tuning is not None else 0)
    gui_x_max = tuning.PANEL_WIDTH if tuning is not None else 0
    gui_y_max = 0
    row_pos = 0
    for _id, _cam in cameras.items():
        cur_key = f"Camera {_id}"
        dpg.set_item_pos(cur_key, (gui_x_offset, gui_y_offset))

        width = display_sizes[_id][0] // display_downsample + 25
        height = display_sizes[_id][1] // display_downsample + 100

        gui_x_max = int(np.maximum(gui_x_offset + width, gui_x_max))
        gui_y_max = int(np.maximum(gui_y_offset + height, gui_y_max))

        row_pos += 1
        if row_pos == gui_ncols:
            row_pos = 0
            gui_x_offset = 0
            gui_y_offset += height
        else:
            gui_x_offset += width

    if server and (zsocket is not None):
        start_signal = zsocket.recv_pyobj()
        if start_signal == "START":
            logging.info("Sleeping for 5 seconds before starting acquisition...")
            time.sleep(5)  # allow fudge factor for other program to start
        else:
            raise RuntimeError(f"Did not understand signal {start_signal}")

    recording_errors = []
    try:
        # Configure the Nucleo while stopped, before arming any camera.
        if hw_trigger and trigger_device == "nucleo":
            trigger_dev.open()
        if tuning is not None and tuning.values["GAIN_DB"]:
            tuning.set_gain(gain_cameras, tuning.values["GAIN_DB"])
        for _recorder in recorders:
            _recorder.start()
        for _recorder in recorders:
            _recorder.ready.wait()
            if _recorder.error is not None:
                raise click.ClickException(f"Could not open recording {_recorder.filename}: {_recorder.error}")
        [_cam.start_acquisition() for _cam in cameras.values()]

        for _cam in cameras.values():
            _cam.count = 0

        dpg.create_viewport(title="Cammy tune" if tuning is not None else "Camera preview",
                            width=gui_x_max, height=gui_y_max)

        # dpg.set_viewport_vsync(False)
        # dpg.show_metrics()
        dpg.setup_dearpygui()
        dpg.show_viewport()

        # 3/7/23 REMOVED EXTRA START_ACQUISITION, PUT GPIO IN WEIRD STATE
        # [print(_cam.camera.get_trigger_source()) for _cam in cameras.values()]

        # push frame grabbing to separate thread...
        # https://github.com/AravisProject/aravis/issues/754

        start_time = None
        previous_stride = None
        last_seen_frame = {}
        # Initialize blank run previews on the first draw. Afterwards only changed images need an upload.
        active_textures = set(texture_sizes) if tuning is None else set()
        changed_textures = active_textures.copy()
        next_stream_stats = 0.0
        if tuning is not None:
            # Service input between small batches, even when all cameras deliver frames together.
            camera_ids = tuple(cameras)
            batches = [camera_ids[i:i + 2] for i in range(0, len(camera_ids), 2)]
            tune_batches = cycle(batches)
            batch_interval = 1 / (15 * len(batches))
            next_batch = 0.0
            next_saturation = {}

        start_readers()
        # Cameras and acquisition threads are ready before external timing starts.
        if hw_trigger and (trigger_dev is not None):
            trigger_dev.start()

        while dpg.is_dearpygui_running():
            preview_ids = cameras
            if tuning is not None:
                dpg.run_callbacks(dpg.get_callback_queue())
                now = time.monotonic()
                preview_ids = ()
                if now >= next_batch:
                    preview_ids = next(tune_batches)
                    next_batch = now + batch_interval
            if stream_stats and time.perf_counter() >= next_stream_stats:
                for _cam in cameras.values():
                    if isinstance(_cam, AravisCamera):
                        _cam.log_stream_statistics()
                next_stream_stats = time.perf_counter() + stream_stats_interval
            stride = display_time_downsample if images_on else 0
            if stride != previous_stride:
                display_counter = dict.fromkeys(cameras, 0)
                previous_stride = stride
            if start_time is None and any(cameras[key].frame_count for key in preview_ids):
                start_time = time.perf_counter()
            # Snapshot all live previews together before processing any of the images.
            dat = {key: cameras[key].display_frame if texture_sizes and images_on else (None, None) for key in preview_ids}
            for _id, _dat in dat.items():
                new_frame = _dat[0] is not None and _dat is not last_seen_frame.get(_id)
                if new_frame:
                    last_seen_frame[_id] = _dat
                    if stride and display_counter[_id] % stride == 0:
                        if tuning is not None:
                            disp_min, disp_max = 0, (1 << bit_depth[_id]) - 1
                            if now >= next_saturation.get(_id, 0):
                                percent = 100 * np.count_nonzero(_dat[0] >= disp_max) / _dat[0].size
                                dpg.set_value(f"saturation_{_id}", f"Saturated pixels: {percent:.3f}%")
                                next_saturation[_id] = now + .25
                        else:
                            disp_min = dpg.get_value(f"texture_{_id}_min")
                            disp_max = dpg.get_value(f"texture_{_id}_max")
                        height, width = _dat[0].shape
                        disp_img = cv2.resize(
                            _dat[0],
                            (max(1, width // display_downsample), max(1, height // display_downsample)),
                        )
                        plt_val = intensity_to_rgba_lut(
                            disp_img,
                            minval=disp_min,
                            maxval=disp_max,
                            colormap=display_colormap,
                        )
                        cv2.putText(
                            plt_val,
                            str(cameras[_id].frame_count),
                            txt_pos,
                            font,
                            1,
                            (1, 1, 1, 1),
                        )
                        if tuning is not None:
                            canvas = tune_canvases[_id]
                            h, w = plt_val.shape[:2]
                            x, y = display_offsets[_id]
                            # A sub-downsample ROI still occupies one display pixel at the edge.
                            x, y = min(x, canvas.shape[1] - w), min(y, canvas.shape[0] - h)
                            # The raw texture already references this persistent NumPy buffer.
                            canvas[y:y + h, x:x + w] = plt_val
                        else:
                            dpg.set_value(f"texture_{cameras[_id].id}", plt_val)
                            changed_textures.add(_id)

                    display_counter[_id] += 1
                    cameras[_id].count += 1
                if texture_sizes and not new_frame and tuning is None:
                    continue
                camera = trial_camera[_id] if tuning is not None else cameras[_id]
                miss_frames = camera.missed_frames
                total_frames = camera.total_frames
                cur_fps = camera.fps
                if tuning is not None:
                    prev_received, prev_missed = display_baseline.get(camera.id, (0, 0))
                    received_frames = camera.frame_count - prev_received
                    miss_frames -= prev_missed
                    total_frames = received_frames + miss_frames
                percent_missed = 100 * miss_frames / total_frames if total_frames else 0
                miss_text = f"{miss_frames} missed / {total_frames} total ({percent_missed:.1f}% missed)"
                if tuning is not None:
                    miss_text = f"Frame IDs: {miss_text}"
                if record:
                    writer = cameras[_id].recorder
                    recording_drops = getattr(camera, "recording_drops", 0)
                    recording_total = getattr(writer, "frames_written", 0) + recording_drops
                    recording_percent_missed = 100 * recording_drops / recording_total if recording_total else 0
                    miss_text += (
                        f"\nWriter: {recording_drops} missed / {recording_total} total "
                        f"({recording_percent_missed:.1f}% missed)"
                    )
                    if not writer.is_alive():
                        miss_text += " / WRITER STOPPED (see terminal)"
                dpg.set_value(miss_status[_id], miss_text)
                if tuning is not None:
                    elapsed = trial_elapsed(time.perf_counter())
                    received = received_frames / elapsed if elapsed > 0 else 0
                    fps_text = f"{received:.1f} received / {float(tuning.values['FPS']):g} target FPS"
                    if tuning.mode == "alternate" and cur_fps is not None and np.isfinite(cur_fps):
                        fps_text += f"\n{cur_fps:.1f} FPS/channel"
                    dpg.set_value(fps_status[_id], fps_text)
                elif cur_fps is not None:
                    dpg.set_value(fps_status[_id], f"{cur_fps:.0f} {fps_unit}")

            if duration > 0 and start_time is not None and time.perf_counter() - start_time > duration * 60:
                logging.info(f"Exceeded {duration} minutes, exiting...")
                break
            if server and (zsocket is not None):
                try:
                    dat = zsocket.recv_pyobj(flags=zmq.NOBLOCK)
                    if dat == "EXIT":
                        logger.info("Received stop signal, exiting...")
                        break
                except zmq.Again:
                    pass
            if tuning is None and texture_sizes:
                # A staged texture keeps its last GPU image but skips Dear PyGui's per-draw upload.
                for key in active_textures - changed_textures:
                    dpg.move_item(f"texture_{key}", parent=parked_textures)
                for key in changed_textures - active_textures:
                    dpg.move_item(f"texture_{key}", parent=live_textures)
                active_textures, changed_textures = changed_textures, set()
            dpg.render_dearpygui_frame()
            if not texture_sizes:
                # Status-only windows share CPU time with camera workers on the recording rig.
                time.sleep(0.1)
    finally:
        try:
            # Stop producers before asking writers to drain their inproc queues.
            if hw_trigger and (trigger_dev is not None):
                try:
                    if trigger_device == "nucleo":
                        trigger_dev.close()
                    else:
                        trigger_dev.stop()
                except Exception:
                    logger.exception("Could not stop the trigger controller")
            for _cam in cameras.values():
                try:
                    _cam.stop_acquisition()
                except Exception:
                    logger.exception("Could not stop camera %s", _cam.id)
            stop_readers()
            if tuning is not None and tuning.gains_changed:
                for key, camera in gain_cameras.items():
                    try:
                        tuning.set_gain({key: camera}, "")
                    except Exception:
                        logger.exception("Could not restore the original gain on %s", key)
            if server and (zsocket is not None):
                try:
                    zsocket.send_pyobj("EXIT", flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    logger.exception("Could not notify the client of shutdown")
            for _recorder in recorders:
                _recorder.stop()
            if recorders:
                logger.info("Draining recording queues and syncing files; waiting for writers...")
            for _recorder in recorders:
                if _recorder.ident is not None:
                    _recorder.join()
                if _recorder.error is not None:
                    recording_errors.append(_recorder.filename)
                    logger.error("Recording failed for %s: %s", _recorder.filename, _recorder.error)
            for _id, _cam in cameras.items():
                publisher = getattr(_cam, "zmq_publisher", None)
                if publisher is not None:
                    publisher.close(linger=0)
                if record:
                    logger.info("%s: %d frames written, %d recording queue drops", _id,
                                _cam.recorder.frames_written, getattr(_cam, "recording_drops", 0))
        finally:
            dpg.destroy_context()
    if recording_errors:
        raise click.ClickException("Recording failed: " + ", ".join(recording_errors))


@cli.command(name="save-intrinsics")
@click.argument("filename", type=click.Path(exists=False))
@click.option(
    "--interface", type=click.Choice(["aravis", "fake_custom", "all"]), default="all"
)
def save_intrinsics(
    filename: str,
    interface: str,
):
    ids = get_all_camera_ids(interface)
    cameras = initialize_cameras(ids, configs={})

    intrinsics = {}

    param_names = [
        "CalibFocalLengthX",
        "CalibFocalLengthY",
        "CalibOpticalCenterX",
        "CalibOpticalCenterY",
    ]

    distortion_vals = ["k1", "k2", "p1", "p2", "k3"]

    for k, v in cameras.items():
        intrinsics[k] = {}
        for _param in param_names:
            intrinsics[k][_param] = v.get_feature(_param)
        for i, _name in enumerate(distortion_vals):
            v.set_feature("CalibLensDistortionValueSelector", f"Value{i}")
            intrinsics[k][_name] = v.get_feature("CalibLensDistortionValue")

    with open(filename, "w") as f:
        toml.dump(intrinsics, f)


@cli.command(name="calibrate")
@click.argument("camera_options_file", type=click.Path(exists=True))
@click.option("--intrinsics-file", type=click.Path(exists=True), default=None)
@click.option(
    "--interface", type=click.Choice(["aravis", "fake_custom", "all"]), default="all"
)
@click.option("--display-colormap", type=str, default="gray")
@click.option("--record", is_flag=True, help="Save output to disk")
@click.option(
    "--detect-threshold-image", is_flag=True, help="Threshold image prior to detection"
)
@click.option(
    "--light-control",
    type=int,
    default=-1,
    help="Turn on specific light bank with arduino (<0 to skip)",
)
@click.option(
    "--display-downsample",
    type=int,
    default=1,
    help="Downsample images for display",
)
def calibrate(
    camera_options_file: str,
    intrinsics_file: str,
    interface: str,
    display_colormap: Optional[str],
    record: bool,
    detect_threshold_image: bool,
    light_control: int,
    display_downsample: int
):
    import cv2
    import socket
    import datetime
    import pickle
    import dearpygui.dearpygui as dpg
    from cammy.util import intrinsics_file_to_cv2
    from cammy.calibrate import (
        initialize_boards,
        estimate_pose,
        detect_charuco,
        threshold_image,
    )

    hostname = socket.gethostname()
    init_timestamp = datetime.datetime.now()
    init_timestamp_str = init_timestamp.strftime("%Y%m%d%H%M%S-%f")
    save_path = os.path.abspath(
        f"session_{init_timestamp_str} ({hostname}, calibration)"
    )

    if light_control >= 0:
        # logging.info(f"Trigger pins: {trigger_pins}")
        from cammy.trigger.trigger import TriggerDevice

        trigger_dev = TriggerDevice(
            pins=[], alternate_mode=light_control
        )
        trigger_dev.start()
    else:
        trigger_dev = None

    if intrinsics_file is not None:
        intrinsic_matrix, distortion_coeffs = intrinsics_file_to_cv2(intrinsics_file)
    else:
        intrinsic_matrix = None
        distortion_coeffs = None

    # INIT CHARUCO PARAMETERS
    if display_colormap is None:
        display_colormap = mpl_to_cv2_colormap(colormap_default)
    else:
        display_colormap = mpl_to_cv2_colormap(display_colormap)

    logging.info(f"Loading camera options from {camera_options_file}")
    camera_dct = toml.load(camera_options_file)

    # TODO: add multiple boards here, detect in loop, keep board with
    # largest number of markers...
    boards = initialize_boards(
        squares=camera_dct["charuco"]["squares"],
        marker_length=camera_dct["charuco"]["marker_length_mm"],
        square_length=camera_dct["charuco"]["square_length_mm"],
        num_slices=camera_dct["charuco"]["num_slices"],
        markers_per_slice=camera_dct["charuco"]["markers_per_slice"],
        ar_dict=camera_dct["charuco"]["aruco_dictionary"],
    )
    ids = get_all_camera_ids(interface)
    cameras = initialize_cameras(ids, configs=camera_dct)
    [_camera.initialize_acquisition_stream() for _camera in cameras.values()]

    metadata = {"calibration": {}}
    metadata["calibration"]["session_time"] = init_timestamp_str
    metadata["calibration"]["cameras"] = list(ids.keys())
    metadata["calibration"]["camera_internal_data"] = {}
    metadata["calibration"]["camera_internal_data"][
        "intrinsic_matrix"
    ] = intrinsic_matrix
    metadata["calibration"]["camera_internal_data"][
        "distortion_coeffs"
    ] = distortion_coeffs
    metadata["calibration"]["board"] = camera_dct["charuco"]

    dpg.create_context()

    bit_depth = {}
    disp_mins = {}
    disp_maxs = {}
    for k, v in cameras.items():
        feature_dct = v.get_all_features()
        feature_dct = dict(sorted(feature_dct.items()))
        _bit_depth, _spoof_ims = get_pixel_format_bit_depth(feature_dct["PixelFormat"])
        # v._pixel_format = feature_dct["PixelFormat"]
        bit_depth[k] = _bit_depth
        disp_mins[k] = 0
        disp_maxs[k] = 2**_bit_depth

    # append everything lists and dump to pickle
    with dpg.texture_registry(show=False):
        for _id, _cam in cameras.items():
            blank_data = np.zeros(
                (_cam._height, _cam._width, 3),
                dtype="float32",
            )
            dpg.add_raw_texture(
                _cam._width // display_downsample,
                _cam._height // display_downsample,
                blank_data,
                tag=f"texture_{_id}",
                format=dpg.mvFormat_Float_rgb,
            )

    for _id, _cam in cameras.items():
        use_config = {}
        for k, v in camera_dct["display"].items():
            if k in _id:
                use_config = v

        with dpg.window(
            label=f"Camera {_id}",
            tag=f"Camera {_id}",
            no_collapse=True,
            no_scrollbar=True,
        ):
            dpg.add_image(f"texture_{_id}")

    gui_x_offset = 0
    gui_y_offset = 0
    gui_x_max = 0
    gui_y_max = 0
    row_pos = 0
    for _id, _cam in cameras.items():
        cur_key = f"Camera {_id}"
        dpg.set_item_pos(cur_key, (gui_x_offset, gui_y_offset))

        width = _cam._width // display_downsample + 25
        height = _cam._height // display_downsample + 100

        gui_x_max = int(np.maximum(gui_x_offset + width, gui_x_max))
        gui_y_max = int(np.maximum(gui_y_offset + height, gui_y_max))

        row_pos += 1
        if row_pos == gui_ncols:
            row_pos = 0
            gui_x_offset = 0
            gui_y_offset += height
        else:
            gui_x_offset += width

    [_cam.start_acquisition() for _cam in cameras.values()]
    time.sleep(1)
    dpg.create_viewport(title="Camera preview", width=gui_x_max, height=gui_y_max)
    dpg.setup_dearpygui()
    dpg.show_viewport()

    # save everything in a pickle file...
    aruco_save_data = {
        _cam: {"corners": [], "ids": [], "board_idx": []} for _cam in cameras.keys()
    }
    charuco_save_data = {
        _cam: {"corners": [], "ids": [], "board_idx": []} for _cam in cameras.keys()
    }
    pose_save_data = {
        _cam: {"pose": [], "rvec": [], "tvec": []} for _cam in cameras.keys()
    }
    img_save_data = {_cam: [] for _cam in cameras.keys()}

    # https://stackoverflow.com/questions/13180941/how-to-kill-a-while-loop-with-a-keystroke
    import _thread

    def input_thread(a_list):
        input("Press enter to grab a new frame")
        a_list.append(True)

    frame_count = {}
    for _cam in cameras.keys():
        frame_count[_cam] = 0
    try:
        while dpg.is_dearpygui_running():
            a_list = []
            _thread.start_new_thread(input_thread, (a_list,))
            while not a_list:
                dpg.render_dearpygui_frame()

            [_cam.camera.software_trigger() for _cam in cameras.values()]
            time.sleep(0.1)
            dat = {}
            for _id, _cam in cameras.items():
                new_frame = None
                new_ts = None
                while new_frame is None:
                    _dat = _cam.try_pop_frame()
                    if _dat[0] is not None:
                        new_frame = _dat[0]
                        new_ts = _dat[1]
                dat[_id] = (new_frame, new_ts)

            for _id, _dat in dat.items():
                # import matplotlib.pyplot as plt
                # plt.imshow(_dat[0])
                # plt.show()
                height, width = _dat[0].shape
                plt_val = cv2.merge([_dat[0]] * 3)
                plt_val = plt_val.astype("uint8")
                # use_img = threshold_image(_dat[0].copy())
                proc_img = _dat[0].copy()
                # proc_img = cv2.normalize(_dat[0], None, 0, 255, cv2.NORM_MINMAX)
                # proc_img = cv2.equalizeHist(proc_img.astype("uint8"))
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                proc_img = clahe.apply(proc_img)
                # print(threshold_image)
                if detect_threshold_image:
                    print("Thresholding image...")
                    proc_img = threshold_image(proc_img)
                # smooth = cv2.GaussianBlur(proc_img, (95, 95), 0)
                # proc_img = cv2.divide(proc_img, smooth, scale=50)

                # TODO: add support for multiple boards here...
                # detect board with largest number of markers in FOV...
                aruco_dat, charuco_dat = detect_charuco(proc_img, boards)

                for _board_id, (_aruco_dat, _charuco_dat) in enumerate(
                    zip(aruco_dat, charuco_dat)
                ):
                    # add if we get more than three detections
                    if len(_aruco_dat[0]) > 3:
                        aruco_save_data[_id]["corners"].append(_aruco_dat[0])
                        aruco_save_data[_id]["ids"].append(_aruco_dat[1])
                        aruco_save_data[_id]["board_idx"].append(_board_id)
                        charuco_save_data[_id]["corners"].append(_charuco_dat[0])
                        charuco_save_data[_id]["ids"].append(_charuco_dat[1])
                        charuco_save_data[_id]["board_idx"].append(_board_id)
                        img_save_data[_id] += _dat

                        # draw results
                        plt_val = cv2.aruco.drawDetectedMarkers(
                            plt_val, *_aruco_dat, [0, 255, 255]
                        )
                        plt_val = cv2.aruco.drawDetectedCornersCharuco(
                            plt_val, *_charuco_dat, [255, 0, 0, 0]
                        )

                plt_val = cv2.putText(
                    plt_val, str(frame_count[_id]), txt_pos, font, 1, (255, 255, 255)
                )

                frame_count[_id] += 1
                # SKIP pose if we do not have intrinsic and distortion estimates.
                # TODO: add corner subpixel refinement...
                # if intrinsic_matrix is not None:
                #     pose, rvec, tvec = estimate_pose(
                #         *charuco_dat,
                #         intrinsic_matrix[_id],
                #         distortion_coeffs[_id],
                #         board,
                #     )

                #     pose_save_data[_id]["pose"].append(pose)
                #     pose_save_data[_id]["rvec"].append(rvec)
                #     pose_save_data[_id]["tvec"].append(tvec)
                #     plt_val = cv2.drawFrameAxes(
                #         plt_val, intrinsic_matrix[_id], distortion_coeffs[_id], rvec, tvec, 0.05
                #     )

                # convert to [0,1] float for dpg
                plt_val = plt_val.astype("float32") / 255.0
                if display_downsample > 1:
                    plt_val = cv2.resize(
                                plt_val,
                                (width // display_downsample, height // display_downsample),
                            )
                dpg.set_value(f"texture_{cameras[_id].id}", plt_val)

            dpg.render_dearpygui_frame()

    except (KeyboardInterrupt, EOFError):
        # save the data
        if record:
            logging.info("Saving data...")
            os.makedirs(save_path)
            save_dictionary = {}
            save_dictionary["pose"] = pose_save_data
            save_dictionary["img"] = img_save_data
            save_dictionary["charuco"] = charuco_save_data
            save_dictionary["aruco"] = aruco_save_data
            save_dictionary["camera_options"] = camera_dct
            with open(os.path.join(save_path, "calibration.pkl"), "wb") as f:
                pickle.dump(save_dictionary, f)
            with open(os.path.join(save_path, "metadata.toml"), "w") as f:
                toml.dump(metadata, f)
        [_cam.stop_acquisition() for _cam in cameras.values()]
        if trigger_dev is not None:
            trigger_dev.stop()
        logging.info("Done...")
        dpg.destroy_context()


if __name__ == "__main__":
    cli()

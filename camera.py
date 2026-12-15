import time
import numpy as np
import pyrealsense2 as rs


class Camera:
    """D455 color + depth(aligned to color, meters)."""

    def __init__(self, c):
        self.pipe = rs.pipeline()
        usb = rs.context().devices[0].get_info(rs.camera_info.usb_type_descriptor)
        if usb.startswith('2') and 'usb2' in c:      # USB2 can't carry the USB3 modes: fall back
            c = {**c, **c['usb2']}
        self.mode = f"USB{usb} {c['color_w']}x{c['color_h']}@{c['fps']}"
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, c['color_w'], c['color_h'], rs.format.bgr8, c['fps'])
        cfg.enable_stream(rs.stream.depth, c['depth_w'], c['depth_h'], rs.format.z16, c['fps'])
        prof = self.pipe.start(cfg)        # "busy" = another program has the camera: fail, don't reset it
        try:
            self.pipe.wait_for_frames(5000)
        except RuntimeError:
            # D455 on USB2 sometimes starts but never delivers frames; a hardware reset fixes it
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
            rs.context().devices[0].hardware_reset()
            time.sleep(8)
            prof = self.pipe.start(cfg)
            self.pipe.wait_for_frames(10000)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.temporal = rs.temporal_filter()
        it = prof.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        self.K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]])
        self.dist = np.array(it.coeffs[:5], float)

    def read(self):
        f = self.align.process(self.pipe.wait_for_frames(2000))
        color = np.asanyarray(f.get_color_frame().get_data()).copy()
        depth = np.asanyarray(self.temporal.process(f.get_depth_frame()).get_data()) * self.scale
        return color, depth.astype(np.float32), time.time()

    def stop(self):
        self.pipe.stop()

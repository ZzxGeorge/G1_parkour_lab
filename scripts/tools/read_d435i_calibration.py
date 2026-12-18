"""Run on the robot: read the selected depth stream, without changing calibration."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="d435i_calibration.json")
    parser.add_argument("--serial")
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    import pyrealsense2 as rs
    pipeline, config = rs.pipeline(), rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        device = profile.get_device()
        if "D435I" not in device.get_info(rs.camera_info.name).upper():
            raise RuntimeError("Selected device is not a D435i; select it with --serial")
        video = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intrinsic = video.get_intrinsics()
        sensor = device.first_depth_sensor()
        supported_profiles = []
        for item in sensor.get_stream_profiles():
            if item.is_video_stream_profile():
                v = item.as_video_stream_profile()
                supported_profiles.append(dict(stream=str(v.stream_type()), index=v.stream_index(),
                                               width=v.width(), height=v.height(),
                                               fps=v.fps(), format=str(v.format())))
        options = {}
        for option in sensor.get_supported_options():
            try:
                options[str(option)] = sensor.get_option(option)
            except RuntimeError:
                pass
        stamps = []
        for _ in range(31):
            frame = pipeline.wait_for_frames().get_depth_frame()
            stamps.append({"frame": frame.get_frame_number(), "timestamp_ms": frame.get_timestamp(),
                           "domain": str(frame.get_frame_timestamp_domain())})
        result = dict(model=device.get_info(rs.camera_info.name),
                      serial=device.get_info(rs.camera_info.serial_number),
                      firmware=device.get_info(rs.camera_info.firmware_version),
                      fps=video.fps(), format="z16", aligned_to_rgb=False,
                      depth_scale_m=sensor.get_depth_scale(),
                      intrinsics={k: getattr(intrinsic, k) for k in ("width", "height", "fx", "fy", "ppx", "ppy")},
                      options=options, timestamps=stamps, supported_depth_sensor_profiles=supported_profiles)
        result["intrinsics"].update(model=str(intrinsic.model), coeffs=list(intrinsic.coeffs))
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved calibration and 31 depth timestamps to {args.output}")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()

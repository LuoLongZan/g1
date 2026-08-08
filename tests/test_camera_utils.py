from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

# Match the application's import order: scene/__init__.py initializes the
# package and then imports camera_utils.
import scene  # noqa: F401
import utils.camera_utils as camera_utils


class CameraUtilsTest(TestCase):
    def test_load_cam_resizes_multi_rig_image_to_global_resolution(self):
        args = SimpleNamespace(
            local_sampling=False,
            distributed_dataset_storage=False,
            time_image_loading=False,
        )
        cam_info = SimpleNamespace(
            width=1435,
            height=1074,
            image_path="mismatched-rig-image.jpg",
        )
        opened_image = SimpleNamespace(close=lambda: None)
        observed = {}

        def fake_pil_to_torch(
            image, resolution, parsed_args, log_file, decompressed_image=None
        ):
            observed["image"] = image
            observed["resolution"] = resolution
            observed["args"] = parsed_args
            return torch.zeros((3, resolution[1], resolution[0]))

        with (
            patch.object(camera_utils, "get_args", return_value=args),
            patch.object(camera_utils, "get_log_file", return_value=None),
            patch.object(camera_utils.utils, "get_img_width", return_value=1436),
            patch.object(camera_utils.utils, "get_img_height", return_value=1077),
            patch.object(camera_utils.Image, "open", return_value=opened_image),
            patch.object(camera_utils, "PILtoTorch", side_effect=fake_pil_to_torch),
        ):
            loaded = camera_utils.loadCam(None, 0, cam_info, return_image=True)

        self.assertEqual(
            observed,
            {
                "image": opened_image,
                "resolution": (1436, 1077),
                "args": args,
            },
        )
        self.assertEqual(loaded.shape, (3, 1077, 1436))


if __name__ == "__main__":
    main()

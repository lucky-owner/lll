"""Deterministic baseline-regression check: renders one training view with
the current code (adaptive off, default 4 vertices) and prints the hash of
the rendered image. Run against the pre-change code (git stash) and compare.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from smoke_ba_svg import load_model, settings_from_cam  # noqa: E402
from gaussian_renderer import render_fn_dict  # noqa: E402
from scene.direct_light_map import DirectLightMap  # noqa: E402


def main():
    torch.manual_seed(0)
    scene, gaussians, dataset, opt, pipe, first_iter = load_model()
    gaussians.update_radiace(pipe.sample_num)
    gaussians.add_radiance_to_optimizer()

    render_fn = render_fn_dict["render_relight"]
    env = DirectLightMap(dataset.env_resolution, opt.light_init)
    env.training_setup(opt)
    pbr_kwargs = {"sample_num": pipe.sample_num, "env_light": env}
    cam = scene.getTrainCameras()[0]
    bg = torch.zeros(3, device="cuda")
    pkg = render_fn(cam, gaussians, pipe, bg, opt=opt, is_training=True,
                    dict_params=pbr_kwargs, iteration=first_iter + 1)
    loss = pkg["loss"]
    loss.backward()
    gaussians.step()

    with torch.no_grad():
        pkg2 = render_fn(cam, gaussians, pipe, bg, opt=opt, is_training=False,
                         dict_params=pbr_kwargs)
        img = pkg2["pbr"]
        h = sum(img.flatten()[::997].tolist())
        print(f"loss={loss.item():.6f}")
        print(f"probe_sum={h:.6f}")
        print(f"img_mean={img.mean().item():.8f} img_std={img.std().item():.8f}")


if __name__ == "__main__":
    main()

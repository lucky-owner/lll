#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render_fn_dict
from torchvision.utils import save_image
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene, GaussianModel
from scene.direct_light_map import DirectLightMap
from lpipsPyTorch import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr



def render_set(model_path, name, iteration, views, gaussians, pipeline, background,
               pbr_kwargs=None, out_suffix=""):
    if out_suffix:
        name = name + out_suffix
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "normal")
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(normal_path, exist_ok=True)
    if gaussians.use_pbr:
        base_color_path = os.path.join(model_path, name, "ours_{}".format(iteration), "base_color")
        roughness_path = os.path.join(model_path, name, "ours_{}".format(iteration), "roughness")
        lights_path = os.path.join(model_path, name, "ours_{}".format(iteration), "lights")
        local_lights_path = os.path.join(model_path, name, "ours_{}".format(iteration), "local_lights")
        # global_lights_path = os.path.join(model_path, name, "ours_{}".format(iteration), "global_lights")
        visibility_path = os.path.join(model_path, name, "ours_{}".format(iteration), "visibility")
        indirect_path = os.path.join(model_path, name, "ours_{}".format(iteration), "indirect")
        makedirs(base_color_path, exist_ok=True)
        makedirs(roughness_path, exist_ok=True)
        makedirs(lights_path, exist_ok=True)
        makedirs(local_lights_path, exist_ok=True)
        # makedirs(global_lights_path, exist_ok=True)
        makedirs(visibility_path, exist_ok=True)
        makedirs(indirect_path, exist_ok=True)
    

    psnr_test = 0.0
    ssim_test = 0.0
    lpips_test = 0.0
    render_fn = render_fn_dict[args.type]
    if getattr(args, "native_packed", False):
        # RA-SVG native packed path: material from packed M1/M4 pools
        from gaussian_renderer.svgss_packed import render_packed
        packed_path = args.checkpoint.replace(".pth", "_packed.pth")
        assert os.path.exists(packed_path), f"packed ckpt missing: {packed_path}"
        print("Native packed rendering from {}".format(packed_path))
        _packed = torch.load(packed_path, weights_only=False)

        def render_fn(view, pc, pipe, bg, dict_params=None):
            return render_packed(view, pc, pipe, bg, _packed, dict_params=dict_params)
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        results = render_fn(view, gaussians, pipeline, background, dict_params=pbr_kwargs)
        gt = view.original_image[0:3, :, :]
        mask = view.image_mask.cuda()
        save_image(torch.cat((results["render"], mask), dim=0), os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        save_image(torch.cat((gt, mask), dim=0), os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        save_image(torch.cat(((results["normal"] * 0.5 + 0.5), mask), dim=0), os.path.join(normal_path, '{0:05d}'.format(idx) + ".png"))

        # save_image(gt * mask, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        # save_image((results["normal"] * 0.5 + 0.5) * mask,  os.path.join(normal_path, '{0:05d}'.format(idx) + ".png"))
        
        if gaussians.use_pbr:
            save_image(torch.cat((results["pbr"], mask), dim=0) , os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["base_color"], mask), dim=0), os.path.join(base_color_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["roughness"], mask), dim=0), os.path.join(roughness_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["lights"], mask), dim=0), os.path.join(lights_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["local_lights"], mask), dim=0), os.path.join(local_lights_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["visibility"], mask), dim=0), os.path.join(visibility_path, '{0:05d}'.format(idx) + ".png"))
            save_image(torch.cat((results["indirect"], mask), dim=0), os.path.join(indirect_path, '{0:05d}'.format(idx) + ".png"))
        
        img = results["pbr"] if gaussians.use_pbr else results["render"]
        with torch.no_grad():
            psnr_test += psnr(img, gt).mean().double()
            ssim_test += ssim(img, gt).mean().double()
            lpips_test += lpips(img, gt, net_type='vgg').mean().double()

    psnr_test /= len(views)
    ssim_test /= len(views)
    lpips_test /= len(views)
    with open(os.path.join(model_path, f"metric_{name}.txt"), "w") as f:
        f.write(f"psnr: {psnr_test}\n")
        f.write(f"ssim: {ssim_test}\n")
        f.write(f"lpips: {lpips_test}\n")
    print("\nEvaluating {}: PSNR {} SSIM {} LPIPS {}".format(name, psnr_test, ssim_test, lpips_test))

def render_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, render_type=args.type)
        scene = Scene(dataset, gaussians, shuffle=False)
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        if args.checkpoint:
            print("Create Gaussians from checkpoint {}".format(args.checkpoint))
            iteration = gaussians.create_from_ckpt(args.checkpoint, restore_optimizer=True)

            if getattr(args, "ablate_from", None):
                # 渲染级参数消融：底座 ckpt 的指定参数换成 ablate_from 的值。
                # env 字段额外把环境光换成 ablate_from 同目录的 env_light ckpt。
                ABLATE_FIELDS = {
                    "normal": 2, "shs_dc": 3, "shs_rest": 4, "opacity": 7,
                    "base_color": 15, "roughness": 16, "radiance_ratio": 22,
                }
                abl_fields = [f.strip() for f in
                               getattr(args, "ablate_fields", "").split(",") if f.strip()]
                if abl_fields == ["all"]:
                    abl_fields = list(ABLATE_FIELDS)
                (abl_args, _) = torch.load(args.ablate_from, map_location="cuda",
                                           weights_only=False)
                for f in abl_fields:
                    if f == "env":
                        continue
                    tgt = getattr(gaussians, "_" + f)
                    src = abl_args[ABLATE_FIELDS[f]].to(tgt.device)
                    assert src.shape == tgt.shape, \
                        f"{f}: {tuple(src.shape)} vs {tuple(tgt.shape)}"
                    with torch.no_grad():
                        tgt.copy_(src)
                    print(f"[ablate-nvs] {f} <- {args.ablate_from}")
        elif scene.loaded_iter:
            gaussians.load_ply(os.path.join(dataset.model_path,
                                            "point_cloud",
                                            "iteration_" + str(scene.loaded_iter),
                                            "point_cloud.ply"))
            iteration = scene.loaded_iter
        else:
            gaussians.create_from_pcd(scene.scene_info.point_cloud, scene.cameras_extent)
            iteration = scene.loaded_iter

        pbr_kwargs = dict()
        if iteration is not None and gaussians.use_pbr:
            # gaussians.update_visibility(args.sample_num)
            gaussians.update_radiace(args.sample_num)
        
            pbr_kwargs['sample_num'] = args.sample_num
            print("Using global incident light for regularization.")
            direct_env_light = DirectLightMap(args.env_resolution)
            
            if args.checkpoint:
                env_checkpoint = os.path.dirname(args.checkpoint) + "/env_light_" + os.path.basename(args.checkpoint)
                print("Trying to load global incident light from ", env_checkpoint)
                if os.path.exists(env_checkpoint):
                    direct_env_light.create_from_ckpt(env_checkpoint, restore_optimizer=True)
                    print("Successfully loaded!")
                else:
                    print("Failed to load!")
                pbr_kwargs["env_light"] = direct_env_light
                if getattr(args, "ablate_from", None) and "env" in getattr(
                        args, "ablate_fields", "").split(","):
                    abl_env_path = os.path.dirname(args.ablate_from) + "/env_light_" \
                        + os.path.basename(args.ablate_from)
                    (abl_env, _) = torch.load(abl_env_path, map_location="cuda",
                                             weights_only=False)
                    with torch.no_grad():
                        direct_env_light.env.copy_(abl_env[0].to(direct_env_light.env.device))
                    print(f"[ablate-nvs] env <- {abl_env_path}")

        
    out_suffix = ("_" + args.out_tag) if getattr(args, "out_tag", "") else ""
    if not skip_train:
         render_set(dataset.model_path, "train", iteration, scene.getTrainCameras(4), gaussians, pipeline, background, pbr_kwargs, out_suffix)

    if not skip_test:
        render_set(dataset.model_path, "test", iteration, scene.getTestCameras(4), gaussians, pipeline, background, pbr_kwargs, out_suffix)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('-t', '--type', choices=['render', 'normal', 'render_relight'], default='render')
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    parser.add_argument("--native_packed", action="store_true",
                        help="use the native packed renderer (RA-SVG M1/M4 pools)")
    parser.add_argument("--ablate_from", type=str, default=None,
                        help="渲染级参数消融：把 --ablate_fields 指定参数换成该 ckpt 的值")
    parser.add_argument("--ablate_fields", type=str, default="",
                        help="逗号分隔：normal,shs_dc,shs_rest,opacity,base_color,"
                             "roughness,radiance_ratio,env 或 all")
    parser.add_argument("--out_tag", type=str, default="",
                        help="输出目录/metric 文件名后缀（消融时避免覆盖基准）")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), pipeline.extract(args), args.skip_train, args.skip_test)
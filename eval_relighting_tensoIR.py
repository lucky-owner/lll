import json
import os
from gaussian_renderer import render_fn_dict
import numpy as np
import torch
from scene import GaussianModel
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene.cameras import Camera
from scene.envmap import EnvLight
from utils.graphics_utils import focal2fov, fov2focal
from utils.graphics_utils import rgb_to_srgb, srgb_to_rgb
from torchvision.utils import save_image
from tqdm import tqdm
from lpipsPyTorch import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr, mse
from scene.utils import load_img_rgb
import warnings
warnings.filterwarnings("ignore")

import cv2


def load_json_config(json_file):
    if not os.path.exists(json_file):
        return None

    with open(json_file, 'r', encoding='UTF-8') as f:
        load_dict = json.load(f)

    return load_dict


if __name__ == '__main__':
    # Set up command line argument parser
    parser = ArgumentParser(description="Composition and Relighting for Relightable 3D Gaussian")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    parser.add_argument('-e', '--envmap_path', default=None, help="Env map path")
    parser.add_argument('-bg', "--background_color", type=float, default=1,
                        help="If set, use it as background color")
    parser.add_argument('-o', '--output_folder_name', default="test_rli", help="output folder name")
    parser.add_argument('--native_packed', action="store_true",
                        help="use the native packed renderer (RA-SVG M1/M4 pools; "
                             "material comes from chkpnt*_rasvg_packed.pth)")
    parser.add_argument('--seed', type=int, default=None,
                        help="固定 update_radiace/calculate_radiance 的采样种子，"
                             "使 dense 与 native 完全 paired（hotdog 方差收尾用）")
    parser.add_argument('--ablate_from', type=str, default=None,
                        help="渲染级参数消融：以 -c 的 ckpt 为底座，把 --ablate_fields "
                             "指定的参数换成该 ckpt 的值（校准/种子/渲染流程全不变）")
    parser.add_argument('--ablate_fields', type=str, default="",
                        help="逗号分隔字段：normal,shs_dc,shs_rest,opacity,"
                             "base_color,roughness,radiance_ratio 或 all")
    parser.add_argument('--envs', type=str, default=None,
                        help="逗号分隔的环境子集（默认全部五个）")

    args = get_combined_args(parser)
    dataset = model.extract(args)
    pipe = pipeline.extract(args)

    # load gaussians
    gaussians = GaussianModel(model.sh_degree, render_type="render_relight")
    
    if args.checkpoint:
        print("Create Gaussians from checkpoint {}".format(args.checkpoint))
        iteration = gaussians.create_from_ckpt(args.checkpoint, restore_optimizer=False)
    else:
        raise NotImplementedError

    if getattr(args, "ablate_from", None):
        # 渲染级参数消融：底座 ckpt 的指定参数被替换为 ablate_from 的值，
        # 其余流程（albedo 校准、seed、radiance、渲染）不变，结果可与已有
        # metric 直接相减，用于定位换光渲染退化的参数载体。
        ABLATE_FIELDS = {
            "normal": 2, "shs_dc": 3, "shs_rest": 4, "opacity": 7,
            "base_color": 15, "roughness": 16, "radiance_ratio": 22,
        }
        fields = [f.strip() for f in getattr(args, "ablate_fields", "").split(",")
                  if f.strip()]
        if fields == ["all"]:
            fields = list(ABLATE_FIELDS)
        unknown = [f for f in fields if f not in ABLATE_FIELDS]
        if unknown:
            raise ValueError(f"未知消融字段 {unknown}，可选 {list(ABLATE_FIELDS)} 或 all")
        (abl_args, _) = torch.load(args.ablate_from, map_location="cuda", weights_only=False)
        for f in fields:
            tgt = getattr(gaussians, "_" + f)
            src = abl_args[ABLATE_FIELDS[f]].to(tgt.device)
            assert src.shape == tgt.shape, f"{f}: {tuple(src.shape)} vs {tuple(tgt.shape)}"
            with torch.no_grad():
                tgt.copy_(src)
            print(f"[ablate] {f} <- {args.ablate_from}")
        
    # deal with each item
    test_transforms_file = os.path.join(args.source_path, "transforms_test.json")
    contents = load_json_config(test_transforms_file)

    fovx = contents["camera_angle_x"]
    frames = contents["frames"]

    task_dict = {
        "env6": {
            "capture_list": ["pbr","base_color", "lights", "local_lights", "direct", "visibility"],
            "envmap_path": "env_map/envmap6.exr",
        },
        # Synthetic4Relight 数据集的两个测试光照（test_rli/{envname}_{idx:03d}.png）
        "envmap6": {
            "capture_list": ["pbr", "base_color", "lights", "local_lights", "direct", "visibility"],
            "envmap_path": "env_map/envmap6.exr",
        },
        "envmap12": {
            "capture_list": ["pbr", "base_color", "lights", "local_lights", "direct", "visibility"],
            "envmap_path": "env_map/envmap12.exr",
        },
        "bridge": {
            "capture_list": ["pbr",  "base_color", "lights", "local_lights", "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/bridge.hdr",
        },
        "snow": {
            "capture_list": ["pbr", "base_color", "lights", "local_lights",  "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/snow.hdr",
        },
        "city": {
            "capture_list": ["pbr", "base_color", "lights", "local_lights",  "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/city.hdr",
        },
        "fireplace": {
            "capture_list": ["pbr", "base_color", "lights", "local_lights",  "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/fireplace.hdr",
        },
        "forest": {
            "capture_list": ["pbr",  "base_color", "lights", "local_lights", "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/forest.hdr",
        },
        "night": {
            "capture_list": ["pbr",  "base_color", "lights", "local_lights",  "direct",  "visibility"],
            "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/night.hdr",
        },


        # "env6": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/envmap6.exr",
        # },
        # "bridge": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/bridge.hdr",
        # },
        # "snow": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/snow.hdr",
        # },
        # "city": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/city.hdr",
        # },
        # "fireplace": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/fireplace.hdr",
        # },
        # "forest": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/forest.hdr",
        # },
        # "night": {
        #     "capture_list": ["pbr", "base_color"],
        #     "envmap_path": "env_map/Environment_Maps/high_res_envmaps_1k/night.hdr",
        # },
    }

    bg = 1 if dataset.white_background else 0
    background = torch.tensor([bg, bg, bg], dtype=torch.float32, device="cuda")
    render_fn = render_fn_dict['render_relight']
    if args.native_packed:
        # RA-SVG native packed path: the gm still carries geometry/SH/radiance
        # (loaded above from the compressed ckpt); material parameters come
        # exclusively from the packed M1/M4 pools.
        from gaussian_renderer.svgss_packed import render_packed
        packed_path = args.checkpoint.replace(".pth", "_packed.pth")
        assert os.path.exists(packed_path), f"packed ckpt missing: {packed_path}"
        print("Native packed rendering from {}".format(packed_path))
        _packed = torch.load(packed_path, weights_only=False)

        def render_fn(viewpoint_camera, **kw):
            kw.pop("is_training", None)
            return render_packed(viewpoint_camera, kw.pop("pc"), kw.pop("pipe"),
                                 kw.pop("bg_color"), _packed, dict_params=kw.pop("dict_params"))
    # gaussians.update_visibility(args.sample_num)
    # gaussians.update_radiace()
    
     
    results_dir = os.path.join(args.model_path, args.output_folder_name)
    # Synthetic4Relight 数据集：GT 布局为 test_rli/{envname}_{idx:03d}.png（平铺、
    # 环境名在前），且无 GT normal；TensoIR 保持原 file_path+rgba_{env} 拼接
    is_syn4 = "Synthetic4Relight" in args.source_path
    task_names = ["bridge", "city", "fireplace", "forest", "night"]
    if getattr(args, "envs", None):
        # 允许指定 task_dict 中任意环境（Synthetic4Relight 的 envmap6/envmap12）
        task_names = [t.strip() for t in args.envs.split(",")
                      if t.strip() in task_dict]
    #task_names = ["fireplace", "forest", "night"]

    for task_name in task_names:
        task_dir = os.path.join(results_dir, task_name)
        os.makedirs(task_dir, exist_ok=True)
        light = EnvLight(path=task_dict[task_name]["envmap_path"], scale=1)
        if args.seed is not None:  # 方案A：两处随机消耗点前重置，dense/native paired
            torch.manual_seed(args.seed)
            np.random.seed(args.seed % (2 ** 31))
        gaussians.update_radiace(args.sample_num, light.envmap)
        # gaussians.update_radiace(128)

        render_kwargs = {
            "pc": gaussians,
            "pipe": pipe,
            "bg_color": background,
            "is_training": False,
            "dict_params": {
                "env_light": light,
                "sample_num": args.sample_num,
            },
        }
        
        if "/air_baloons/" in args.model_path:
            gaussians.base_color_scale = torch.tensor([1.3746, 0.6428, 0.7279], dtype=torch.float32, device="cuda") / 1.5
        elif "/chair/" in args.model_path:
            gaussians.base_color_scale = torch.tensor([1.8865, 1.9675, 1.7410], dtype=torch.float32, device="cuda") / 2
        elif "/hotdog/" in args.model_path:
            gaussians.base_color_scale = torch.tensor([2.6734, 2.0917, 1.2587], dtype=torch.float32, device="cuda") / 2
        elif "/jugs/" in args.model_path:
            # gaussians.base_color_scale = torch.tensor([1.1916, 0.9296, 0.5684], dtype=torch.float32, device="cuda")
            gaussians.base_color_scale = torch.tensor([1.0044, 0.9253, 0.7648], dtype=torch.float32, device="cuda") / 2
        elif "/armadillo/" in args.model_path:
            gaussians.base_color_scale = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
        
        gaussians.base_color_scale = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")

        psnr_pbr = 0.0
        ssim_pbr = 0.0
        lpips_pbr = 0.0
        mse_pbr = 0.0
        
        psnr_albedo = 0.0
        ssim_albedo = 0.0
        lpips_albedo = 0.0
        mse_albedo = 0.0
        
        mse_roughness = 0.0
        mse_normal = 0.0
        
        capture_list = task_dict[task_name]["capture_list"]
        for capture_type in capture_list:
            capture_type_dir = os.path.join(task_dir, capture_type)
            os.makedirs(capture_type_dir, exist_ok=True)

        os.makedirs(os.path.join(task_dir, "gt"), exist_ok=True)
        os.makedirs(os.path.join(task_dir, "gt_albedo"), exist_ok=True)
        os.makedirs(os.path.join(task_dir, "gt_roughness"), exist_ok=True)
        os.makedirs(os.path.join(task_dir, "gt_pbr_env"), exist_ok=True)
        envname = os.path.splitext(os.path.basename(task_dict[task_name]["envmap_path"]))[0]
        
        count = 0
        albedo_scale = 0
        # albedo scale
        for idx, frame in enumerate(tqdm(frames, leave=False)):
            if is_syn4:
                image_path = os.path.join(args.source_path, "test_rli", f"{envname}_{idx:03d}.png")
            else:
                image_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "rgba_"+envname+".png")
            # image_path = os.path.join(args.source_path, "test_rli/" + frame["file_path"].split("/")[-1] + "_" + envname + ".png")
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_rgba = load_img_rgb(image_path)
            image = image_rgba[..., :3]
            mask = image_rgba[..., 3:]

            gt_image = torch.from_numpy(image).permute(2, 0, 1).float().cuda()
            mask = torch.from_numpy(mask).permute(2, 0, 1).float().cuda()
            
            H = image.shape[0]
            W = image.shape[1]
            fovy = focal2fov(fov2focal(fovx, W), H)

            custom_cam = Camera(colmap_id=0, R=R, T=T,
                                FoVx=fovx, FoVy=fovy, fx=None, fy=None, cx=None, cy=None,
                                image=torch.zeros(3, H, W), image_name=None, uid=0)
            with torch.no_grad():
                render_pkg = render_fn(viewpoint_camera=custom_cam, **render_kwargs)

            render_albedo = srgb_to_rgb(render_pkg["base_color"])
            img_mask = render_albedo.mean(dim=0) > 0
            if is_syn4:
                albedo_path = os.path.join(args.source_path, "test", f"{idx:03d}_albedo.png")
            else:
                albedo_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "albedo.png")
            albedo_rgba = load_img_rgb(albedo_path)
            gt_albedo = torch.from_numpy(albedo_rgba[..., :3]).permute(2, 0, 1).float().cuda()
            # gt_albedo = rgb_to_srgb(gt_albedo)

            render_albedo = render_albedo.permute(1, 2, 0)[img_mask]
            gt_albedo = gt_albedo.permute(1, 2, 0)[img_mask]

            albedo_scale += (gt_albedo / render_albedo).clamp(1e-6, 10).median(dim=0).values
            count += 1
            break

        gaussians.base_color_scale = albedo_scale 
        render_kwargs = {
            "pc": gaussians,
            "pipe": pipe,
            "bg_color": background,
            "is_training": False,
            "dict_params": {
                "env_light": light,
                "sample_num": args.sample_num,
            },
        }


        for idx, frame in enumerate(tqdm(frames, leave=False)):
            if is_syn4:
                image_path = os.path.join(args.source_path, "test_rli", f"{envname}_{idx:03d}.png")
            else:
                image_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "rgba_"+envname+".png")
            # image_path = os.path.join(args.source_path, "test_rli/" + frame["file_path"].split("/")[-1] + "_" + envname + ".png")
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_rgba = load_img_rgb(image_path)
            image = image_rgba[..., :3]
            mask = image_rgba[..., 3:]

            gt_image = torch.from_numpy(image).permute(2, 0, 1).float().cuda()
            mask = torch.from_numpy(mask).permute(2, 0, 1).float().cuda()
            
            H = image.shape[0]
            W = image.shape[1]
            fovy = focal2fov(fov2focal(fovx, W), H)

            custom_cam = Camera(colmap_id=0, R=R, T=T,
                                FoVx=fovx, FoVy=fovy, fx=None, fy=None, cx=None, cy=None,
                                image=torch.zeros(3, H, W), image_name=None, uid=0)
            with torch.no_grad():
                render_pkg = render_fn(viewpoint_camera=custom_cam, **render_kwargs)

            render_albedo = render_pkg["base_color"]
            img_mask = render_albedo.mean(dim=0) > 0
            if is_syn4:
                albedo_path = os.path.join(args.source_path, "test", f"{idx:03d}_albedo.png")
            else:
                albedo_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "albedo.png")
            albedo_rgba = load_img_rgb(albedo_path)
            gt_albedo = torch.from_numpy(albedo_rgba[..., :3]).permute(2, 0, 1).float().cuda()
            gt_albedo = rgb_to_srgb(gt_albedo)

            render_albedo = render_albedo.permute(1, 2, 0)[img_mask]
            gt_albedo = gt_albedo.permute(1, 2, 0)[img_mask]

            albedo_scale = (gt_albedo / render_albedo).clamp(1e-6, 1).mean(dim=0)
            count += 1
            break

        if args.seed is not None:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed % (2 ** 31))
        gaussians.calculate_radiance(light, args.sample_num)
        gaussians.update_radiance_with_calc()


        # render pass
        for idx, frame in enumerate(tqdm(frames, leave=False)):
            if is_syn4:
                image_path = os.path.join(args.source_path, "test_rli", f"{envname}_{idx:03d}.png")
            else:
                image_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "rgba_"+envname+".png")

            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_rgba = load_img_rgb(image_path)
            image = image_rgba[..., :3]
            mask = image_rgba[..., 3:]

            gt_image = torch.from_numpy(image).permute(2, 0, 1).float().cuda()
            mask = torch.from_numpy(mask).permute(2, 0, 1).float().cuda()
            
            H = image.shape[0]
            W = image.shape[1]
            fovy = focal2fov(fov2focal(fovx, W), H)

            custom_cam = Camera(colmap_id=0, R=R, T=T,
                                FoVx=fovx, FoVy=fovy, fx=None, fy=None, cx=None, cy=None,
                                image=torch.zeros(3, H, W), image_name=None, uid=0)
            
            with torch.no_grad():
                render_pkg = render_fn(viewpoint_camera=custom_cam, **render_kwargs)

            for capture_type in capture_list:
                if capture_type == "normal":
                    render_pkg[capture_type] = render_pkg[capture_type] * 0.5 + 0.5
                    render_pkg[capture_type] = render_pkg[capture_type] * mask + (1 - mask) * bg
                elif capture_type in ["roughness", "diffuse", "specular", "lights", "local_lights", "global_lights", "visibility", "direct"]:
                    render_pkg[capture_type] = render_pkg[capture_type] * mask + (1 - mask) * bg
                elif capture_type in ["base_color"]:
                    # render_pkg[capture_type] = render_pkg[capture_type] * mask + (1 - mask) * bg
                    render_pkg[capture_type] = render_pkg[capture_type]
                elif capture_type in ["pbr"]:
                    render_pkg[capture_type] = render_pkg["pbr"] * mask + (1 - mask) * bg
                elif capture_type in ["pbr_env"]:
                    render_pkg[capture_type] = render_pkg["pbr"] * mask + (1 - mask) * render_pkg["env_only"]
                save_image(render_pkg[capture_type], os.path.join(task_dir, capture_type, f"{idx}.png"))
                
            gt_image = gt_image * mask + bg * (1 - mask)
            save_image(gt_image, os.path.join(task_dir, "gt", f"{idx}.png"))
            if is_syn4:
                albedo_path = os.path.join(args.source_path, "test", f"{idx:03d}_albedo.png")
            else:
                albedo_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "albedo.png")

            albedo_rgba = load_img_rgb(albedo_path)
            gt_albedo = torch.from_numpy(albedo_rgba[..., :3]).permute(2, 0, 1).float().cuda()
            gt_albedo = gt_albedo * mask + bg * (1 - mask)
            gt_albedo = rgb_to_srgb(gt_albedo)
            save_image(gt_albedo, os.path.join(task_dir, "gt_albedo", f"{idx}.png"))
            
            if is_syn4:
                # Synthetic4Relight 无 GT normal，跳过（mse_normal 保持 0）
                gt_normal = None
            else:
                normal_path = os.path.join(args.source_path, frame["file_path"][2:]).replace("rgba", "normal.png")
                normal_rgba = load_img_rgb(normal_path)
                gt_normal = torch.from_numpy(normal_rgba[..., :3]).permute(2, 0, 1).float().cuda()
                gt_normal = gt_normal * mask + bg * (1-mask)

            
            gt_image_env = gt_image * mask + render_pkg["env_only"] * (1 - mask)
            save_image(gt_image_env, os.path.join(task_dir, "gt_pbr_env", f"{idx}.png"))
            
            with torch.no_grad():
                psnr_pbr += psnr(render_pkg['pbr'], gt_image).mean().double()
                ssim_pbr += ssim(render_pkg['pbr'], gt_image).mean().double()
                lpips_pbr += lpips(render_pkg['pbr'], gt_image, net_type='vgg').mean().double()
                mse_pbr += mse(render_pkg['pbr'], gt_image).mean().double()
                
                psnr_albedo += psnr(render_pkg['base_color'], gt_albedo).mean().double()
                ssim_albedo += ssim(render_pkg['base_color'], gt_albedo).mean().double()
                lpips_albedo += lpips(render_pkg['base_color'], gt_albedo, net_type='vgg').mean().double()
                mse_albedo += mse(render_pkg['base_color'], gt_albedo).mean().double()

                if gt_normal is not None:
                    mse_normal += mse(render_pkg['normal'], gt_normal).mean().double()
            


        psnr_pbr /= len(frames)
        ssim_pbr /= len(frames)
        lpips_pbr /= len(frames)
        mse_pbr /= len(frames)
        
        psnr_albedo /= len(frames)
        ssim_albedo /= len(frames)
        lpips_albedo /= len(frames)
        mse_albedo /= len(frames)
        
        mse_normal /= len(frames)
        # mse_roughness /= len(frames)
        
        with open(os.path.join(task_dir, f"metric_no_render.txt"), "w") as f:
            f.write(f"psnr_pbr: {psnr_pbr}\n")
            f.write(f"ssim_pbr: {ssim_pbr}\n")
            f.write(f"lpips_pbr: {lpips_pbr}\n")
            f.write(f"mse_pbr: {mse_pbr}\n")
            f.write(f"psnr_albedo: {psnr_albedo}\n")
            f.write(f"ssim_albedo: {ssim_albedo}\n")
            f.write(f"lpips_albedo: {lpips_albedo}\n")
            f.write(f"mse_albedo: {mse_albedo}\n")
            # f.write(f"mse_roughness: {mse_roughness}\n")
            f.write(f"mse_normal: {mse_normal}\n")
            
        print("\nEvaluating {}: PSNR_PBR {} SSIM_PBR {} LPIPS_PBR {}".format(task_name, psnr_pbr, ssim_pbr, lpips_pbr))
        print("\nEvaluating {}: PSNR_ALBEDO {} SSIM_ALBEDO {} LPIPS_ALBEDO {}".format(task_name, psnr_albedo, ssim_albedo, lpips_albedo))
        print("\nEvaluating {}: MSE_ROUGHNESS {}".format(task_name, mse_roughness))
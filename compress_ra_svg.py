"""RA-SVG Post-Training Compression 主脚本（具体方案 §1-§20 / §39-§43）。

在已收敛的 Fixed-4 @50k checkpoint 上一次性完成（无 optimizer.step / 无 fine-tune）：

    load 50k ckpt
    -> statistics-only pass（§10：遍历 train cameras，EMA 累计 screen-space
       projected radius；baseline 训练不产生 EMA，ckpt 中为空）
    -> compute Relighting Collapse Risk R_i（§5-§11：virtual M1 vs M4 的
       多光照/多视角 PBR 响应失真 × opacity × screen significance）
    -> weakened protection mask + lowest-risk p1 selection（§12-§13）
    -> direct deterministic 4->1 collapse（§15，与 virtual M1 前向语义严格一致）
    -> before / after 同进程同协议 5-env 重照明评测（§17，纯压缩真实损伤）
    -> 免费压缩闸门判定（§19：|dPSNR|<0.1 & dSSIM>-0.001 & dLPIPS<+0.001）
    -> 保存 compressed checkpoint + risk/indices/stats 产物（§40-§41）

评测协议与 eval_relighting_tensoIR.py 完全一致（复用 risk_calibration 的
RelightEvaluator：5 env × test 全帧，每 env 第一帧 albedo median 校准，
背景色跟随 render_relight/cfg_args）。

运行（conda svg 环境，GPU0；顶部已修 PATH/CUDA）：
  python compress_ra_svg.py -m output_12/TensoIR/hotdog/render_relight \
      --iteration 50000 --compression_ratio 0.20 --sample_num 384
  # 冒烟：--quick（2 env × 2 帧）
产物：output_12/TensoIR/<scene>/rasvg_post{p}/
"""
import os
import sys

# ---- 环境前置：必须在 import torch / scene 之前 ----
_REPO = os.path.dirname(os.path.abspath(__file__))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_script_dir = os.path.join(_REPO, "script")
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
os.chdir(_REPO)
SVG_ENV = r"C:\Users\ZhangChao\.conda\envs\svg"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["PATH"] = os.pathsep.join([
    SVG_ENV,
    os.path.join(SVG_ENV, "Scripts"),
    os.path.join(SVG_ENV, "Library", "bin"),
    os.environ.get("PATH", ""),
])
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(_REPO, ".torch_ext_gpu0"))

import json
import shutil
import argparse
import numpy as np
import torch
from PIL import Image

from gaussian_renderer import render_fn_dict
from scene import GaussianModel
from scene.envmap import EnvLight
from scene.cameras import Camera
from arguments import PipelineParams
from risk_calibration import (RelightEvaluator, ENV_TASKS, ENVMAP, ROOT)


def frame_to_camera(source_path, frame, fovx):
    """只构造 Camera（不加载 GT 图；H/W 从 rgba.png 头读取），statistics pass 用。"""
    image_path = os.path.join(source_path, frame["file_path"][2:] + ".png")
    with Image.open(image_path) as im:
        W, H = im.size
    c2w = np.array(frame["transform_matrix"])
    c2w[:3, 1:3] *= -1
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]
    from utils.graphics_utils import focal2fov, fov2focal
    fovy = focal2fov(fov2focal(fovx, W), H)
    return Camera(colmap_id=0, R=R, T=T, FoVx=fovx, FoVy=fovy,
                  fx=None, fy=None, cx=None, cy=None,
                  image=torch.zeros(3, H, W), image_name=None, uid=0)


def collect_radius_ema(gm, source_path, pipe, sample_num=16, beta=0.95, log_every=50):
    """§10 statistics-only pass：遍历 train cameras，按训练期 update_vertex_stats
    的同一 EMA 语义累计 screen-space projected radius（不可见高斯记 0）。
    不 backward、不 optimizer.step。radii 只依赖几何与相机，与光照/光线采样
    无关，故 sample_num 取小值加速。返回 [N,1] radius_ema。"""
    with open(os.path.join(source_path, "transforms_train.json"), "r") as f:
        contents = json.load(f)
    fovx, frames = contents["camera_angle_x"], contents["frames"]
    render_fn = render_fn_dict["render_relight"]
    light = EnvLight(path=ENVMAP["bridge"], scale=1)
    gm.update_radiace(sample_num, light.envmap)

    n = gm.get_xyz.shape[0]
    ema = torch.zeros(n, device="cuda")
    bg_tensor = torch.zeros(3, dtype=torch.float32, device="cuda")
    for i, frame in enumerate(frames):
        cam = frame_to_camera(source_path, frame, fovx)
        with torch.no_grad():
            pkg = render_fn(viewpoint_camera=cam, pc=gm, pipe=pipe,
                            bg_color=bg_tensor, is_training=False,
                            dict_params={"env_light": light,
                                         "sample_num": sample_num})
        radii = pkg["radii"].detach().float()
        ema.mul_(beta).add_(radii, alpha=1 - beta)
        if (i + 1) % log_every == 0 or i + 1 == len(frames):
            print(f"    [stats] {i + 1}/{len(frames)} cams | "
                  f"radius_ema mean={ema.mean().item():.3f} "
                  f"visible={(ema > 0).float().mean().item():.1%}", flush=True)
    return ema[:, None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_path", required=True,
                        help="Fixed-4 teacher 目录（含 chkpnt<iter>.pth 与 cfg_args）")
    parser.add_argument("--iteration", type=int, default=50000)
    parser.add_argument("--compression_ratio", type=float, default=0.20)
    parser.add_argument("--ranking", type=str, default="relight",
                        choices=["relight", "complexity"])
    parser.add_argument("--out", type=str, default=None,
                        help="默认 output_12/TensoIR/<scene>/rasvg_post{p}")
    parser.add_argument("--quick", action="store_true",
                        help="冒烟：2 env × 2 帧")
    parser.add_argument("--skip_base", action="store_true",
                        help="跳过 base 评测（读取 gate.json 里已有的 base）")
    parser.add_argument("--stats_sample_num", type=int, default=16,
                        help="statistics pass 的光线采样数（radii 与其无关）")
    pp = PipelineParams(parser)   # 提供 --sample_num（重照明评测采样数）
    args = parser.parse_args()
    pipe = pp.extract(args)

    teacher_dir = args.model_path.replace("\\", "/").rstrip("/")
    scene = teacher_dir.split("/")[-2]
    ckpt = os.path.join(teacher_dir, f"chkpnt{args.iteration}.pth")
    assert os.path.exists(ckpt), f"teacher ckpt 缺失: {ckpt}"
    env_ckpt = os.path.join(teacher_dir, f"env_light_chkpnt{args.iteration}.pth")
    assert os.path.exists(env_ckpt), f"env_light ckpt 缺失: {env_ckpt}"

    p = args.compression_ratio
    out_dir = args.out or f"output_12/TensoIR/{scene}/rasvg_post{round(p * 100)}"
    if args.quick:
        out_dir += "_quick"
    os.makedirs(out_dir, exist_ok=True)
    gate_path = os.path.join(out_dir, "gate.json")
    source_path = os.path.join(ROOT, scene)

    print(f"[post] scene={scene}  teacher={ckpt}")
    print(f"[post] p1={p:.0%}  ranking={args.ranking}  sample_num={pipe.sample_num}")
    print(f"[post] out_dir={out_dir}", flush=True)

    if os.path.exists(gate_path):
        with open(gate_path, "r") as f:
            gate = json.load(f)
    else:
        gate = {"scene": scene, "p1": p, "ranking": args.ranking,
                "sample_num": pipe.sample_num,
                "base": None, "after": None}

    # ---- 1. load Fixed-4 @50k ----
    gm = GaussianModel(3, render_type="render_relight")
    gm.create_from_ckpt(ckpt, restore_optimizer=False)
    n = gm.get_xyz.shape[0]
    # 记录训练态 radiance 采样缓存（[N,K_train,3]）：statistics/评测的
    # update_radiace(sample_num) 会把它撑大（384 采样 ~6x），保存 ckpt 前
    # 恢复，避免压缩 ckpt 反而比 teacher 大；reload 后 update_radiace 重建。
    radiances_train_state = gm._radiances.detach().clone()
    # 评测流程（RelightEvaluator / eval_relighting_tenoIR 的
    # update_radiance_with_calc）会把 _radiance_ratio 重置为 1.0；NVS 协议
    # 直接读 ckpt 里的 ratio，基线与压缩 ckpt 必须保持同一个训练态值。
    radiance_ratio_state = gm._radiance_ratio.detach().clone()
    gm.base_color_scale = torch.ones(3, dtype=torch.float, device="cuda")
    gm.gradient_ema = torch.zeros(n, 1, device="cuda")

    # ---- 2. statistics-only pass（§10）----
    stats_cache = os.path.join(out_dir, "radius_ema.pt")
    if os.path.exists(stats_cache):
        radius_ema = torch.load(stats_cache, weights_only=False).cuda()
        print(f"[post] 复用 radius_ema 缓存: mean={radius_ema.mean().item():.3f}", flush=True)
    else:
        print("[post] statistics-only pass（train cameras × 1 epoch）", flush=True)
        radius_ema = collect_radius_ema(gm, source_path, pipe, args.stats_sample_num)
        torch.save(radius_ema.cpu(), stats_cache)
    gm.radius_ema = radius_ema

    # ---- 3. risk + selection（§5-§13）----
    print("[post] compute relighting collapse risk + selection", flush=True)
    cand, info = gm.ra_selection_indices(p, args.ranking, return_info=True)
    n1 = int(cand.numel())
    torch.save(info, os.path.join(out_dir, "relighting_risk.pt"))
    torch.save(cand.cpu(), os.path.join(out_dir, "selected_indices.pt"))

    # ---- 4. evaluator（与 eval_relighting_tensoIR 完全同协议）----
    if args.quick:
        evaluator = RelightEvaluator(source_path, pipe.sample_num,
                                     ["bridge", "fireplace"], 2,
                                     model_dir=teacher_dir)
    else:
        evaluator = RelightEvaluator(source_path, pipe.sample_num, ENV_TASKS,
                                     None, model_dir=teacher_dir)

    def evaluate(tag):
        print(f"[post] evaluate {tag}", flush=True)
        metrics, per_env = evaluator.run(gm, pipe)
        gate[tag] = {"metrics": metrics, "per_env": per_env}
        with open(gate_path, "w") as f:
            json.dump(gate, f, indent=2, ensure_ascii=False)
        return metrics

    # ---- 5. before / after（§17）----
    if gate["base"] is None and not args.skip_base:
        base_m = evaluate("base")
    elif gate["base"] is not None:
        base_m = gate["base"]["metrics"]
        print(f"[跳过] base 评测（gate.json 已有）", flush=True)
    else:
        raise SystemExit("[post] --skip_base 但 gate.json 无 base，无法对比")

    if gate["after"] is None:
        gm.compress_indices_hard(cand)   # §15 direct 4->1，零优化
        after_m = evaluate("after")      # 保持压缩态（下面保存 ckpt 用）
    else:
        after_m = gate["after"]["metrics"]
        print("[跳过] after 评测（gate.json 已有）", flush=True)
        gm.compress_indices_hard(cand)

    # ---- 6. 闸门判定（§19）----
    delta = {k: after_m[k] - base_m[k] for k in ("psnr", "ssim", "lpips")}
    gate["delta"] = delta
    gate["free_compression_pass"] = bool(
        abs(delta["psnr"]) < 0.1 and delta["ssim"] > -0.001 and delta["lpips"] < 0.001)
    gate["num_gaussians"], gate["num_m1"] = n, n1
    with open(gate_path, "w") as f:
        json.dump(gate, f, indent=2, ensure_ascii=False)

    print("\n[post] ============ Post-Training Compression Gate ============")
    print(f"[post] scene={scene}  p1={p:.0%}  ({n1}/{n} -> M=1, avg M = {(4 * n - 3 * n1) / n:.3f})")
    print(f"[post] base : psnr={base_m['psnr']:.4f} ssim={base_m['ssim']:.5f} lpips={base_m['lpips']:.5f}")
    print(f"[post] after: psnr={after_m['psnr']:.4f} ssim={after_m['ssim']:.5f} lpips={after_m['lpips']:.5f}")
    print(f"[post] delta: psnr={delta['psnr']:+.4f} ssim={delta['ssim']:+.5f} lpips={delta['lpips']:+.5f}")
    print(f"[post] 免费压缩判据（|dPSNR|<0.1 & dSSIM>-0.001 & dLPIPS<+0.001）: "
          f"{'PASS' if gate['free_compression_pass'] else 'FAIL'}", flush=True)

    # ---- 7. 保存 compressed checkpoint 与产物（§30/§40-§41）----
    gm._radiances = radiances_train_state          # 还原训练态采样缓存
    gm._radiance_ratio = radiance_ratio_state      # 还原训练态比例（见上）
    comp_ckpt = os.path.join(out_dir, f"chkpnt{args.iteration}_rasvg.pth")
    torch.save((gm.capture(), args.iteration), comp_ckpt)
    shutil.copy(os.path.join(teacher_dir, "cfg_args"),
                os.path.join(out_dir, "cfg_args"))
    shutil.copy(env_ckpt, os.path.join(out_dir, f"env_light_chkpnt{args.iteration}_rasvg.pth"))

    risk = info["risk"]
    param_before = int(n * (12 + 4 + 12))          # base_color + roughness + normal
    param_after = int((n - n1) * 28 + n1 * (3 + 1 + 3))
    stats = {
        "num_gaussians": n,
        "num_m1": n1,
        "num_m4": n - n1,
        "m1_ratio": n1 / n,
        "avg_vertices": (4 * n - 3 * n1) / n,
        "material_vertex_reduction": 3 * n1 / (4 * n),
        "risk_mean": float(risk.mean().item()),
        "risk_median": float(risk.median().item()),
        "risk_threshold": info["risk_threshold"],
        "protected_ratio": float(info["protected"].float().mean().item()),
        "parameter_count_before": param_before,
        "parameter_count_after": param_after,
        "checkpoint_size_before_mb": os.path.getsize(ckpt) / 1024 / 1024,
        "checkpoint_size_after_mb": os.path.getsize(comp_ckpt) / 1024 / 1024,
    }
    with open(os.path.join(out_dir, "compression_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[post] 产物已写入 {out_dir}（gate.json / compression_stats.json / "
          f"relighting_risk.pt / selected_indices.pt / chkpnt{args.iteration}_rasvg.pth）", flush=True)


if __name__ == "__main__":
    main()

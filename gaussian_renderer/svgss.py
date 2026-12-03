import math
import torch
import numpy as np
import torch.nn.functional as F
from arguments import OptimizationParams
from scene.gaussian_model import GaussianModel
from scene.cameras import Camera
from utils.sh_utils import eval_sh
from utils.loss_utils import ssim, bilateral_smooth_loss, second_order_edge_aware_loss, tv_loss, first_order_edge_aware_loss, first_order_loss, first_order_edge_aware_norm_loss, cos_loss
from utils.image_utils import psnr, depth2normal, match_depth, normal2curv, resize_image, cross_sample
from utils.graphics_utils import fibonacci_sphere_sampling, rgb_to_srgb, srgb_to_rgb
from utils.prog_loss import pbr_fit_loss as prog_pbr_fit_loss
from utils.material_prior_loss import (
    ramp as _mp_ramp, material_prior_weight, sparse_pair_loss)
from utils.material_prior_cache import MaterialPriorCache
from .svgss_rasterization import GaussianRasterizationSettings, GaussianRasterizer
import time

class ScaledEnvLight:
    """EnvScaleEq 用：按 scale 缩放环境光的轻量代理。

    PBR 对入射光的整体缩放在物理上应严格线性（BRDF 不含入射辐射量）；
    环境光的 get_env/direct_light 查询统一乘 scale，几何/方向量不变。
    """

    def __init__(self, base, scale):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_s", float(scale))

    @property
    def get_env(self):
        return self._base.get_env * self._s

    def direct_light(self, dirs, transform=None):
        return self._base.direct_light(dirs) * self._s

    def step(self):
        pass  # 只用于等变渲染，不参与训练循环的 component.step()

    def __getattr__(self, name):
        return getattr(self._base, name)


def render_view(viewpoint_camera: Camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
                scaling_modifier=1.0, override_color=None, is_training=False, dict_params=None,
                light_scale=1.0):
    patch_size = [float('inf'), float('inf')]
    direct_light_env_light = dict_params.get("env_light")
    
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    intrinsic = viewpoint_camera.intrinsics

    # raster_settings = GaussianRasterizationSettings(
    #     image_height=int(viewpoint_camera.image_height),
    #     image_width=int(viewpoint_camera.image_width),
    #     tanfovx=tanfovx,
    #     tanfovy=tanfovy,
    #     cx=float(intrinsic[0, 2]),
    #     cy=float(intrinsic[1, 2]),
    #     bg=bg_color,
    #     scale_modifier=scaling_modifier,
    #     viewmatrix=viewpoint_camera.world_view_transform,
    #     projmatrix=viewpoint_camera.full_proj_transform,
    #     sh_degree=pc.active_sh_degree,
    #     campos=viewpoint_camera.camera_center,
    #     prefiltered=False,
    #     backward_geometry=True,
    #     computer_pseudo_normal=True,
    #     debug=pipe.debug
    # ) 

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        patch_bbox=viewpoint_camera.random_patch(patch_size[0], patch_size[1]),
        prcppoint=viewpoint_camera.prcppoint,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        config=torch.tensor(pc.config).float().cuda()
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.compute_SHs_python:
            dir_pp_normalized = F.normalize(viewpoint_camera.camera_center.repeat(means3D.shape[0], 1) - means3D,
                                            dim=-1)
            shs_view = pc.get_shs.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_shs
    else:
        colors_precomp = override_color

    base_color = pc.get_base_color
    roughness = pc.get_roughness
    normal = pc.get_shading_normal
    # incidents = pc.get_incidents  # incident shs
    incidents = pc.get_radiances  # incident radiance
    # EnvScaleEq：等变性渲染时入射辐射量整体缩放（env 由调用方代理缩放）。
    if light_scale != 1.0:
        incidents = incidents * light_scale
    # incidents = pc.calc_radiance
    # incidents = torch.zeros_like(incidents)
    viewdirs = F.normalize(viewpoint_camera.camera_center - means3D, dim=-1)

    dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_shs.shape[0], 1))
    dir_pp_normalized = F.normalize(dir_pp, dim=-1)

    # time1 = time.time()
    if is_training:
        brdf_color, extra_results = rendering_equation4(
            base_color, roughness, normal, viewdirs, incidents,
            direct_light_env_light, visibility_precompute=pc._visibility_tracing, 
            incident_dirs_precompute=pc._incident_dirs, incident_areas_precompute=pc._incident_areas)
    else:
        chunk_size = 100000
        brdf_color = []
        extra_results = []
        for i in range(0, means3D.shape[0], chunk_size):
            _brdf_color, _extra_results = rendering_equation4(
                base_color[i:i + chunk_size], roughness[i:i + chunk_size], 
                normal[i:i + chunk_size].detach(), viewdirs[i:i + chunk_size], incidents[i:i + chunk_size],
                direct_light_env_light, 
                visibility_precompute=pc._visibility_tracing[i:i + chunk_size], 
                incident_dirs_precompute=pc._incident_dirs[i:i + chunk_size], 
                incident_areas_precompute=pc._incident_areas[i:i + chunk_size])
            brdf_color.append(_brdf_color)
            extra_results.append(_extra_results)
        brdf_color = torch.cat(brdf_color, dim=0)
        extra_results = {k: torch.cat([_extra_results[k] for _extra_results in extra_results], dim=0) for k in extra_results[0]}
        torch.cuda.empty_cache()

    # time2 = time.time()
    # cost_time = time2 - time1

    

    xyz_homo = torch.cat([means3D, torch.ones_like(means3D[:, :1])], dim=-1)
    depths = (xyz_homo @ viewpoint_camera.world_view_transform)[:, 2:3]
    depths2 = depths.square()

    # cost_time = 0.0
    if is_training:
        features = torch.cat([
                              extra_results["incident_visibility"].mean(-2),
                              extra_results["local_incident_lights"].mean(-2)], dim=-1)
    else:
        features = torch.cat([
                              extra_results["incident_lights"].mean(-2),
                              extra_results["local_incident_lights"].mean(-2),
                              extra_results["incident_visibility"].mean(-2)], dim=-1)
    # view transmation
    normal = (normal @ viewpoint_camera.world_view_transform[:3,:3])
    normal = normal.transpose(1,2).reshape(normal.shape[0], -1)
    if is_training:
        vfeatures = torch.cat([brdf_color, base_color, normal, roughness,
                              extra_results["diffuse_light"]], dim=-1)
    else:
        vfeatures = torch.cat([brdf_color, base_color, normal, roughness,
                              extra_results["direct"],
                              extra_results["indirect"],], dim=-1)

    # BA-SVG: extra-5 vertices (level-2 Gaussians, 3x3 grid points 1,3,4,5,7)
    extra_index, extra_vfeatures = None, None
    if pc.has_extra_vertices():
        idx9 = pc.get_extra_gaussian_indices()
        ex_base_color = pc.get_extra_base_color
        ex_roughness = pc.get_extra_roughness
        ex_normal = pc.get_extra_shading_normal
        ex_incidents = incidents[idx9]
        ex_viewdirs = F.normalize(viewpoint_camera.camera_center - means3D[idx9], dim=-1)
        if is_training:
            ex_brdf_color, ex_extra_results = rendering_equation4(
                ex_base_color, ex_roughness, ex_normal, ex_viewdirs, ex_incidents,
                direct_light_env_light, visibility_precompute=pc._visibility_tracing[idx9],
                incident_dirs_precompute=pc._incident_dirs[idx9], incident_areas_precompute=pc._incident_areas[idx9])
        else:
            ex_brdf_color, ex_extra_results = rendering_equation4(
                ex_base_color, ex_roughness, ex_normal.detach(), ex_viewdirs, ex_incidents,
                direct_light_env_light, visibility_precompute=pc._visibility_tracing[idx9],
                incident_dirs_precompute=pc._incident_dirs[idx9], incident_areas_precompute=pc._incident_areas[idx9])
        ex_normal = (ex_normal @ viewpoint_camera.world_view_transform[:3, :3])
        ex_normal = ex_normal.transpose(1, 2).reshape(ex_normal.shape[0], -1)
        if is_training:
            extra_vfeatures = torch.cat([ex_brdf_color, ex_base_color, ex_normal, ex_roughness,
                                         ex_extra_results["diffuse_light"]], dim=-1)
        else:
            extra_vfeatures = torch.cat([ex_brdf_color, ex_base_color, ex_normal, ex_roughness,
                                         ex_extra_results["direct"],
                                         ex_extra_results["indirect"]], dim=-1)
        extra_index = pc.get_extra_vertex_index().to(torch.int32)


    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    # time1 = time.time()
    (num_rendered, rendered_image, rendered_normal, rendered_opacity, rendered_depth,
     rendered_feature, rendered_vfeature, weights, radii) = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        features=features,
        vfeatures=vfeatures,
        extra_index=extra_index,
        extra_vfeatures=extra_vfeatures,
    )
    # time2 = time.time()
    # cost_time += time2 - time1
    # print(cost_time)

    torch.cuda.synchronize()
    rendered_feature = rendered_feature / rendered_opacity.clamp_min(1e-5) 
    rendered_vfeature = rendered_vfeature / rendered_opacity.clamp_min(1e-5)
    feature_dict = {}

    def opacity_feilter(r):
        return r * rendered_opacity + (1 - rendered_opacity) * bg_color[:, None, None]
    
    if is_training:
        rendered_visibility, rendered_local_light \
            = rendered_feature.split([1, 3], dim=0)
        feature_dict.update({"local_lights": opacity_feilter(rgb_to_srgb(rendered_local_light)),
                             "visibility": opacity_feilter(rendered_visibility)
                             })
    else:

        rendered_light, rendered_local_light, rendered_visibility \
            = rendered_feature.split([3, 3, 1], dim=0)
        feature_dict.update({"lights": opacity_feilter(rgb_to_srgb(rendered_light)),
                             "local_lights": opacity_feilter(rgb_to_srgb(rendered_local_light)),
                             "visibility": opacity_feilter(rendered_visibility),
                             })
        
    if is_training:
        rendered_pbr, rendered_base_color, rendered_shading_normal, rendered_roughness,\
            rendered_diffuse \
            = rendered_vfeature.split([3, 3, 3, 1, 3], dim=0)
        feature_dict.update({"base_color": opacity_feilter(rgb_to_srgb(rendered_base_color)),
                             "diffuse": opacity_feilter(rgb_to_srgb(rendered_diffuse)),
                             "roughness": opacity_feilter(rendered_roughness),
                             # 材质先验正则用：线性、前景归一、未合背景、保留梯度。
                             # 不能由 base_color 反推——那里已做 sRGB 与背景混合。
                             "material_albedo_linear": rendered_base_color,
                             "material_roughness_raw": rendered_roughness,
                             # 解耦正则用：线性域漫射光图（未合背景），与
                             # material_albedo_linear 同构，背景=0。
                             "material_diffuse_linear": rendered_diffuse,
                             })
    else:
        rendered_pbr, rendered_base_color, rendered_shading_normal, rendered_roughness,\
            rendered_direct_pbr, rendered_indirect_pbr\
            = rendered_vfeature.split([3, 3, 3, 1, 3, 3], dim=0)
        feature_dict.update({
                             "base_color": opacity_feilter(rgb_to_srgb(rendered_base_color)),
                             "direct": rgb_to_srgb(rendered_direct_pbr),
                             "indirect": rgb_to_srgb(rendered_indirect_pbr),
                             "roughness": opacity_feilter(rendered_roughness),
                             })

    pbr = rendered_pbr
    rendered_pbr = pbr * rendered_opacity + (1 - rendered_opacity) * bg_color[:, None, None]

    rendered_pseudo_normal = depth2normal(rendered_depth, viewpoint_camera.image_mask.cuda(), viewpoint_camera)
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    results = {"render": rendered_image,
               "depth": rendered_depth,
               "pbr": rgb_to_srgb(rendered_pbr),
               # EnvScaleEq 用：线性域 PBR 图（opacity 归一后、未混背景、保留梯度）。
               "pbr_linear": pbr,
               "normal": rendered_shading_normal,
               "opacity": rendered_opacity,
               "depth": rendered_depth,
               "viewspace_points": screenspace_points,
               "pseudo_normal": rendered_pseudo_normal,
               "visibility_filter": radii > 0,
               "radii": radii,
               "num_rendered": num_rendered,
               }

    results.update(feature_dict)
    results["diffuse_light"] = extra_results["diffuse_light"]
    try:
        results["env"] = direct_light_env_light.get_env
    except:
        pass
    
    if not is_training:
        directions = viewpoint_camera.get_world_directions()
        direct_env = direct_light_env_light.direct_light(directions.permute(1, 2, 0)).permute(2, 0, 1)
        results["render_env"] = rendered_image + (1 - rendered_opacity) * rgb_to_srgb(direct_env)
        results["pbr_env"] = rgb_to_srgb(pbr * rendered_opacity + (1 - rendered_opacity) * direct_env)
        results["env_only"] = rgb_to_srgb(direct_env)
        
    return results


_MP_CACHE = {}


def _mp_parse_offsets(opt):
    """把 "1,4,16" 展开成 [(0,1),(1,0),(0,4),(4,0),(0,16),(16,0)]。

    顺序必须与离线生成缓存时完全一致，否则偏移与权重会错配。
    """
    dists = [int(s) for s in str(opt.mp_offsets).split(",") if s.strip()]
    offsets = []
    for d in dists:
        offsets.append((0, d))
        offsets.append((d, 0))
    return offsets


def _resize_material_to_grid(material, grid_hw):
    """把 CHW 材质图降到正则网格。

    用 area 插值（等价于块平均）而不是双线性：像素对正则的语义是「整块区域
    是否同材质」，块平均能保留区域一致性，也不会在块边界插入原图没有的值。
    """
    if (material.shape[-2], material.shape[-1]) == tuple(grid_hw):
        return material
    return F.interpolate(material.unsqueeze(0), size=tuple(grid_hw), mode="area")[0]


def material_prior_weights(opt, viewpoint_camera):
    """取当前视图离线固定的先验权重（detach，不参与梯度）。

    缓存按 (cache_dir, scene) 常驻，缺失即报错——静默退回另一套损失会让
    变体之间的对比失真。

    视图标识用相机 uid（TensoIR 的 Blender reader 里 uid 即帧序号，
    与 train_000/train_001 逐一对应）；不能用 image_name，那里每个视图
    都叫 "rgba"，必然撞名。
    """
    key = (opt.mp_cache_dir, opt.mp_scene_name)
    cache = _MP_CACHE.get(key)
    if cache is None:
        cache = MaterialPriorCache(
            opt.mp_cache_dir, opt.mp_scene_name, _mp_parse_offsets(opt),
            viewpoint_camera.original_image.device)
        _MP_CACHE[key] = cache
    return cache.get(f"train_{int(viewpoint_camera.uid):03d}")


def calculate_loss(viewpoint_camera, pc, results, opt, direct_light_env_light, iteration):
    tb_dict = {
        "num_points": pc.get_xyz.shape[0],
    }
    rendered_image = results["render"]
    rendered_depth = results["depth"]
    rendered_normal = results["normal"]
    rendered_pbr = results["pbr"]
    rendered_opacity = results["opacity"]
    rendered_base_color = results["base_color"]
    rendered_roughness = results["roughness"]
    rendered_diffuse = results["diffuse"]
    rendered_local_lights = results["local_lights"]
    image_mask = viewpoint_camera.image_mask.cuda()

    gt_image = viewpoint_camera.original_image.cuda()
    Ll1 = F.l1_loss(rendered_image, gt_image)
    ssim_val = ssim(rendered_image, gt_image)
    tb_dict["l1"] = Ll1.item()
    tb_dict["psnr"] = psnr(rendered_image, gt_image).mean().item()
    tb_dict["ssim"] = ssim_val.item()
    loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)

    Ll1_pbr = F.l1_loss(rendered_pbr, gt_image)
    ssim_val_pbr = ssim(rendered_pbr, gt_image)
    tb_dict["l1_pbr"] = Ll1_pbr.item()
    tb_dict["ssim_pbr"] = ssim_val_pbr.item()
    tb_dict["psnr_pbr"] = psnr(rendered_pbr, gt_image).mean().item()
    if getattr(opt, "prog_enabled", False):
        # 渐进重建：L1 -> 平滑 RMSE 混合 + 小权重 patch-LPIPS。
        # t 是 stage-2 局部更新次数（iteration - origin），断点续跑不会重走暖启动。
        origin = int(getattr(opt, "prog_schedule_origin", 0) or 0)
        t = max(0, int(iteration) - origin)
        loss_pbr, prog_alpha, prog_lp = prog_pbr_fit_loss(
            rendered_pbr, gt_image, ssim, t, opt, image_mask)
        tb_dict["prog_alpha"] = prog_alpha
        tb_dict["prog_lpips_weight"] = prog_lp
    else:
        loss_pbr = (1.0 - opt.lambda_dssim) * Ll1_pbr + opt.lambda_dssim * (1.0 - ssim_val_pbr)
    loss = loss + opt.lambda_pbr * loss_pbr


    if 1:
        pool = torch.nn.MaxPool2d(9, stride=1, padding=4)
        d2n = depth2normal(rendered_depth, image_mask, viewpoint_camera)
        loss_mask = (rendered_opacity * (1 - pool(image_mask))).mean()
        loss_surface = cos_loss(rendered_normal, d2n)
        curv_n = normal2curv(rendered_normal, image_mask)
        loss_curv = torch.abs(curv_n).mean() #+ 1 * l1_loss(curv_d2n, 0)

        mono = viewpoint_camera.mono

        opac_ = pc.get_opacity
        opac_mask0 = torch.gt(opac_, 0.01) * torch.le(opac_, 0.5)
        opac_mask1 = torch.gt(opac_, 0.5) * torch.le(opac_, 0.99)
        opac_mask = opac_mask0 * 0.01 + opac_mask1
        loss_opac = (torch.exp(-(opac_ - 0.5)**2 * 20) * opac_mask).mean()

        loss += 0.02 * loss_surface


        # Normal-offset regularization; with BA-SVG extra vertices this is
        # normalized by the active vertex count so its magnitude stays
        # comparable to the fixed-4 baseline (which it reduces to exactly).
        if pc.has_adaptive_vertices():
            loss += 0.1 * pc.get_normal_offset_mse()
        else:
            loss += 0.1 * F.mse_loss(pc.get_normals, torch.zeros_like(pc.get_normals))


    loss_radiance = pc.get_radiance_loss(viewpoint_camera, direct_light_env_light)
    loss = loss + opt.lambda_radiance * loss_radiance

    # Decore：albedo–shading 低频解耦正则（四场景统一参数，v2 低频版）。
    # 物理动机：观测 I ≈ albedo × shading，两者的独立性只在低频成立
    # （大块材质 vs 大块光照模式）；高频上两者物理耦合（表面细节、接触
    # 阴影、AO 交织），全分辨率去相关会破坏真实纹理（v1 在 ficus 实测
    # NVS PSNR +0.22 但 RLI 崩 −0.9 即此因）。v2 只对下采样的低频图算
    # per-channel Pearson 相关并压向 0，打破乘性歧义（RLI 伤的根因）。
    lambda_decore = float(getattr(opt, "lambda_decore", 0.0) or 0.0)
    if lambda_decore > 0:
        pool_k = int(getattr(opt, "decore_pool", 16))
        A = results["material_albedo_linear"]   # [3,H,W] 线性、未混背景
        D = results["material_diffuse_linear"]   # [3,H,W]
        M = results["opacity"]                   # [1,H,W]
        # 空间低通：avg_pool 后只在"几乎全前景"的低频格点上算相关。
        A_l = F.avg_pool2d(A.unsqueeze(0), pool_k).squeeze(0)
        D_l = F.avg_pool2d(D.unsqueeze(0), pool_k).squeeze(0)
        m = F.avg_pool2d(M, pool_k).squeeze(0) > 0.75
        if int(m.sum()) >= 25:
            corr_abs = []
            for c in range(3):
                a = A_l[c][m]
                d = D_l[c][m]
                a = a - a.mean()
                d = d - d.mean()
                denom = (a.std() * d.std()).clamp_min(1e-8)
                r = (a * d).mean() / denom
                # 平滑 |·|：corr 过零时保持梯度连续
                corr_abs.append(torch.sqrt(r * r + 1e-6))
            loss_decore = torch.stack(corr_abs).mean()
            loss = loss + lambda_decore * loss_decore
            tb_dict["loss_decore"] = loss_decore.item()


    if opt.lambda_depth > 0:
        gt_depth = viewpoint_camera.depth.cuda()
        image_mask = viewpoint_camera.image_mask.cuda().bool()
        depth_mask = gt_depth > 0
        sur_mask = torch.logical_xor(image_mask, depth_mask)

        loss_depth = F.l1_loss(rendered_depth[~sur_mask], gt_depth[~sur_mask])
        tb_dict["loss_depth"] = loss_depth.item()
        loss = loss + opt.lambda_depth * loss_depth

    if opt.lambda_mask_entropy > 0:
        o = rendered_opacity.clamp(1e-6, 1 - 1e-6)
        image_mask = viewpoint_camera.image_mask.cuda()
        loss_mask_entropy = -(image_mask * torch.log(o) + (1 - image_mask) * torch.log(1 - o)).mean()
        tb_dict["loss_mask_entropy"] = loss_mask_entropy.item()
        loss = loss + opt.lambda_mask_entropy * loss_mask_entropy

    if opt.lambda_normal_render_depth > 0:
        normal_pseudo = results['pseudo_normal']
        image_mask = viewpoint_camera.image_mask.cuda()
        # loss_normal_render_depth = F.mse_loss(
        #     rendered_normal * image_mask, normal_pseudo.detach() * image_mask)
        loss_normal_render_depth = 1 - (rendered_normal * normal_pseudo.detach()).sum(dim=0) * image_mask
        tb_dict["loss_normal_render_depth"] = loss_normal_render_depth.item()
        loss = loss + opt.lambda_normal_render_depth * loss_normal_render_depth

    if opt.lambda_normal_mvs_depth > 0:
        gt_depth = viewpoint_camera.depth.cuda()
        depth_mask = (gt_depth > 0).float()
        mvs_normal = viewpoint_camera.normal.cuda()
        # loss_normal_mvs_depth = F.mse_loss(
        #     rendered_normal * depth_mask, mvs_normal * depth_mask)
        loss_normal_mvs_depth = 1 - (rendered_normal * mvs_normal).sum(dim=0) * depth_mask
        tb_dict["loss_normal_mvs_depth"] = loss_normal_mvs_depth.item()
        loss = loss + opt.lambda_normal_mvs_depth * loss_normal_mvs_depth

    if opt.lambda_light > 0:
        diffuse_light = results["diffuse_light"]
        mean_light = diffuse_light.mean(-1, keepdim=True).expand_as(diffuse_light)
        loss_light = F.l1_loss(diffuse_light, mean_light)
        tb_dict["loss_light"] = loss_light.item()
        loss = loss + opt.lambda_light * loss_light

    # 材质正则：默认走原来的 RGB 边缘引导平滑；开启 mp_enabled 后按 s(t)
    # 逐步把原平滑替换成「先验相似性」正则，s(t)=1 时原平滑完全退出。
    mp_prior_a = None
    mp_prior_r = None
    mp_s = 0.0
    if getattr(opt, "mp_enabled", False):
        origin = int(getattr(opt, "mp_schedule_origin", 0) or 0)
        mp_s = material_prior_weight(max(0, int(iteration) - origin), opt)
        tb_dict["mp_progress"] = mp_s

    if opt.lambda_base_color_smooth > 0 and mp_s < 1.0:
        image_mask = viewpoint_camera.image_mask.cuda()
        loss_base_color_smooth = first_order_edge_aware_loss(rendered_base_color * image_mask, gt_image * image_mask)
        # loss_base_color_smooth = second_order_edge_aware_loss(rendered_base_color * image_mask, gt_image)
        # loss_base_color_smooth = tv_loss(rendered_base_color * image_mask)
        tb_dict["loss_base_color_smooth"] = loss_base_color_smooth.item()
        loss = loss + (1.0 - mp_s) * opt.lambda_base_color_smooth * loss_base_color_smooth

    if opt.lambda_roughness_smooth > 0 and mp_s < 1.0:
        image_mask = viewpoint_camera.image_mask.cuda()
        loss_roughness_smooth = first_order_edge_aware_loss(rendered_roughness * image_mask, gt_image * image_mask)
        # loss_roughness_smooth = second_order_edge_aware_loss(rendered_roughness * image_mask, gt_image)
        # loss_roughness_smooth = tv_loss(rendered_roughness * image_mask)
        tb_dict["loss_roughness_smooth"] = loss_roughness_smooth.item()
        loss = loss + (1.0 - mp_s) * opt.lambda_roughness_smooth * loss_roughness_smooth

    if getattr(opt, "mp_enabled", False) and mp_s > 0.0:
        # 先验正则作用在未 sRGB、未合背景的线性材质上，分母用固定候选对数。
        # 材质图是原分辨率，权重在正则网格上，必须先降到同一网格。
        weights_a, weights_r = material_prior_weights(opt, viewpoint_camera)
        # 每项是 (dy, dx, w)。网格尺寸必须从偏移反推成方形：w 的形状是
        # (1, H-dy, W-dx)，直接用它会得到被偏移裁过的尺寸，导致后续偏移
        # 的候选对数量对不上。
        dy0, dx0, w0 = weights_a[0] if weights_a else weights_r[0]
        grid_hw = (w0.shape[-2] + dy0, w0.shape[-1] + dx0)

        albedo_reg = _resize_material_to_grid(
            results["material_albedo_linear"], grid_hw)
        rough_reg = _resize_material_to_grid(
            results["material_roughness_raw"], grid_hw)

        prior_terms = []
        if weights_a:
            mp_prior_a = sparse_pair_loss(albedo_reg, weights_a, opt.mp_eps)
            tb_dict["loss_mp_albedo"] = mp_prior_a.item()
            prior_terms.append(mp_s * opt.mp_weight_albedo * opt.mp_c_albedo * mp_prior_a)
        if weights_r:
            mp_prior_r = sparse_pair_loss(rough_reg, weights_r, opt.mp_eps)
            tb_dict["loss_mp_roughness"] = mp_prior_r.item()
            prior_terms.append(mp_s * opt.mp_weight_roughness * opt.mp_c_roughness * mp_prior_r)
        if prior_terms:
            # 关键：不并入 loss。该标量的梯度必须只写进 albedo/roughness，
            # 否则会经由渲染图漏到几何、SH、不透明度，模型可绕过材质约束。
            results["material_prior_loss"] = torch.stack(prior_terms).sum()
    
    if opt.lambda_light_smooth > 0:
        image_mask = viewpoint_camera.image_mask.cuda()
        loss_light_smooth = first_order_edge_aware_loss(rendered_diffuse * image_mask, rendered_normal)
        # loss_light_smooth = second_order_edge_aware_loss(rendered_diffuse * image_mask, gt_image)
        tb_dict["loss_light_smooth"] = loss_light_smooth.item()
        loss = loss + opt.lambda_light_smooth * loss_light_smooth
        
    if opt.lambda_env_smooth > 0:
        env = direct_light_env_light.get_env
        loss_env_smooth = tv_loss(env[0].permute(2, 0, 1))
        tb_dict["loss_env_smooth"] = loss_env_smooth.item()
        loss = loss + opt.lambda_env_smooth * loss_env_smooth
    
    if opt.lambda_normal_smooth > 0:
        loss_normal_smooth = second_order_edge_aware_loss(rendered_normal * image_mask, gt_image)
        # loss_normal_smooth = tv_loss(rendered_normal * image_mask)
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        loss = loss + opt.lambda_normal_smooth * loss_normal_smooth

    tb_dict["loss"] = loss.item()

    return loss, tb_dict


def render_svgss(viewpoint_camera: Camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
                 scaling_modifier=1.0, override_color=None, opt: OptimizationParams = False,
                 is_training=False, dict_params=None, **kwargs):
    """
    Render the scene.
    Background tensor (bg_color) must be on GPU!
    """
    results = render_view(viewpoint_camera, pc, pipe, bg_color,
                          scaling_modifier, override_color, is_training, dict_params)
    iteration = kwargs.get("iteration", 0)
    if is_training:
        loss, tb_dict = calculate_loss(viewpoint_camera, pc, results, opt, direct_light_env_light=dict_params['env_light'], iteration=iteration)
        results["tb_dict"] = tb_dict
        results["loss"] = loss

    results["normal"] = (results["normal"].permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].permute(1,0))).permute(2,0,1)
    results["pseudo_normal"] = (results["pseudo_normal"].permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].permute(1,0))).permute(2,0,1)
    
    return results


def rendering_equation_with_sh(base_color, roughness, normals, viewdirs,
                              incidents, direct_light_env_light=None,
                              visibility_precompute=None, incident_dirs_precompute=None, incident_areas_precompute=None):
    incident_dirs, incident_areas = incident_dirs_precompute, incident_areas_precompute

    deg = int(np.sqrt(incidents.shape[1]) - 1)
    global_incident_lights = direct_light_env_light.direct_light(incident_dirs)
    local_incident_lights = eval_sh(deg, incidents.transpose(1, 2).view(-1, 1, 3, (deg + 1) ** 2), incident_dirs).clamp_min(0)
    
    incident_visibility = visibility_precompute
    global_incident_lights = global_incident_lights * incident_visibility
    incident_lights = local_incident_lights + global_incident_lights

    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0)
    f_d = base_color[:, None] / np.pi
    f_s = GGX_specular(normals, viewdirs, incident_dirs, roughness, fresnel=0.04)

    transport = incident_lights * incident_areas * n_d_i  # （num_pts, num_sample, 3)
    specular = ((f_s) * transport).mean(dim=-2)
    pbr = ((f_d + f_s) * transport).mean(dim=-2)
    diffuse_light = transport.mean(dim=-2)

    extra_results = {
        "incident_dirs": incident_dirs,
        "incident_lights": incident_lights,
        "local_incident_lights": local_incident_lights,
        "global_incident_lights": global_incident_lights,
        "incident_visibility": incident_visibility,
        "diffuse_light": diffuse_light,
        "specular": specular,
    }
    return pbr, extra_results

def rendering_equation(base_color, roughness, normals, viewdirs,
                              radiance, direct_light_env_light=None,
                              visibility_precompute=None, incident_dirs_precompute=None, incident_areas_precompute=None):
    incident_dirs, incident_areas = incident_dirs_precompute, incident_areas_precompute

    global_incident_lights = direct_light_env_light.direct_light(incident_dirs)
    local_incident_lights = radiance

    # deg = int(np.sqrt(radiance.shape[1]) - 1)
    # global_incident_lights = direct_light_env_light.direct_light(incident_dirs)
    # local_incident_lights = eval_sh(deg, radiance.transpose(1, 2).view(-1, 1, 3, (deg + 1) ** 2), incident_dirs).clamp_min(0)
    
    incident_visibility = visibility_precompute
    global_incident_lights = global_incident_lights * incident_visibility
    incident_lights = local_incident_lights + global_incident_lights

    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0)
    valid = n_d_i > 0
    f_d = base_color[:, None] / np.pi
    f_s = GGX_specular(normals, viewdirs, incident_dirs, roughness, fresnel=0.04)

    transport = incident_lights * incident_areas * n_d_i  # （num_pts, num_sample, 3)
    specular = ((f_s) * transport).mean(dim=-2)
    pbr = ((f_d + f_s) * transport).mean(dim=-2)
    diffuse_light = transport.mean(dim=-2)

    direct_transport = global_incident_lights * incident_areas * n_d_i
    direct_pbr = ((f_d + f_s) * direct_transport).mean(dim=-2)

    extra_results = {
        "incident_dirs": incident_dirs,
        "incident_lights": incident_lights,
        "local_incident_lights": local_incident_lights,
        "global_incident_lights": global_incident_lights,
        "incident_visibility": incident_visibility,
        "diffuse_light": diffuse_light,
        "specular": specular,
        "direct": direct_pbr,
    }

    return pbr, extra_results

def GGX_specular(
        normal,
        pts2c,
        pts2l,
        roughness,
        fresnel
):
    L = F.normalize(pts2l, dim=-1)  # [nrays, nlights, 3]
    V = F.normalize(pts2c, dim=-1)  # [nrays, 3]
    H = F.normalize((L + V[:, None, :]) / 2.0, dim=-1)  # [nrays, nlights, 3]
    N = F.normalize(normal, dim=-1)  # [nrays, 3]

    NoV = torch.sum(V * N, dim=-1, keepdim=True)  # [nrays, 1]
    N = N * NoV.sign()  # [nrays, 3]

    NoL = torch.sum(N[:, None, :] * L, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1] TODO check broadcast
    NoV = torch.sum(N * V, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, 1]
    NoH = torch.sum(N[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1]
    VoH = torch.sum(V[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1]

    alpha = roughness * roughness  # [nrays, 3]
    alpha2 = alpha * alpha  # [nrays, 3]
    k = (alpha + 2 * roughness + 1.0) / 8.0
    FMi = ((-5.55473) * VoH - 6.98316) * VoH
    frac0 = fresnel + (1 - fresnel) * torch.pow(2.0, FMi)  # [nrays, nlights, 3]
    
    frac = frac0 * alpha2[:, None, :]  # [nrays, 1]
    nom0 = NoH * NoH * (alpha2[:, None, :] - 1) + 1

    nom1 = NoV * (1 - k) + k
    nom2 = NoL * (1 - k[:, None, :]) + k[:, None, :]
    nom = (4 * np.pi * nom0 * nom0 * nom1[:, None, :] * nom2).clamp_(1e-6, 4 * np.pi)
    spec = frac / nom
    return spec

def rendering_equation4(base_color, roughness, normals, viewdirs,
                              radiance, direct_light_env_light=None,
                              visibility_precompute=None, incident_dirs_precompute=None, incident_areas_precompute=None):
    # import time
    # time1 = time.time()
    incident_dirs, incident_areas = incident_dirs_precompute, incident_areas_precompute

    global_incident_lights = direct_light_env_light.direct_light(incident_dirs).clamp(0, 64)
    local_incident_lights = radiance

    # deg = int(np.sqrt(radiance.shape[1]) - 1)
    # global_incident_lights = direct_light_env_light.direct_light(incident_dirs)
    # local_incident_lights = eval_sh(deg, radiance.transpose(1, 2).view(-1, 1, 3, (deg + 1) ** 2), incident_dirs).clamp_min(0)
    
    incident_visibility = visibility_precompute
    global_incident_lights = global_incident_lights * incident_visibility
    incident_lights = local_incident_lights + global_incident_lights

    n_d_i = (normals[:, None] * incident_dirs[:,:,None]).sum(-1, keepdim=True).clamp(min=0) # normal [n, 1, 4, 3] # res [n, 64, 4, 1]
    f_d = base_color[:, None] / np.pi # [n, 1, 12]
    f_s = GGX_specular4(normals, viewdirs, incident_dirs, roughness, fresnel=0.04).squeeze(-1).repeat(1,1,3) # [n, 1, 4, 1]

    transport = incident_lights[:, :, None] * incident_areas[:, :, None] * n_d_i  # （num_pts, num_sample, 4, 3)

    transport = transport.transpose(2, 3).reshape(transport.shape[0], transport.shape[1], -1)
    # transport = transport.repeat_interleave(repeats=4, dim=-1)

    specular = ((f_s) * transport).mean(dim=-2) 
    pbr = ((f_d + f_s) * transport).mean(dim=-2) 
    # time2 = time.time()
    # print(time2 - time1)
    diffuse_light = transport.mean(dim=-2) 



    direct_transport = global_incident_lights[:, :, None] * incident_areas[:, :, None] * n_d_i
    direct_transport = direct_transport.transpose(2, 3).reshape(transport.shape[0], transport.shape[1], -1)
    direct_pbr = ((f_d + f_s) * direct_transport).mean(dim=-2) 

    indirect_transport = local_incident_lights[:, :, None] * incident_areas[:, :, None] * n_d_i
    indirect_transport = indirect_transport.transpose(2, 3).reshape(transport.shape[0], transport.shape[1], -1)
    indirect_pbr = ((f_d + f_s) * indirect_transport).mean(dim=-2)

    extra_results = {
        "incident_dirs": incident_dirs,
        "incident_lights": incident_lights,
        "local_incident_lights": local_incident_lights,
        "global_incident_lights": global_incident_lights,
        "incident_visibility": incident_visibility,
        "diffuse_light": diffuse_light,
        "specular": specular,
        "direct": direct_pbr,
        "indirect": indirect_pbr,
    }
    # time2 = time.time()
    # print(time2 - time1)
    return pbr, extra_results

def GGX_specular4(
        normal,
        pts2c,
        pts2l,
        roughness,
        fresnel
):
    L = F.normalize(pts2l, dim=-1).unsqueeze(-2)  # [nrays, nlights, 1, 3]
    V = F.normalize(pts2c, dim=-1).unsqueeze(-2)   # [nrays, 1, 3]
    H = F.normalize((L + V[:, None, :]) / 2.0, dim=-1)   # [nrays, nlights, 1, 3]
    N = F.normalize(normal, dim=-1)  # [nrays, 4, 3]

    NoV = torch.sum(V * N, dim=-1, keepdim=True)  # [nrays, 4, 1]

    N = N * NoV.sign()  # [nrays, 4, 3]

    NoL = torch.sum(N[:, None, :] * L, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 4, 1] TODO check broadcast
    NoV = torch.sum(N * V, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, 4, 1]
    NoH = torch.sum(N[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 4, 1]
    VoH = torch.sum(V[:, None, :] * H, dim=-1, keepdim=True).clamp_(1e-6, 1)  # [nrays, nlights, 1, 1]

    roughness = roughness.unsqueeze(1).unsqueeze(-1)
    alpha = roughness*roughness
    alpha2 = alpha * alpha  # [nrays, 3]
    k = (alpha + 2 * roughness + 1.0) / 8.0
    FMi = ((-5.55473) * VoH - 6.98316) * VoH
    frac0 = fresnel + (1 - fresnel) * torch.pow(2.0, FMi)  # [nrays, nlights, 3]
    
    frac = frac0 * alpha2 # [nrays, 1]
    nom0 = NoH * NoH * (alpha2 - 1) + 1

    nom1 = NoV.unsqueeze(1) * (1 - k) + k
    nom2 = NoL * (1 - k) + k
    nom = (4 * np.pi * nom0 * nom0 * nom1 * nom2).clamp_(1e-6, 4 * np.pi)
    spec = frac / nom

    return spec
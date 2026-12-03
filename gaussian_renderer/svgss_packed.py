"""RA-SVG Native Packed Rendering（RA-SVG_Native_Packed_Rendering_plan.md）。

Phase A：Python/PBR 层 M1/M4 分流。M1 只计算 1 个材质顶点的 PBR
        （rendering_equation1，顶点维=1），输出 vfeatures1 [N1,16]；
        M4 保持原 4 顶点 rendering_equation4，输出 vfeatures4 [N4,64]。
        两个 pool 直接进入 Phase B 的 native packed rasterizer，
        全程不 unpack 回 [N,4,C]、不 M1 repeat4。

Phase B：CUDA rasterizer 内按 vertex_level 分支读取（renderPackedCUDA），
        M1 直接使用单顶点 feature、不做 4 顶点插值。

语义一致性（plan §7）：base-color/roughness raw→activation 顺序、
normal offset + geo normal + normalize、_radiance_ratio（只读）、_radiances、
indirect light、env light、base_color_scale 全部保持与 dense 路径一致。

注意：dense 路径 get_shading_normal 的 lvl==0 分支会对 12 维 flatten 再做
F.normalize(dim=-1)，4 槽同值时范数为 2，因此 M1 的 shading normal 实际是
半长向量 u/2（实测范数=0.5，script/check_m1_normal_semantics.py）。
GGX 内部会再归一化，但 n_d_i/transport 项减半。native 路径精确复刻该
语义（n1 = 0.5 * normalize(geo+offset)），保证 native ≡ dense reference。
"""
import math
import torch
import torch.nn.functional as F
import numpy as np

from utils.graphics_utils import rgb_to_srgb
from utils.image_utils import depth2normal
from .svgss import GGX_specular4, rendering_equation4
from .svgss_rasterization import GaussianRasterizationSettings


# ----------------------------------------------------------------------------
# Phase A: M1 单顶点 PBR（plan §9-§10）
# ----------------------------------------------------------------------------

def rendering_equation1(base_color, roughness, normals, viewdirs,
                        radiance, direct_light_env_light=None,
                        visibility_precompute=None, incident_dirs_precompute=None,
                        incident_areas_precompute=None):
    """M1 单顶点渲染方程：与 rendering_equation4 数学一致，顶点维=1。

    base_color [n,3] / roughness [n,1] / normals [n,1,3] -> pbr [n,3]。
    M1 的高斯 4 顶点材质同值，dense 路径对其做 4 次相同顶点计算再平均，
    与单顶点计算的输入序列逐元素相同，因此结果逐位一致（除 u/2 语义
    由调用方传入的 normals 已复刻）。"""
    incident_dirs, incident_areas = incident_dirs_precompute, incident_areas_precompute

    global_incident_lights = direct_light_env_light.direct_light(incident_dirs).clamp(0, 64)
    local_incident_lights = radiance

    incident_visibility = visibility_precompute
    global_incident_lights = global_incident_lights * incident_visibility
    incident_lights = local_incident_lights + global_incident_lights

    n_d_i = (normals[:, None] * incident_dirs[:, :, None]).sum(-1, keepdim=True).clamp(min=0)  # [n,s,1,1]
    f_d = base_color[:, None] / np.pi  # [n,1,3]
    f_s = GGX_specular4(normals, viewdirs, incident_dirs, roughness, fresnel=0.04) \
        .squeeze(-1).repeat(1, 1, 3)  # [n,s,3]

    transport = incident_lights[:, :, None] * incident_areas[:, :, None] * n_d_i  # [n,s,1,3]
    transport = transport.transpose(2, 3).reshape(transport.shape[0], transport.shape[1], -1)  # [n,s,3]

    specular = (f_s * transport).mean(dim=-2)
    pbr = ((f_d + f_s) * transport).mean(dim=-2)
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
    return pbr, extra_results


# ----------------------------------------------------------------------------
# Packed 材质 pool（plan §6/§34）：raw pool -> activation，无 dense unpack
# ----------------------------------------------------------------------------

def _tkey(t):
    """源张量身份：替换（data_ptr 变）与 in-place（_version 变）都覆盖。"""
    return (t.data_ptr(), t._version)


def packed_material_pools(pc, packed):
    """从 packed dict + gm 几何态构造激活后的 M1/M4 材质 pool。

    M1: bc1 [N1,3] / rg1 [N1,1] / n1 [N1,1,3]（顶点维保留 1）
    M4: bc4 [N4,12] / rg4 [N4,4] / n4 [N4,4,3]
    布局与 dense [N,12]（通道外×顶点内）一一对应。

    材质只随 base_color_scale（RLI albedo 校准）、几何旋转（eval 下冻结）、
    packed raw 常量离散变化，按源张量 (data_ptr, _version) 检测变化并缓存，
    避免每帧重算激活/normalize 与 raw pool 的 .cuda() 拷贝。"""
    idx1 = packed["idx_m1"].cuda()
    idx4 = packed["idx_m4"].cuda()

    cache_key = (
        _tkey(pc.base_color_scale), _tkey(pc._rotation),
        _tkey(idx1), _tkey(idx4),
        _tkey(packed["base_color_1"]), _tkey(packed["base_color_4"]),
        _tkey(packed["roughness_1"]), _tkey(packed["roughness_4"]),
        _tkey(packed["normal_1"]), _tkey(packed["normal_4"]),
    )
    cache = packed.get("_mat_pools_cache")
    if cache is not None and cache[0] == cache_key:
        return cache[1]

    scale = pc.base_color_scale.detach()  # [3]（RLI albedo 校准会改它，只读当前值）
    bc1 = pc.base_color_activation(packed["base_color_1"].cuda().float()) * scale[None, :]
    bc4 = pc.base_color_activation(packed["base_color_4"].cuda().float()) \
        * scale[None, :].repeat_interleave(4, dim=1)
    rg1 = torch.nan_to_num(pc.roughness_activation(packed["roughness_1"].cuda().float()), nan=1e-8)
    rg4 = torch.nan_to_num(pc.roughness_activation(packed["roughness_4"].cuda().float()), nan=1e-8)

    geo = pc.get_geo_normal.detach()
    # M4: 与 get_shading_normal 完全相同的表达式（lvl==1 行不经 _pool_level0 分支）
    off4 = packed["normal_4"].cuda().float().reshape(-1, 3, 4).transpose(1, 2)  # [N4,4,3]
    n4 = F.normalize(geo[idx4][:, None].repeat(1, 4, 1) + off4, dim=-1)
    # M1: 逐位复刻 dense 的 u/2 语义——get_shading_normal 的 lvl==0 分支是
    # F.normalize(12 维 flatten)；4 同值槽时该路径 = normalize(u 拼成 12 维)，
    # 不能简化成 0.5*u（范数非精确 2，差 ~6e-8 经 GGX 放大会超 1e-5 gate）
    u1 = F.normalize(geo[idx1] + packed["normal_1"].cuda().float(), dim=-1)  # [N1,3]
    n1 = F.normalize(u1.repeat_interleave(4, dim=-1), dim=-1) \
        .reshape(-1, 3, 4)[..., 0][:, None, :]  # [N1,1,3] = dense M1 normal

    pools = {"idx1": idx1, "idx4": idx4,
             "bc1": bc1, "bc4": bc4, "rg1": rg1, "rg4": rg4, "n1": n1, "n4": n4}
    packed["_mat_pools_cache"] = (cache_key, pools)
    return pools


def ensure_pool_permutation(pc, packed, pools=None):
    """辐射/光照源张量的一次性 pool 序预排列（最后一轮实验计划 §2）。

    incidents(_radiances)/_visibility_tracing/_incident_dirs/_incident_areas 只在
    update_radiace / update_radiance_with_calc 等 discrete 更新点变化。按源张量
    (data_ptr, _version, shape) 检测变化，重建按 pool 顺序（先 M1 后 M4）的
    常驻连续副本；此后每帧 chunk 内 [a:b] 均为连续切片 view，不再执行
    x[idx1]/x[idx4] 的每帧大规模 gather copy。

    get_radiances = nan_to_num(_radiances * _radiance_ratio) 为逐元素运算，
    与行 gather 可交换，把 ratio 乘进副本后与原每帧 gather 逐位一致。"""
    if pools is None:
        pools = packed_material_pools(pc, packed)
    idx1, idx4 = pools["idx1"], pools["idx4"]

    cache = packed.setdefault("_pool_perm", {})

    rad = pc._radiances.detach()
    rad_key = ((rad.data_ptr(), rad._version, tuple(rad.shape)), float(pc._radiance_ratio))
    if cache.get("rad_key") != rad_key:
        cache["rad_key"] = rad_key
        act = torch.nan_to_num(rad * pc._radiance_ratio, nan=0.0)
        cache["incidents_1"] = act[idx1].contiguous()
        cache["incidents_4"] = act[idx4].contiguous()

    for name, src in (("visibility", pc._visibility_tracing),
                      ("dirs", pc._incident_dirs),
                      ("areas", pc._incident_areas)):
        if src is None:
            continue
        key = (name, src.data_ptr(), src._version, tuple(src.shape))
        if cache.get("src_key_" + name) != key:
            cache["src_key_" + name] = key
            cache[name + "_1"] = src[idx1].contiguous()
            cache[name + "_4"] = src[idx4].contiguous()

    return cache


def _view_space_normal(normal_v, world_view_rot):
    """dense 路径的 normal -> vfeature 布局：[n,V,3] @ W -> transpose -> [n,3V]。"""
    n = (normal_v @ world_view_rot)
    return n.transpose(1, 2).reshape(normal_v.shape[0], -1)


# ----------------------------------------------------------------------------
# Phase A: M1/M4 分流 shading（plan §12）
# ----------------------------------------------------------------------------

def shade_packed(pc, packed, viewpoint_camera, direct_light_env_light, pools=None):
    """分流 PBR：M1 一次顶点求值、M4 四顶点求值。

    返回 (vfeatures1 [N1,16], vfeatures4 [N4,64], aux)；
    aux 含 dense 布局的 features [N,7] / diffuse_light [N,3] 与
    PBR 顶点求值计数（plan §29）。"""
    if pools is None:
        pools = packed_material_pools(pc, packed)
    idx1, idx4 = pools["idx1"], pools["idx4"]

    means3D = pc.get_xyz.detach()
    viewdirs = F.normalize(viewpoint_camera.camera_center - means3D, dim=-1)

    # 与 dense render_view 的 eval 分支相同 chunk 分块（svgss.py:121-134）：
    # eq4 内部中间张量 ~[n,s,4,3]，不分块时大场景（N>20万、s=384）每帧峰值
    # 10GB+，allocator 反复大块分配/回收会把帧时间拖到 100s+。eq 对行独立，
    # 分块与全量逐位等价（dense 参考本身即分块调用）。
    # incidents/visibility/dirs/areas 用 ensure_pool_permutation 的常驻连续
    # 副本（仅在 update_radiace / update_radiance_with_calc 等离散更新点重建），
    # chunk 内全部零拷贝切片；viewdirs 依赖相机每帧变，按 idx 切片后 gather。
    perm = ensure_pool_permutation(pc, packed, pools)

    def _chunked(fn, n, chunk=100000):
        pbrs, exs = [], []
        for i in range(0, n, chunk):
            p, e = fn(i, min(i + chunk, n))
            pbrs.append(p)
            exs.append(e)
        ex = {k: torch.cat([e[k] for e in exs], dim=0) for k in exs[0]}
        return torch.cat(pbrs, dim=0), ex

    n1 = int(pools["idx1"].numel())
    n4 = int(pools["idx4"].numel())
    pbr1, ex1 = _chunked(lambda a, b: rendering_equation1(
        pools["bc1"][a:b], pools["rg1"][a:b], pools["n1"][a:b], viewdirs[idx1[a:b]],
        perm["incidents_1"][a:b],
        direct_light_env_light,
        visibility_precompute=perm["visibility_1"][a:b],
        incident_dirs_precompute=perm["dirs_1"][a:b],
        incident_areas_precompute=perm["areas_1"][a:b]), n1)

    pbr4, ex4 = _chunked(lambda a, b: rendering_equation4(
        pools["bc4"][a:b], pools["rg4"][a:b], pools["n4"][a:b].detach(), viewdirs[idx4[a:b]],
        perm["incidents_4"][a:b],
        direct_light_env_light,
        visibility_precompute=perm["visibility_4"][a:b],
        incident_dirs_precompute=perm["dirs_4"][a:b],
        incident_areas_precompute=perm["areas_4"][a:b]), n4)
    torch.cuda.empty_cache()

    w_rot = viewpoint_camera.world_view_transform[:3, :3]
    # M1 顶点维=1：[N1,1,3] 转置展平后即 [N1,3]，与 dense M1 行的 v0 槽一致
    n1_v = pools["n1"].squeeze(1) @ w_rot
    n4_v = _view_space_normal(pools["n4"], w_rot)  # [N4,12]

    # 16 个通道组 x (1|4) 顶点：pbr / base_color / normal / roughness / direct / indirect
    vfeatures1 = torch.cat([pbr1, pools["bc1"], n1_v, pools["rg1"],
                            ex1["direct"], ex1["indirect"]], dim=-1)          # [N1,16]
    vfeatures4 = torch.cat([pbr4, pools["bc4"], n4_v, pools["rg4"],
                            ex4["direct"], ex4["indirect"]], dim=-1)          # [N4,64]

    n = means3D.shape[0]
    features = torch.empty(n, 7, device="cuda")
    features[idx4] = torch.cat([
        ex4["incident_lights"].mean(-2), ex4["local_incident_lights"].mean(-2),
        ex4["incident_visibility"].mean(-2)], dim=-1)
    features[idx1] = torch.cat([
        ex1["incident_lights"].mean(-2), ex1["local_incident_lights"].mean(-2),
        ex1["incident_visibility"].mean(-2)], dim=-1)

    diffuse_light = torch.empty(n, 12, device="cuda")
    diffuse_light[idx4] = ex4["diffuse_light"]
    # eq1 的 diffuse_light [n1,3]：M1 的 4 槽同值，repeat 回 dense 布局（仅诊断用键）
    diffuse_light[idx1] = ex1["diffuse_light"].repeat_interleave(4, dim=-1)

    n1 = int(idx1.numel())
    n4 = int(idx4.numel())
    aux = {
        "features": features,
        "diffuse_light": diffuse_light,
        "num_m1_shaded": n1,
        "num_m4_shaded_vertices": 4 * n4,
        "total_shaded_vertices": n1 + 4 * n4,
    }
    return vfeatures1, vfeatures4, aux


# ----------------------------------------------------------------------------
# Phase B: native packed rasterizer 绑定（inference-only，plan §19）
# ----------------------------------------------------------------------------

def rasterize_gaussians_packed(
        means3D, shs, colors_precomp, opacities, scales, rotations,
        vertex_level, pool_index, features, vfeatures1, vfeatures4,
        viewmatrix, projmatrix, campos, raster_settings):
    """调 _C.rasterize_gaussians_packed（无 autograd，torch.no_grad 下使用）。"""
    from svgss_rasterization import _C

    if shs is None:
        shs = torch.Tensor([])
    if colors_precomp is None:
        colors_precomp = torch.Tensor([])
    if scales is None:
        scales = torch.Tensor([])
    if rotations is None:
        rotations = torch.Tensor([])
    cov3D_precomp = torch.Tensor([])

    args = (
        raster_settings.bg,
        means3D,
        features,
        vfeatures1,
        vfeatures4,
        vertex_level,
        pool_index,
        colors_precomp,
        opacities,
        scales,
        rotations,
        raster_settings.scale_modifier,
        cov3D_precomp,
        viewmatrix,
        projmatrix,
        raster_settings.prcppoint,
        raster_settings.patch_bbox,
        raster_settings.tanfovx,
        raster_settings.tanfovy,
        raster_settings.image_height,
        raster_settings.image_width,
        shs,
        raster_settings.sh_degree,
        campos,
        raster_settings.prefiltered,
        raster_settings.debug,
        raster_settings.config,
    )
    # C++ 侧 make_tuple 顺序是 (…, out_depth, out_opac, …)（与 dense _C 相同）；
    # dense 封装层（gaussian_renderer/svgss_rasterization.py:191）解包后调换为
    # opacity 在前。这里直接对 _C 解包，必须按 C++ 原始顺序：depth 在前。
    (num_rendered, rendered_image, rendered_normal, rendered_depth, rendered_opacity,
     rendered_feature, rendered_vfeature, weights, radii,
     _geom_buf, _bin_buf, _img_buf) = _C.rasterize_gaussians_packed(*args)
    return num_rendered, rendered_image, rendered_normal, rendered_opacity, rendered_depth, \
        rendered_feature, rendered_vfeature, weights, radii


# ----------------------------------------------------------------------------
# render_packed（plan §32/§33）：正式 native 推理路径
# ----------------------------------------------------------------------------

@torch.no_grad()
def render_packed(viewpoint_camera, pc, pipe, bg_color, packed,
                  scaling_modifier=1.0, dict_params=None, pools=None):
    """Native packed 渲染（eval-only）。输出 dict 与 render_svgss(is_training=False)
    的键完全一致，评测脚本可无缝替换。"""
    direct_light_env_light = dict_params.get("env_light")

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    intrinsic = viewpoint_camera.intrinsics

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        patch_bbox=viewpoint_camera.random_patch(float('inf'), float('inf')),
        prcppoint=viewpoint_camera.prcppoint,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        config=torch.tensor(pc.config).float().cuda()
    )

    means3D = pc.get_xyz
    opacity = pc.get_opacity
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    shs = None
    colors_precomp = None
    if pipe.compute_SHs_python:
        dir_pp_normalized = F.normalize(
            viewpoint_camera.camera_center.repeat(means3D.shape[0], 1) - means3D, dim=-1)
        shs_view = pc.get_shs.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
        from utils.sh_utils import eval_sh
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        shs = pc.get_shs

    # ---- Phase A: M1/M4 分流 shading ----
    vfeatures1, vfeatures4, aux = shade_packed(
        pc, packed, viewpoint_camera, direct_light_env_light, pools=pools)
    features = aux["features"]

    # vertex_level / pool_index 转为 kernel 需要的 int32（首次转换后缓存在 packed dict）
    if not isinstance(packed.get("_vertex_level_i32"), torch.Tensor) or \
            packed["_vertex_level_i32"].device.type != "cuda":
        packed["_vertex_level_i32"] = packed["vertex_level"].cuda().to(torch.int32)
        packed["_pool_index_i32"] = packed["pool_index"].cuda().to(torch.int32)

    # ---- Phase B: native packed rasterization ----
    (num_rendered, rendered_image, rendered_normal, rendered_opacity, rendered_depth,
     rendered_feature, rendered_vfeature, weights, radii) = rasterize_gaussians_packed(
        means3D=means3D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        vertex_level=packed["_vertex_level_i32"],
        pool_index=packed["_pool_index_i32"],
        features=features,
        vfeatures1=vfeatures1,
        vfeatures4=vfeatures4,
        viewmatrix=raster_settings.viewmatrix,
        projmatrix=raster_settings.projmatrix,
        campos=raster_settings.campos,
        raster_settings=raster_settings)

    torch.cuda.synchronize()
    rendered_feature = rendered_feature / rendered_opacity.clamp_min(1e-5)
    rendered_vfeature = rendered_vfeature / rendered_opacity.clamp_min(1e-5)
    feature_dict = {}

    def opacity_feilter(r):
        return r * rendered_opacity + (1 - rendered_opacity) * bg_color[:, None, None]

    rendered_light, rendered_local_light, rendered_visibility \
        = rendered_feature.split([3, 3, 1], dim=0)
    feature_dict.update({"lights": opacity_feilter(rgb_to_srgb(rendered_light)),
                         "local_lights": opacity_feilter(rgb_to_srgb(rendered_local_light)),
                         "visibility": opacity_feilter(rendered_visibility),
                         })

    rendered_pbr, rendered_base_color, rendered_shading_normal, rendered_roughness, \
        rendered_direct_pbr, rendered_indirect_pbr \
        = rendered_vfeature.split([3, 3, 3, 1, 3, 3], dim=0)
    feature_dict.update({
        "base_color": opacity_feilter(rgb_to_srgb(rendered_base_color)),
        "direct": rgb_to_srgb(rendered_direct_pbr),
        "indirect": rgb_to_srgb(rendered_indirect_pbr),
        "roughness": opacity_feilter(rendered_roughness),
    })

    pbr = rendered_pbr
    rendered_pbr = pbr * rendered_opacity + (1 - rendered_opacity) * bg_color[:, None, None]

    rendered_pseudo_normal = depth2normal(rendered_depth, viewpoint_camera.image_mask.cuda(),
                                          viewpoint_camera)
    results = {"render": rendered_image,
               "depth": rendered_depth,
               "pbr": rgb_to_srgb(rendered_pbr),
               "normal": rendered_shading_normal,
               "opacity": rendered_opacity,
               "viewspace_points": torch.zeros_like(means3D),
               "pseudo_normal": rendered_pseudo_normal,
               "visibility_filter": radii > 0,
               "radii": radii,
               "num_rendered": num_rendered,
               }
    results.update(feature_dict)
    results["diffuse_light"] = aux["diffuse_light"]
    try:
        results["env"] = direct_light_env_light.get_env
    except AttributeError:
        pass

    directions = viewpoint_camera.get_world_directions()
    direct_env = direct_light_env_light.direct_light(directions.permute(1, 2, 0)).permute(2, 0, 1)
    results["render_env"] = rendered_image + (1 - rendered_opacity) * rgb_to_srgb(direct_env)
    results["pbr_env"] = rgb_to_srgb(pbr * rendered_opacity + (1 - rendered_opacity) * direct_env)
    results["env_only"] = rgb_to_srgb(direct_env)

    # PBR 顶点求值计数（plan §29）
    results["num_m1_shaded"] = aux["num_m1_shaded"]
    results["num_m4_shaded_vertices"] = aux["num_m4_shaded_vertices"]
    results["total_shaded_vertices"] = aux["total_shaded_vertices"]

    results["normal"] = (results["normal"].permute(1, 2, 0)
                         @ (viewpoint_camera.world_view_transform[:3, :3].permute(1, 0))).permute(2, 0, 1)
    results["pseudo_normal"] = (results["pseudo_normal"].permute(1, 2, 0)
                                @ (viewpoint_camera.world_view_transform[:3, :3].permute(1, 0))).permute(2, 0, 1)
    return results

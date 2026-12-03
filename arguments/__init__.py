from argparse import ArgumentParser, Namespace
import sys
import os


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.debug_cuda = False
        self.global_shs_degree = 3
        self.env_resolution = 16
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_SHs_python = False
        self.compute_cov3D_python = False
        self.tracing = False
        self.sample_num = 64
        self.debug = False
        self.save_training_vis = False
        self.save_training_vis_iteration = 1000
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000

        self.finetune_visibility = False

        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.normal_lr = 0.01
        self.sh_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.env_lr = 0.025
        self.env_rest_lr = 0.001
        # >0: stage-2 起步数达到该值后冻结环境光（requires_grad=False，
        # Adam 跳过该参数；前向渲染不变）。0 = 关闭。
        self.env_freeze_iter = 0
        # Decore：albedo–shading 解耦正则权重（线性 albedo 图与漫射光图的
        # 低频 per-channel 空间相关 → 0）。0 = 关闭。
        self.lambda_decore = 0.0
        # Decore 低通核（avg_pool 边长）：只在低频做去相关——高频上 albedo
        # 与局部光照物理耦合（表面细节/接触阴影），惩罚会破坏真实纹理。
        self.decore_pool = 16
        # EnvScaleEq：环境光缩放等变性正则（PBR 对光照整体缩放的线性响应）。
        # lambda=0 关闭；every=N 每 N 步做一次缩放渲染；s=缩放系数。
        self.lambda_env_scale_eq = 0.0
        self.env_scale_eq_every = 2
        self.env_scale_eq_s = 0.8
        # MultiEnv：多环境联合监督（换光 GT 直接监督第二光照下的渲染，
        # 双环境 GT 联合约束钉死 albedo-env 乘性歧义）。
        # lambda=0 关闭；every=N 每 N 步做一次换光监督；envs=轮换的 GT 环境名。
        self.lambda_multi_env = 0.0
        self.multi_env_every = 1
        self.multi_envs = ""
        # 窗口 LPIPS 特征均值减权（方案 2026-11-25）：rho>0 时特征差的窗口
        # 均值偏移项权重乘 (1−rho)（0.5=减半）；prog_lpips_vm=True 走等
        # 损失值对照（前向一致、梯度沿原 LPIPS 方向）。默认关（rho=0）。
        self.prog_lpips_rho = 0.0
        self.prog_lpips_vm = False
        # ND-LPIPS 阻尼特征归一化（方案 2026-11-26）：damp_alpha>0 时
        # 归一化分母 sqrt(||f||²+τ²)、τ=α·μ_ℓ（启动期 GT 前景标定一次，
        # 固定常数）；const_from_alpha>0 时为 C 组——按该 α 标定固定常数
        # c_α 后，监督走 c_α·D_0（τ=0 的标准 LPIPS × 固定标量）。
        self.prog_lpips_damp_alpha = 0.0
        self.prog_lpips_const_from_alpha = 0.0
        self.prog_lpips_const_scale = 1.0

        self.base_color_lr = 0.01
        self.roughness_lr = 0.01
        self.light_lr = 0.001
        self.light_rest_lr = 0.0001
        self.light_init = 3.0
        self.visibility_lr = 0.0025
        self.visibility_rest_lr = 0.0025

        self.percent_dense = 0.001
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        # self.max_points = 450_000
        self.max_points = 1_000_000

        # BA-SVG (Budgeted Adaptive 1/4/9 vertices)
        self.adaptive_vertex = False
        # Iterations (relative to the training start / checkpoint resume point)
        # to warm up with fixed-4 vertices before the one-shot allocation.
        # E.g. stage2 resumes at 30000 -> allocation fires at 35000.
        self.vertex_allocate_iter = 5_000
        self.vertex_p1 = 0.25
        self.vertex_p9 = 0.05
        self.gradient_ema_beta = 0.9
        self.radius_ema_beta = 0.95

        # BA-SVG V2 (Distortion-Aware Soft Protected Allocation)
        self.vertex_mode = 1             # 1 = V1 one-shot hard; 2 = V2 soft/protected
        self.vertex_merge_iters = 2_000  # soft-transition window after selection
        self.vertex_cand_factor = 2.0    # candidate pool = factor * n1 (budget repair)
        self.lambda_merge_a = 0.01       # merge-consistency weights (sec. 7)
        self.lambda_merge_r = 0.005
        self.lambda_merge_n = 0.01
        self.extra_lr_boost = 2.0        # extra-5 lr multiplier during the soft window
        self.alloc_shock_test = False    # render val views around allocation events
        self.alloc_shock_views = 5

        # RA-SVG (Relighting-Aware 1/4 Compression, post-training; M9 disabled)
        self.compression_mode = ""       # "" = off; "relight_14" = post-training 4->1
        self.vertex_ranking = "relight"  # "relight" (BRDF-response risk) | "complexity" (old V2 risk)
        self.ra_positions = 5            # quad sample positions (center + quadrant centers)
        self.ra_light_dirs = 8           # light directions per Gaussian
        self.ra_view_dirs = 4            # view directions per Gaussian
        self.random_seed = 0             # paired-seed: branches from one ckpt must sample identically

        # self.densify_grad_threshold = 0.0002  
        self.densify_grad_threshold = 0.00025
        self.densify_grad_normal_threshold = 2e-9
        self.normal_densify_from_iter = 0

        self.lambda_depth = 0.0
        self.lambda_depth_smooth = 0.0
        self.lambda_mask_entropy = 0.0
        
        self.lambda_opacity = 0.0
        self.lambda_opacity_start_iteration = 5000
        self.lambda_surface = 0.0
        
        self.lambda_normal_render_depth = 0.0
        self.lambda_normal_mvs_depth = 0.0
        self.lambda_normal_smooth = 0.0
        self.lambda_point_entropy = 0.0
        self.lambda_orientation = 0.0
        self.lambda_orientation_from_iter = 5000
        self.lambda_depth_var = 0.0
        self.lambda_scaling = 0.0

        self.lambda_dssim = 0.1
        self.lambda_pbr = 1
        self.lambda_radiance = 0.05
        self.lambda_light = 0.0
        self.lambda_base_color = 0.0
        self.lambda_base_color_smooth = 0.0
        self.lambda_roughness_smooth = 0.0
        self.lambda_light_smooth = 0.0
        self.lambda_visibility_smooth = 0.0
        self.lambda_visibility = 0.0
        self.lambda_env_smooth = 0.0

        self.lambda_local_lights_smooth = 1

        # ===== 渐进重建损失（损失改进方案 2026-11-15 §4.1/§4.4）=====
        # 关闭时 PBR 图像项走原表达式 (1-dssim)*L1 + dssim*(1-SSIM)，逐位等价。
        self.prog_enabled = False
        self.prog_rmse_peak = 0.7        # RMSE 最大混合比例 a(t)
        self.prog_rmse_start = 4000      # t 单位为 stage-2 更新次数
        self.prog_rmse_end = 10000
        self.prog_lpips_peak = 0.02      # LPIPS 峰值权重
        self.prog_lpips_start = 6000
        self.prog_lpips_ramp_end = 10000
        self.prog_lpips_decay_start = 14000
        self.prog_lpips_decay_end = 20000
        self.prog_lpips_decay_to = 0.5   # 末段保留比例（0.5 => 0.02 落到 0.01）
        self.prog_lpips_patch = 256      # 每步 LPIPS 训练窗口边长上限
        self.prog_lpips_net = "vgg"
        self.prog_lpips_seed = 2026      # 窗口抽样种子（按 t 派生，不占用主 RNG）
        self.prog_schedule_origin = 0    # 0 = 用首迭代（续训起点）作原点

        # ===== 材质相似性正则（§5/§6.1）=====
        # 用离线材质先验判断哪些区域该平滑；关闭时保留原 RGB 边缘引导平滑。
        self.mp_enabled = False
        self.mp_cache_dir = ""           # <cache_dir>/<scene>/<image_stem>.npz
        self.mp_scene_name = ""          # 空 = 用 source_path 的目录名
        self.mp_grid_size = 256          # 正则网格最长边（与离线缓存一致）
        self.mp_schedule_origin = 0      # 0 = 用首迭代
        self.mp_ramp_start = 2000        # s(t)：原平滑 -> 先验正则的替换进度
        self.mp_ramp_end = 4000
        self.mp_offsets = "1,4,16"       # 正则网格上的偏移距离（含横纵两向）
        self.mp_weight_albedo = 0.1      # 对应原 lambda_base_color_smooth
        self.mp_weight_roughness = 0.05  # 对应原 lambda_roughness_smooth
        self.mp_c_albedo = 1.0           # 一次性梯度量级标定系数 c_A
        self.mp_c_roughness = 1.0        # c_R
        self.mp_eps = 0.001              # 鲁棒 rho 的平滑项
        self.mp_probe_every = 0          # >0 时按该周期打印新旧项梯度 RMS

        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)
    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)

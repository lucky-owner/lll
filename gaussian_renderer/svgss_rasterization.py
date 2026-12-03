import os
import re
from typing import NamedTuple
import torch.nn as nn
import torch
from utils.system_utils import Timing


def _rasterize_nargs(fn) -> int:
    doc = getattr(fn, "__doc__", "") or ""
    if "->" not in doc:
        return -1
    return len(set(re.findall(r"arg\d+", doc.split("->")[0])))


# This wrapper calls _C.rasterize_gaussians with 26 positional args (the args
# tuple below). A prebuilt svgss_rasterization on sys.path (site-packages)
# exists with an OLDER 29-arg ABI; importing it silently crashes the first
# render with a pybind TypeError. Only an ABI-matching prebuilt is accepted.
_EXPECTED_NARGS = 26


def _load_C():
    # 1) prebuilt module on sys.path, only if its ABI matches
    try:
        from svgss_rasterization import _C as _C_pre
        if _rasterize_nargs(_C_pre.rasterize_gaussians) == _EXPECTED_NARGS:
            return _C_pre
    except Exception:
        pass
    # 2) the project JIT cache under TORCH_EXTENSIONS_DIR (the .pyd there was
    #    built from the matching sources; load it directly so a missing
    #    source tree can never force a broken rebuild)
    try:
        import glob
        import importlib.util
        import sys
        # the rejected prebuilt package above sits in sys.modules under the
        # same name and breaks create_dynamic for the cached .pyd
        for _k in [k for k in list(sys.modules)
                   if k == "svgss_rasterization" or k.startswith("svgss_rasterization.")]:
            del sys.modules[_k]
        ext_root = os.environ.get("TORCH_EXTENSIONS_DIR", "")
        cands = []
        if ext_root:
            cands += [os.path.join(ext_root, "svgss_rasterization",
                                   "svgss_rasterization.pyd")]
            cands += glob.glob(os.path.join(ext_root, "*-win-amd64",
                                            "svgss_rasterization",
                                            "svgss_rasterization.pyd"))
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib):
            os.add_dll_directory(torch_lib)
        for cand in cands:
            if os.path.exists(cand):
                spec = importlib.util.spec_from_file_location(
                    "svgss_rasterization", cand)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if _rasterize_nargs(mod.rasterize_gaussians) == _EXPECTED_NARGS:
                    return mod
    except Exception:
        pass
    # 3) JIT build from the in-repo source tree (svgss_rasterization/, the
    #    hyphenated upstream directory was removed in the 10-08 cleanup)
    from torch.utils.cpp_extension import load

    parent_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "svgss_rasterization")
    return load(
        name='svgss_rasterization',
        extra_cuda_cflags=["-I " + os.path.join(parent_dir, "third_party/glm/"), "-O3"],
        extra_cflags=["-O3"],
        sources=[
            os.path.join(parent_dir, "cuda_rasterizer/rasterizer_impl.cu"),
            os.path.join(parent_dir, "cuda_rasterizer/forward.cu"),
            os.path.join(parent_dir, "cuda_rasterizer/backward.cu"),
            os.path.join(parent_dir, "rasterize_points.cu"),
            os.path.join(parent_dir, "ext.cpp")],
        verbose=True)


_C = _load_C()


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)


# def rasterize_gaussians(
#         means3D,
#         means2D,
#         features,
#         sh,
#         colors_precomp,
#         opacities,
#         scales,
#         rotations,
#         cov3Ds_precomp,
#         raster_settings,
# ):
#     return _RasterizeGaussians.apply(
#         means3D,
#         means2D,
#         features,
#         sh,
#         colors_precomp,
#         opacities,
#         scales,
#         rotations,
#         cov3Ds_precomp,
#         raster_settings,
#     )

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    features,
    vfeatures,
    extra_index,
    extra_vfeatures,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    viewmatrix,
    projmatrix,
    campos,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        features,
        vfeatures,
        extra_index,
        extra_vfeatures,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        viewmatrix,
        projmatrix,
        campos,
        raster_settings,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        features,
        vfeatures,
        extra_index,
        extra_vfeatures,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        viewmatrix,
        projmatrix,
        campos,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        # args = (
        #     raster_settings.bg,
        #     means3D,
        #     features,
        #     colors_precomp,
        #     opacities,
        #     scales,
        #     rotations,
        #     raster_settings.scale_modifier,
        #     cov3Ds_precomp,
        #     raster_settings.viewmatrix,
        #     raster_settings.projmatrix,
        #     raster_settings.tanfovx,
        #     raster_settings.tanfovy,
        #     raster_settings.cx,
        #     raster_settings.cy,
        #     raster_settings.image_height,
        #     raster_settings.image_width,
        #     sh,
        #     raster_settings.sh_degree,
        #     raster_settings.campos,
        #     raster_settings.prefiltered,
        #     raster_settings.computer_pseudo_normal,
        #     raster_settings.debug
        # )

        args = (
            raster_settings.bg,
            means3D,
            features,
            vfeatures,
            extra_index,
            extra_vfeatures,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            viewmatrix,
            projmatrix,
            raster_settings.prcppoint,
            raster_settings.patch_bbox,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.config
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
            try:
                num_rendered, color, normal, depth, opacity, feature, vfeature, weights, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(
                    *args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, normal, depth, opacity, feature, vfeature, weights, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(
                *args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, features, vfeatures, extra_index, extra_vfeatures, scales, rotations, cov3Ds_precomp,
                              radii, sh, geomBuffer, binningBuffer, imgBuffer)
        return num_rendered, color, normal, opacity, depth, feature, vfeature, weights, radii

    @staticmethod
    def backward(ctx, grad_num_rendered, grad_out_color, grad_out_normal, grad_out_opacity, grad_out_depth,
                 grad_out_feature, grad_out_vfeature, grad_out_weights, grad_out_radii):
        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, features, vfeatures, extra_index, extra_vfeatures, scales, rotations, cov3Ds_precomp, radii, sh, \
            geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        # args = (raster_settings.bg,
        #         means3D,
        #         features,
        #         radii,
        #         colors_precomp,
        #         scales,
        #         rotations,
        #         raster_settings.scale_modifier,
        #         cov3Ds_precomp,
        #         raster_settings.viewmatrix,
        #         raster_settings.projmatrix,
        #         raster_settings.tanfovx,
        #         raster_settings.tanfovy,
        #         grad_out_color,
        #         grad_out_normal,
        #         grad_out_opacity,
        #         grad_out_depth,
        #         grad_out_feature,
        #         sh,
        #         raster_settings.sh_degree,
        #         raster_settings.campos,
        #         geomBuffer,
        #         num_rendered,
        #         binningBuffer,
        #         imgBuffer,
        #         raster_settings.backward_geometry,
        #         raster_settings.debug)
        
        args = (raster_settings.bg,
                means3D,
                features,
                vfeatures,
                extra_index,
                extra_vfeatures,
                radii,
                colors_precomp,
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.prcppoint,
                raster_settings.patch_bbox,
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color, 
                grad_out_normal,
                grad_out_depth,
                grad_out_opacity,
                grad_out_feature,
                grad_out_vfeature,
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug,
                raster_settings.config)
        # # Compute gradients for relevant tensors by invoking backward method
        # if raster_settings.debug:
        #     cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
        #     try:
        #         grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_features, grad_cov3Ds_precomp, \
        #             grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)
        #     except Exception as ex:
        #         torch.save(cpu_args, "snapshot_bw.dump")
        #         print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
        #         raise ex
        # else:
        #     grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_features, grad_cov3Ds_precomp, \
        #         grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_backward(*args)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_features, grad_vfeatures, grad_extra_vfeatures, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_viewmat, grad_projmat, grad_campos = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_features, grad_vfeatures, grad_extra_vfeatures, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_viewmat, grad_projmat, grad_campos = _C.rasterize_gaussians_backward(*args)

        # grads = (
        #     grad_means3D,
        #     grad_means2D,
        #     grad_features,
        #     grad_sh,
        #     grad_colors_precomp,
        #     grad_opacities,
        #     grad_scales,
        #     grad_rotations,
        #     grad_cov3Ds_precomp,
        #     None,
        # )

        grads = (
            grad_means3D,
            grad_means2D,
            grad_features,
            grad_vfeatures,
            None,  # extra_index: integer indices, no gradient
            grad_extra_vfeatures,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_viewmat,
            grad_projmat,
            grad_campos,
            None,
        )

        return grads


# class GaussianRasterizationSettings(NamedTuple):
#     image_height: int
#     image_width: int
#     tanfovx: float
#     tanfovy: float
#     cx: float
#     cy: float
#     bg: torch.Tensor
#     scale_modifier: float
#     viewmatrix: torch.Tensor
#     projmatrix: torch.Tensor
#     sh_degree: int
#     campos: torch.Tensor
#     prefiltered: bool
#     backward_geometry: bool
#     computer_pseudo_normal: bool
#     debug: bool

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    patch_bbox: torch.Tensor
    prcppoint: torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool
    config: torch.Tensor


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)

        return visible

    def forward(self, means3D, means2D, opacities, shs=None, colors_precomp=None,
                scales=None, rotations=None, cov3D_precomp=None, features=None, vfeatures=None,
                extra_index=None, extra_vfeatures=None):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
                (scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        if features is None:
            features = torch.empty_like(means3D[..., :0])

        if vfeatures is None:
            vfeatures = torch.empty_like(means3D[..., :0])

        if extra_index is None or extra_vfeatures is None or extra_vfeatures.numel() == 0:
            extra_index = torch.full((means3D.shape[0],), -1, dtype=torch.int32, device=means3D.device)
            extra_vfeatures = vfeatures.new_empty((0, 0))

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            features,
            vfeatures,
            extra_index,
            extra_vfeatures,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.campos,
            raster_settings
        )
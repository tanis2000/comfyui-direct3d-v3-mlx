import platform
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from comfy_api.latest import Types, io
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from PIL import Image

from ..nodes_registry import comfy_node

# The Direct3D-V3-mlx fork has no setup.py: it is a git submodule that we import from.
_VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "Direct3D-V3-mlx"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

RESOLUTIONS = ["512", "1024", "1536"]
_PIPELINE_CACHE = {}


def _check_apple_silicon():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Direct3D-V3 MLX only runs on Apple Silicon (macOS arm64).")


def _to_pil(image, mask) -> Image.Image:
    """First batch item as a PIL image. A mask becomes the alpha channel, which skips BiRefNet background removal."""
    array = (image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    if mask is None:
        return Image.fromarray(array)
    alpha = (mask[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(np.dstack([array, alpha]), "RGBA")


def _get_pipeline(low_ram: bool):
    from direct3d.pipeline_mlx import Direct3DV3Pipeline

    pipeline = _PIPELINE_CACHE.get(low_ram)
    if pipeline is None:
        _PIPELINE_CACHE.clear()
        # local_files_only: the weights, DINOv3 and BiRefNet must already be in the HF cache (HF_HUB_CACHE).
        pipeline = Direct3DV3Pipeline.from_pretrained(local_files_only=True, low_ram=low_ram)
        _PIPELINE_CACHE[low_ram] = pipeline
    return pipeline


@comfy_node(name="Direct3DV3Refine", description="Direct3D-V3 MLX Refine Mesh")
class Direct3DV3Refine(io.ComfyNode):
    """Refine a coarse mesh with the Direct3D-V3 cascade (512, then 1024, then 1536 up to `resolution`)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Direct3DV3Refine",
            category="Direct3DV3MLX",
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Reference image aligned with the coarse mesh. A surface normal map or white clay render gives "
                    "finer detail than RGB.",
                ),
                io.Mesh.Input("coarse_mesh", tooltip="Coarse mesh aligned with the image, e.g. from VecShape MLX."),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Foreground mask. If not connected, the background is removed with BiRefNet.",
                ),
                io.Combo.Input("resolution", options=RESOLUTIONS, default="1024"),
                io.Int.Input("num_inference_steps", default=15, min=1, max=100, tooltip="Steps of every stage."),
                io.Float.Input("guidance_scale", default=4.0, min=0.0, max=20.0, step=0.1, tooltip="CFG of every stage."),
                io.Int.Input("seed", default=2026, min=0, max=0xFFFFFFFF),
                io.Int.Input(
                    "max_tokens",
                    default=180_000,
                    min=1,
                    max=1_000_000,
                    tooltip="Cap on the sparse tokens per stage. Lower it to save memory and time, at the cost of fine detail.",
                ),
                io.Int.Input(
                    "target_faces",
                    default=4_000_000,
                    min=0,
                    max=20_000_000,
                    tooltip="Simplify to about this many faces (at least 10000). 0 keeps the full mesh.",
                ),
                io.Boolean.Input(
                    "low_ram",
                    default=False,
                    tooltip="Stream the transformer blocks from disk, one at a time. Same result and speed, much less memory.",
                ),
            ],
            outputs=[io.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(
        cls, image, coarse_mesh, resolution, num_inference_steps, guidance_scale, seed, max_tokens, target_faces, low_ram, mask=None
    ) -> io.NodeOutput:
        _check_apple_silicon()
        pipeline = _get_pipeline(low_ram)
        stages = [stage for stage in map(int, RESOLUTIONS) if stage <= int(resolution)]
        progress = ProgressBar(len(stages) * num_inference_steps)
        done = {}

        def on_step(stage, completed, total):
            done[stage] = completed
            progress.update_absolute(sum(done.values()))
            throw_exception_if_processing_interrupted()

        coarse = trimesh.Trimesh(
            coarse_mesh.vertices[0].cpu().numpy(), coarse_mesh.faces[0].cpu().numpy(), process=False
        )
        mesh = pipeline(
            _to_pil(image, mask),
            coarse,
            resolution=int(resolution),
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            max_tokens=max_tokens,
            target_faces=target_faces or None,
            on_sampling_step=on_step,
        )
        vertices = torch.from_numpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32)).unsqueeze(0)
        faces = torch.from_numpy(np.ascontiguousarray(mesh.faces, dtype=np.int64)).unsqueeze(0)
        return io.NodeOutput(Types.MESH(vertices=vertices, faces=faces))

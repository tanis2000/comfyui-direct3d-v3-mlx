# comfyui-direct3d-v3-mlx

ComfyUI node that refines a coarse mesh into a high-detail 3D mesh with
[Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3) (latent-free sparse voxel diffusion),
natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx). It wraps
[dgrauet/Direct3D-V3-mlx](https://github.com/dgrauet/Direct3D-V3-mlx), included as a git submodule in
`vendor/` (that fork has no `setup.py`).

The coarse mesh comes from [comfyui-vecshape-mlx](https://github.com/tanis2000/comfyui-vecshape-mlx) or any aligned mesh.
ComfyUI core also has a PyTorch Direct3D-V3 implementation (`Direct3D-V3 Conditioning` and friends); this pack
is the MLX route.

## Requirements

- macOS on Apple Silicon. The node raises on any other platform.
- `git clone --recurse-submodules` (or `git submodule update --init`), then `pip install -r requirements.txt`
  (`mlx>=0.32.5`, `mlx-vlm>=0.8.4,<0.9`).
- Models are loaded **from the local Hugging Face cache only**. Start ComfyUI with `HF_HUB_CACHE` pointing at a cache
  that holds:
  - `dgrauet/direct3d-v3-1.1-mlx` (8.5 GB; set `DIRECT3D_MLX_WEIGHTS_DIR` to use a local copy)
  - `facebook/dinov3-vith16plus-pretrain-lvd1689m` (gated: accept the license, then `hf auth login`)
  - `ZhengPeng7/BiRefNet` (`model.safetensors`, only used when no mask is connected)

## Node

**Direct3DV3Refine** (`Direct3DV3MLX`): `image`, `coarse_mesh` (+ optional `mask`) -> `MESH`.
`resolution` (512 / 1024 / 1536: runs the cascade up to it), `num_inference_steps` (15) and `guidance_scale` (4.0)
for every stage, `seed`, `max_tokens`, `target_faces` (0 = no simplification), `low_ram`.

- `image` must be aligned with the mesh. A surface normal map or white clay render gives finer detail than RGB.
- `low_ram` streams the transformer blocks from disk: same result and speed, much less memory. Upstream measured
  1024 at about 41 min and 1536 at minutes per forward on an M2 Pro 32 GB.
- A seed does not reproduce the PyTorch reference's mesh.

## Example

[`examples/direct3d_v3_mlx_image_to_mesh.json`](examples/direct3d_v3_mlx_image_to_mesh.json): `LoadImage` ->
`VecShapeGenerate` -> `Direct3DV3Refine` -> `SaveGLB`, with the normal-map step done by `Qwen21Generate`
(from [comfyui-qwen2.1-mlx](https://github.com/tanis2000/comfyui-qwen2.1-mlx)) using the upstream prompt in
[`examples/normal_map_prompt.txt`](examples/normal_map_prompt.txt). Skip the Qwen step by wiring the
image straight to the refine node. To use your own mesh instead of VecShape, the workflow also has `Load 3D` ->
`Get 3D Components` (core nodes) ready to connect to `coarse_mesh`; the mesh must be aligned with the image. Qwen-Image 2.1 is under the Qwen research license (non-commercial).

## License

MIT for this pack. Direct3D-V3 and Direct3D-V3-mlx are MIT.

"""ComfyUI-Direct3D-V3-MLX: Direct3D-V3 mesh refinement on Apple Silicon via MLX (dgrauet/Direct3D-V3-mlx)."""

from . import nodes  # noqa: F401  (imports register nodes via nodes_registry)
from .nodes_registry import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__version__ = "0.1.0"

WEB_DIRECTORY = None

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

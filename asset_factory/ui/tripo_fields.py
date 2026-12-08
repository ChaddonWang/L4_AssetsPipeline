"""Editable native Tripo generation settings. None leaves a field to the service."""
from ..tripo import MODEL_VERSION

BOOL = (True, False)
# None denotes an optional integer.
FIELDS = {
    "model": ("几何模型", (MODEL_VERSION, "v3.0-20250812", "P2-20260801", "P1-20260311")),
    "geometry_quality": ("几何质量", ("standard", "detailed")),
    "face_limit": ("面数上限", None),
    "generate_parts": ("自动分件", BOOL),
    "quad": ("四边面", BOOL),
    "smart_low_poly": ("智能低模", BOOL),
    "export_uv": ("生成 UV", BOOL),
    "texture": ("生成贴图", BOOL),
    "pbr": ("PBR 材质", BOOL),
    "texture_quality": ("贴图质量", ("standard", "fast", "detailed", "extreme")),
    "texture_version": ("贴图模型", ("v3.5-20260815", "v3.0-20250812")),
    "delight": ("去除烘焙光照", BOOL),
    "texture_alignment": ("纹理对齐", ("original_image", "geometry")),
    "orientation": ("模型朝向", ("default", "align_image")),
    "export_orientation": ("导出前向轴", ("+x", "-x", "+y", "-y")),
    "auto_size": ("自动尺寸", BOOL),
    "enable_image_autofix": ("输入图增强", BOOL),
    "model_seed": ("几何种子", None),
    "texture_seed": ("贴图种子", None),
    "compress": ("几何压缩", ("geometry",)),
}

"""Run inside Blender or its bpy Python distribution."""
import json
from pathlib import Path
import sys

import bpy


def main(source, output, split):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if source.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif source.suffix.lower() in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif source.suffix.lower() == ".obj":
        bpy.ops.wm.obj_import(filepath=str(source))
    else:
        raise ValueError(f"不支持的 Tripo 模型 {source.suffix}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Tripo 输出缺少网格")
    sizes = [len(poly.vertices) for obj in meshes for poly in obj.data.polygons]
    stats = {"source_objects": len(meshes), "source_faces": len(sizes), "source_quads": sizes.count(4)}
    if split:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.wm.usd_export(filepath=str(output), convert_orientation=True, export_global_up_selection="Y",
                          export_global_forward_selection="NEGATIVE_Z", export_textures=True,
                          export_textures_mode="NEW", export_lights=False, export_cameras=False,
                          triangulate_meshes=False)
    (output.parent / "source_stats.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    src, dst, do_split = sys.argv[-3:]
    main(Path(src), Path(dst), do_split == "1")

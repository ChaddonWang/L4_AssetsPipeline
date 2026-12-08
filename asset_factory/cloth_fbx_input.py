"""Import raw FBX surfaces through the bundled Assimp bindings."""

import numpy as np

from .cloth_mesh import Face, Mesh, check_mesh


def import_fbx(source):
    import assimp_py as assimp

    flags = assimp.Process_Triangulate | assimp.Process_JoinIdenticalVertices | assimp.Process_ValidateDataStructure
    try:
        scene = assimp.import_file(str(source), flags)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"无法导入 FBX：{source.name} · {exc}") from exc

    points, uv, faces = [], [], []
    point_count = 0

    def walk(node, parent, group):
        nonlocal point_count
        transform = parent @ np.asarray(node.transformation, dtype=float)
        reverse = np.linalg.det(transform[:3, :3]) < 0
        for index in node.mesh_indices:
            data = scene.meshes[index]
            vertices = np.asarray(data.vertices).reshape(-1, 3)
            indices = np.asarray(data.indices)
            if len(indices) != data.num_faces * 3:
                raise ValueError("FBX 原料只支持多边形表面")
            rings = indices.reshape(-1, 3)
            if reverse:
                rings = rings[:, ::-1]
            texcoords = None
            if data.texcoords:
                texcoords = np.asarray(data.texcoords[0]).reshape(-1, data.num_uv_components[0])[:, :2]
            uv_offset = len(uv)
            if texcoords is not None:
                uv.extend(map(tuple, texcoords.tolist()))
            labels = (data.name or node.name, group, scene.materials[data.material_index].get("NAME", ""), "off")
            for ring in rings.tolist():
                face_uv = tuple(i + uv_offset for i in ring) if texcoords is not None else (None,) * 3
                faces.append(Face(tuple(i + point_count for i in ring), face_uv, (None,) * 3, labels))
            points.append(vertices @ transform[:3, :3].T + transform[:3, 3])
            point_count += len(vertices)
        for child in node.children:
            walk(child, transform, f"{group}/{child.name}")

    walk(scene.root_node, np.eye(4), scene.root_node.name)
    return check_mesh(Mesh(np.vstack(points) if points else np.empty((0, 3)), faces, uv, []))

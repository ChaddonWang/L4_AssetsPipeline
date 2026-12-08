"""Indexed working surface for Tripo seam surgery. UVs remain per render vertex."""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import trimesh

from .garment_native import read_glb, read_glb_header, write_glb
from .garment_native_folds import accessor, primitive_frames


@dataclass
class Surface:
    v: np.ndarray
    uv: np.ndarray
    f: np.ndarray
    group: np.ndarray
    labels: list
    materials: list

    def add_vertices(self, v, uv):
        first = len(self.v)
        self.v = np.vstack((self.v, v))
        self.uv = np.vstack((self.uv, np.asarray(uv, dtype=np.float32)))
        return np.arange(first, len(self.v), dtype=np.int32)

    def add_faces(self, faces, label):
        idx = len(self.labels)
        self.labels.append(label)
        f = np.asarray(faces, np.int32)
        self.f = np.vstack((self.f, f))
        self.group = np.r_[self.group, np.full(len(f), idx, np.int32)]

    def remove(self, ids):
        keep = np.ones(len(self.f), bool)
        keep[ids] = False
        self.f, self.group = self.f[keep], self.group[keep]

    def face_ids(self, job):
        ids = [i for i, x in enumerate(self.labels) if x["job"] == job]
        return np.flatnonzero(np.isin(self.group, ids))


def preview_geometry(path):
    """Read the shared vertex buffer once for viewport previews across all material slots."""
    if Path(path).suffix.lower() != ".glb":
        return None
    with Path(path).open("rb") as stream:
        try:
            doc = read_glb_header(stream)
        except (ValueError, struct.error):
            return None
        extras = doc.get("asset", {}).get("extras")
        if not isinstance(extras, dict) or not extras.get("sewn_surface"):
            return None
        size, kind = struct.unpack("<I4s", stream.read(8))
        if kind != b"BIN\0":
            raise ValueError("缝合网格缺少二进制缓冲区")
        buf = stream.read(size)
    prims = doc["meshes"][0]["primitives"]
    points = accessor(doc, buf, prims[0]["attributes"]["POSITION"])
    faces = np.concatenate(
        [accessor(doc, buf, prim["indices"]).reshape(-1, 3) for prim in prims]
    )
    return trimesh.Trimesh(points, faces, process=False)


def read_surface(path):
    doc, data = read_glb(path)
    if doc.get("asset", {}).get("extras", {}).get("sewn_surface"):
        mesh = doc["meshes"][0]
        attr = mesh["primitives"][0]["attributes"]
        v = accessor(doc, data, attr["POSITION"]).astype(float)
        uv = accessor(doc, data, attr["TEXCOORD_0"]).copy()
        fs, groups, labels = [], [], []
        for i, prim in enumerate(mesh["primitives"]):
            if prim["extras"]["material"] != prim["material"]:
                raise ValueError("空材质分组与实际 primitive 绑定不一致")
            if prim["attributes"] != attr:
                raise ValueError("缝合网格的共用属性缓冲区不一致")
            f = accessor(doc, data, prim["indices"]).reshape(-1, 3)
            fs.append(f)
            groups.append(np.full(len(f), i, np.int32))
            labels.append(prim["extras"])
        return Surface(
            v,
            uv,
            np.vstack(fs).astype(np.int32),
            np.concatenate(groups),
            labels,
            doc["materials"],
        )
    vs, uvs, fs, groups, labels = [], [], [], [], []
    names = {id(p): m["name"] for m in doc["meshes"] for p in m["primitives"]}
    offset = 0
    for idx in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        root = doc["nodes"][idx]
        frame = np.array(root["matrix"]).reshape(4, 4).T
        for prim, rel in primitive_frames(doc, root):
            attrs = prim["attributes"]
            if "TEXCOORD_0" not in attrs or set(attrs) - {
                "POSITION",
                "NORMAL",
                "TEXCOORD_0",
            }:
                raise ValueError("缝合输入需要静态 Tripo 网格、原始 UV 和法线")
            v = trimesh.transform_points(
                accessor(doc, data, attrs["POSITION"]), frame @ rel
            )
            uv = accessor(doc, data, attrs["TEXCOORD_0"])
            f = accessor(doc, data, prim["indices"]).reshape(-1, 3).astype(np.int32)
            vs.append(v)
            uvs.append(uv)
            fs.append(f + offset)
            groups.append(np.full(len(f), len(labels), np.int32))
            labels.append(
                {
                    "job": root["name"],
                    "name": names[id(prim)],
                    "material": prim["material"],
                }
            )
            offset += len(v)
    return Surface(
        np.vstack(vs),
        np.vstack(uvs),
        np.vstack(fs),
        np.concatenate(groups),
        labels,
        doc["materials"],
    )


def control_points(v):
    # Match native UV-split corners within one tenth of a micron.
    coord = np.ascontiguousarray(
        np.rint(np.asarray(v, dtype=np.float64) * 1.0e7).astype(np.int32)
    )
    _, first, cp = np.unique(
        coord.view("V12").ravel(), return_index=True, return_inverse=True
    )
    return first, cp


def save_surface(mesh, path):
    v, f = mesh.v, mesh.f
    binary = bytearray()
    doc = {
        "asset": {"version": "2.0", "extras": {"sewn_surface": True}},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Garment"}],
        "meshes": [{"name": "Garment", "primitives": []}],
        "materials": mesh.materials,
        "accessors": [],
        "bufferViews": [],
    }

    def field(a, kind, dtype, component, target):
        a = np.ascontiguousarray(a, dtype=dtype)
        binary.extend(b"\0" * (-len(binary) % 4))
        buf = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(binary),
                "byteLength": a.nbytes,
                "target": target,
            }
        )
        binary.extend(a.tobytes())
        entry = {
            "bufferView": buf,
            "componentType": component,
            "count": len(a),
            "type": kind,
        }
        if kind == "VEC3":
            entry.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    normals = np.zeros_like(v)
    for batch in np.array_split(f, max(1, len(f) // 120000)):
        a, b, c = v[batch].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        for k in range(3):
            np.add.at(normals, batch[:, k], n)
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:, None], 1.0e-18)
    normals[norms < 1.0e-18] = [0, 1, 0]
    attrs = {
        "POSITION": field(v, "VEC3", "<f4", 5126, 34962),
        "TEXCOORD_0": field(mesh.uv, "VEC2", "<f4", 5126, 34962),
        "NORMAL": field(normals, "VEC3", "<f4", 5126, 34962),
    }
    for i, label in enumerate(mesh.labels):
        face = f[mesh.group == i]
        if len(face):
            index = field(face.flatten(), "SCALAR", "<u4", 5125, 34963)
            doc["meshes"][0]["primitives"].append(
                {
                    "attributes": attrs,
                    "indices": index,
                    "material": label["material"],
                    "extras": label,
                }
            )
    doc["buffers"] = [{"byteLength": len(binary)}]
    write_glb(Path(path), doc, binary)


def save_obj(mesh, path):
    # OBJ has independent position and face-corner UV indices.
    first, cp = control_points(mesh.v)
    with Path(path).open("w") as dst:
        dst.write("mtllib garment.mtl\n")
        np.savetxt(dst, mesh.v[first], fmt="v %.9f %.9f %.9f")
        np.savetxt(dst, mesh.uv, fmt="vt %.9g %.9g")
        for i, label in enumerate(mesh.labels):
            faces = mesh.f[mesh.group == i]
            if not len(faces):
                continue
            dst.write(
                f"g {label['name']}\nusemtl {mesh.materials[label['material']]['name']}\n"
            )
            for batch in np.array_split(faces, max(1, len(faces) // 100000)):
                pairs = np.stack((cp[batch] + 1, batch + 1), axis=2).reshape(-1, 6)
                np.savetxt(dst, pairs, fmt="f %d/%d %d/%d %d/%d")
    Path(path).with_name("garment.mtl").write_text(
        "".join(f"newmtl {m['name']}\n\n" for m in mesh.materials)
    )

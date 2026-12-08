"""Render the converted asset inside Isaac Sim's Default Stage."""
from pathlib import Path
import math
import sys


def render(entry, app):
    import numpy as np
    from PIL import Image
    import omni.kit.stage_templates
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    omni.kit.stage_templates.new_stage(template="default stage")
    for _ in range(10):
        app.update()
    stage = omni.usd.get_context().get_stage()
    presentation = UsdGeom.Xform.Define(stage, "/World/SurfacePreview")
    obj = UsdGeom.Xform.Define(stage, "/World/SurfacePreview/Asset").GetPrim()
    obj.GetPayloads().AddPayload(entry.as_posix())
    body, = obj.GetChild("Geometry").GetChildren()
    visual, = body.GetChild("Visuals").GetChildren()
    sim = body.GetChild(body.GetName() + "_Sim001")
    material = UsdShade.MaterialBindingAPI(sim).ComputeBoundMaterial(materialPurpose="physics")[0]
    if not (body.HasAPI("OmniPhysicsDeformableBodyAPI") and body.HasAPI("PhysxSurfaceDeformableBodyAPI")
            and sim.HasAPI("OmniPhysicsSurfaceDeformableSimAPI") and sim.HasAPI("PhysicsCollisionAPI")
            and material and material.GetPrim().HasAPI("PhysxSurfaceDeformableMaterialAPI")
            and all(p.HasAPI("OmniPhysicsDeformablePoseAPI", "bind") for p in (visual, sim))):
        raise ValueError("Isaac Sim 未识别柔体主体、仿真网格、绑定姿态或物理材料")
    points = np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get(), dtype=float)
    lo, hi = points.min(0), points.max(0)
    scale = 1. / max(hi - lo)
    offset = -(hi + lo) * scale / 2
    offset[2] = .005 - lo[2] * scale
    transform = Gf.Matrix4d().SetScale(scale)
    transform.SetTranslateOnly(Gf.Vec3d(*offset))
    presentation.AddTransformOp().Set(transform)
    points = points * scale + offset
    center = Gf.Vec3d(*((points.min(0) + points.max(0)) / 2))
    angle = math.radians(25)
    axis = math.cos(angle) / math.sqrt(2)
    front = Sdf.Layer.FindOrOpen(str(entry)).customLayerData.get("clothFrontAxis")
    # Offset from the confirmed front to frame the garment from its left.
    direction = Gf.Vec3d(-axis if front == "+Y" else axis, axis, math.sin(angle))
    up = Gf.Vec3d(0, 0, 1)
    view = Gf.Matrix4d().SetLookAt(center + 3 * direction, center, up)
    projected = np.c_[points, np.ones(len(points))] @ np.asarray(view)
    xy = projected[:, :2]
    middle = (xy.min(0) + xy.max(0)) / 2
    center = view.GetInverse().Transform(Gf.Vec3d(*middle, -3))
    cam = UsdGeom.Camera.Define(stage, "/World/SurfaceCamera")
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(center + 3 * direction, center, up).GetInverse())
    cam.CreateProjectionAttr("orthographic")
    cam.CreateClippingRangeAttr(Gf.Vec2f(.001, 100))
    aperture = float(np.max(np.ptp(xy, axis=0))) * 10 / .75
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture)
    product = rep.create.render_product(str(cam.GetPath()), (1024, 1024))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    rep.orchestrator.step(rt_subframes=16, pause_timeline=True)
    pixels = rgb.get_data()
    if pixels.shape != (1024, 1024, 4) or pixels[:, :, :3].std() < 2:
        raise ValueError("Isaac Sim 返回空白预览")
    image = Image.fromarray(pixels).convert("RGB")
    preview = entry.parent / "Previews/thumbnails.png"
    preview.parent.mkdir()
    image.save(preview)
    thumbnail = entry.parent / ".thumbs/256x256" / (entry.name + ".png")
    thumbnail.parent.mkdir(parents=True)
    image.resize((256, 256), Image.Resampling.LANCZOS).save(thumbnail)
    rgb.detach([product])
    product.destroy()


if __name__ == "__main__":
    entry = Path(sys.argv[1]).resolve()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 1024, "height": 1024})
    try:
        render(entry, app)
    finally:
        app.close()

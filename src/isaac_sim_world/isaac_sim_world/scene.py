"""Create a fixed-base USD articulation directly from the existing URDF meshes."""
import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from .model import ARM, FINGERS, origin, vector, rotation, unit_poses

ROOT = "/World/Robot"


def transform(prim):
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.copy()


def set_transform(shape, matrix):
    shape.MakeMatrixXform().Set(Gf.Matrix4d(*matrix.T.ravel()))


def quat(matrix):
    return Gf.Matrix4d(*np.block([[matrix.T, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]).ravel()).ExtractRotationQuat()


def vec(values):
    return Gf.Vec3f(*map(float, values))


def collision(prim, material, convex=False):
    UsdPhysics.CollisionAPI.Apply(prim)
    if convex:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(.001)
    api.CreateRestOffsetAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def box(stage, path, position, size, color):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    shape.AddScaleOp().Set(vec(size))
    shape.CreateDisplayColorAttr([vec(color)])
    return shape


def stl(path):
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * count:
        raise ValueError(f"Expected binary STL: {path}")
    dtype = np.dtype([("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(data, dtype=dtype, count=count, offset=84)["points"].copy()


def mesh(stage, path, triangles, color):
    points = np.ascontiguousarray(triangles.reshape(-1, 3), dtype=np.float32)
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreateDisplayColorAttr([vec(color)])
    return shape


def energy_unit(stage, triangles, config, material, name, pose):
    path = f"/World/{name}"
    root = UsdGeom.Xform.Define(stage, path)
    set_transform(root, pose)
    z = triangles[:, :, 2]
    radius = np.linalg.norm(triangles[:, :, :2], axis=2)
    # The white sleeve runs between the two shoulders. Raised ribs and caps are black.
    sleeve = ((z.min(axis=1) < 0) & (z.max(axis=1) > 0)
              & (radius.min(axis=1) > .028) & (radius.max(axis=1) <= .03001))
    black = (.009, .009, .010)
    mesh(stage, path + "/Visual", triangles[~sleeve], black)
    mesh(stage, path + "/Sleeve", triangles[sleeve], (.90, .85, .74))
    # Separate the end caps from the grip so a single hull cannot bridge the waist.
    regions = {
        "Foot": z.max(axis=1) <= -.03999,
        "Waist": (z.min(axis=1) >= -.04001) & (z.max(axis=1) <= .03501)
                 & (radius.max(axis=1) <= .03251),
        "Cap": z.min(axis=1) >= .03499,
    }
    for region, mask in regions.items():
        hull = mesh(stage, f"{path}/{region}", triangles[mask], black)
        hull.CreateVisibilityAttr("invisible")
        collision(hull.GetPrim(), material, convex=True)
    body = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    mass = UsdPhysics.MassAPI.Apply(body)
    kg = config["energyunit_mass"]
    mass.CreateMassAttr(kg)
    # SolidWorks mass properties after rotating Y-up to Z-up and centering the mesh.
    mass.CreateCenterOfMassAttr(vec([0., 0., .011539635]))
    inertia = np.array([.000987704, .000987714, .000353473])
    mass.CreateDiagonalInertiaAttr(vec(inertia * (kg / .30358694)))
    return body


class Scene:
    def __init__(self, stage, model, config, asset):
        self.stage, self.model, self.config = stage, model, config
        world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
        physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
        physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        physics.CreateGravityMagnitudeAttr(9.81)
        api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
        api.CreateEnableGPUDynamicsAttr(False)
        api.CreateBroadphaseTypeAttr("MBP")
        api.CreateSolverTypeAttr("TGS")
        api.CreateTimeStepsPerSecondAttr(config["physics_hz"])
        material = UsdShade.Material.Define(stage, "/World/GripMaterial")
        props = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        props.CreateStaticFrictionAttr(1.)
        props.CreateDynamicFrictionAttr(.9)
        props.CreateRestitutionAttr(0.)
        table_size = np.asarray(config["table_size"])
        for path, position, size, color in [
            ("/World/Ground", (0, 0, -.025), (4, 4, .05), (.18, .21, .25)),
            ("/World/Table", (0, 0, table_size[2] / 2), table_size, (.40, .31, .23))]:
            collision(box(stage, path, position, size, color).GetPrim(), material)
        triangles = stl(asset)
        self.units = {name: energy_unit(stage, triangles, config, material, name, pose)
                      for name, pose in unit_poses(config, triangles).items()}
        light = UsdLux.DomeLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(900.)
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.43, -1.55, 1.04), Gf.Vec3d(-.26, 0, .32), Gf.Vec3d(0, 0, 1)).GetInverse()
        camera.MakeMatrixXform().Set(view)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera.CreateFocalLengthAttr(25.)
        UsdGeom.Xform.Define(stage, ROOT)
        self.nodes, self.drives = {}, {}
        poses = model.frames(config["home"])
        base = np.eye(4)
        base[:3, 3] = config["base_position"]
        for name, element in model.links.items():
            shape = UsdGeom.Xform.Define(stage, f"{ROOT}/{name}")
            set_transform(shape, base @ poses[name])
            prim = shape.GetPrim()
            self.nodes[name] = prim
            UsdPhysics.RigidBodyAPI.Apply(prim)
            inertia = element.find("inertial")
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(float(inertia.find("mass").get("value")))
            mass.CreateCenterOfMassAttr(vec(origin(inertia)[:3, 3]))
            p = {k: float(v) for k, v in inertia.find("inertia").items()}
            tensor = np.array([[p["ixx"], p["ixy"], p["ixz"]], [p["ixy"], p["iyy"], p["iyz"]], [p["ixz"], p["iyz"], p["izz"]]])
            basis = origin(inertia)[:3, :3]
            values, axes = np.linalg.eigh(basis @ tensor @ basis.T)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            mass.CreateDiagonalInertiaAttr(vec(values))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(quat(axes)))
            body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body_api.CreateSolverPositionIterationCountAttr(32)
            body_api.CreateSolverVelocityIterationCountAttr(4)
            for i, visual in enumerate(element.findall("visual")):
                spec = visual.find("geometry/mesh")
                filename = spec.get("filename").replace("package://rm_description/", "../")
                triangles = stl(model.path.parent / filename) * vector(spec.get("scale", "1 1 1"))
                color = (.65, .71, .82) if name.startswith("link_gripper") else (.78, .82, .90)
                shape = mesh(stage, f"{prim.GetPath()}/Visual_{i}", triangles, color)
                set_transform(shape, origin(visual))
                # Separate the narrow fingertip from its wider carriage to preserve the jaw opening.
                groups = [triangles]
                if name.startswith("link_gripper"):
                    buckets = np.digitize(triangles.mean(axis=1)[:, 0], [-.025, 0.])
                    groups = [triangles[buckets == k] for k in range(3)]
                for k, group in enumerate(groups):
                    if not len(group):
                        continue
                    hull = mesh(stage, f"{prim.GetPath()}/Collision_{i}_{k}", group, color)
                    set_transform(hull, origin(visual))
                    hull.CreateVisibilityAttr("invisible")
                    collision(hull.GetPrim(), material, convex=True)
        anchor = UsdPhysics.FixedJoint.Define(stage, f"{ROOT}/Joints/anchor")
        anchor.CreateBody1Rel().SetTargets([self.nodes["base_link"].GetPath()])
        anchor.CreateLocalPos0Attr(vec(config["base_position"]))
        UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
        articulation = PhysxSchema.PhysxArticulationAPI.Apply(anchor.GetPrim())
        articulation.CreateEnabledSelfCollisionsAttr(True)
        articulation.CreateSolverPositionIterationCountAttr(32)
        articulation.CreateSolverVelocityIterationCountAttr(4)
        for name, element in model.joints.items():
            linear = name in FINGERS
            schema = UsdPhysics.PrismaticJoint if linear else UsdPhysics.RevoluteJoint
            joint = schema.Define(stage, f"{ROOT}/Joints/{name}")
            self.nodes[name] = joint.GetPrim()
            joint.CreateAxisAttr("Z")
            parent = self.nodes[element.find("parent").get("link")]
            child = self.nodes[element.find("child").get("link")]
            joint.CreateBody0Rel().SetTargets([parent.GetPath()])
            joint.CreateBody1Rel().SetTargets([child.GetPath()])
            frame = np.eye(4)
            if vector(element.find("axis").get("xyz"))[2] < 0:
                frame[:3, :3] = rotation([1, 0, 0], np.pi)
            first = origin(element) @ frame
            joint.CreateLocalPos0Attr(vec(first[:3, 3]))
            joint.CreateLocalRot0Attr(Gf.Quatf(quat(first[:3, :3])))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0))
            joint.CreateLocalRot1Attr(Gf.Quatf(quat(frame[:3, :3])))
            limit = element.find("limit")
            scale = 1. if linear else 180 / np.pi
            joint.CreateLowerLimitAttr(float(limit.get("lower")) * scale)
            joint.CreateUpperLimitAttr(float(limit.get("upper")) * scale)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if linear else "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(1800. if linear else 1200.)
            drive.CreateDampingAttr(25. if linear else 70.)
            drive.CreateMaxForceAttr(float(limit.get("effort")))
            drive.CreateTargetPositionAttr(0. if linear else config["home"][ARM.index(name)] * scale)
            drive.CreateTargetVelocityAttr(0.)
            self.drives[name] = drive
        # Enforce the URDF's opposing 1:1 finger linkage even under load.
        # PhysX uses a rotX instance for a single-DOF joint, including prismatic joints.
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(self.nodes[FINGERS[1]], "rotX")
        mimic.CreateReferenceJointRel().AddTarget(self.nodes[FINGERS[0]].GetPath())
        mimic.CreateGearingAttr(1.)
        # CAD carriage envelopes overlap while closing; jaw/object collisions remain enabled.
        UsdPhysics.FilteredPairsAPI.Apply(self.nodes["link_gripper_up"]).CreateFilteredPairsRel().AddTarget(self.nodes["link_gripper_down"].GetPath())

    def command(self, q, grip):
        for name, value in zip((*ARM, *FINGERS), (*np.rad2deg(q), grip, -grip)):
            self.drives[name].GetTargetPositionAttr().Set(float(value))

    def positions(self):
        result = []
        for name in (*ARM, *FINGERS):
            joint = UsdPhysics.Joint(self.nodes[name])
            body0 = transform(self.stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0]))
            body1 = transform(self.stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0]))
            r0 = np.asarray(Gf.Matrix3d().SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()))).T
            r1 = np.asarray(Gf.Matrix3d().SetRotate(Gf.Quatd(joint.GetLocalRot1Attr().Get()))).T
            first, second = body0[:3, :3] @ r0, body1[:3, :3] @ r1
            if name in FINGERS:
                delta = body1[:3, 3] - body0[:3, 3] - body0[:3, :3] @ np.asarray(joint.GetLocalPos0Attr().Get())
                result.append(float(first[:, 2] @ delta))
            else:
                relative = first.T @ second
                result.append(float(np.arctan2(relative[1, 0], relative[0, 0])))
        return np.asarray(result)

    def object_position(self):
        return transform(self.units["EnergyUnit"])[:3, 3]

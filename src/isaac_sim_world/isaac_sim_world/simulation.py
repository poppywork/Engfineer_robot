"""Entry point executed only by the Isaac Sim interpreter."""
import argparse
import json
from pathlib import Path
from queue import Empty
import time
import traceback

from .model import Model
from .transport import Exchange, serve, socket_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--experience", type=Path, required=True)
    parser.add_argument("--socket", default=socket_path())
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run pick/release once and exit with a checked result")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--export-stage", type=Path)
    args, kit_args = parser.parse_known_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "width": 960, "height": 640,
                         "renderer": "RaytracedLighting", "multi_gpu": False,
                         "limit_cpu_threads": 4, "create_new_stage": False,
                         "extra_args": kit_args}, experience=str(args.experience))
    exit_code = 0
    try:
        run(app, args)
    except BaseException:
        exit_code = 1
        traceback.print_exc()
    finally:
        app.close(wait_for_replicator=False, exit_code=exit_code)
    if exit_code:
        raise SystemExit(exit_code)


def run(app, args):
    import numpy as np
    import carb
    import omni.usd
    from omni.physx import get_physx_interface, get_physx_simulation_interface
    from omni.physx.bindings._physx import ContactEventType
    from pxr import PhysicsSchemaTools, PhysxSchema
    from .scene import Scene, transform
    from .demo import PickDemo

    config = json.loads(args.config.read_text())
    model = Model(args.urdf, config["tcp_offset"])
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    scene = Scene(stage, model, config, args.asset)
    camera = None
    if not args.headless or args.camera:
        from omni.kit.viewport.utility import get_active_viewport
        # Let Kit create the stage viewport before choosing the overview camera.
        app.update()
        viewport = get_active_viewport()
        if viewport:
            viewport.camera_path = "/World/Camera"
        if args.camera:
            from .rgbd import WristCamera
            camera = WristCamera(stage, model.path, viewport, args.headless)
    if args.export_stage:
        args.export_stage.parent.mkdir(parents=True, exist_ok=True)
        stage.GetRootLayer().Export(str(args.export_stage))
    unit_paths = {str(body.GetPath()): name for name, body in scene.units.items()}
    contact_pairs = {name: {} for name in scene.units}
    contacts = {name: set() for name in scene.units}

    def on_contacts(headers, data):
        for header in headers:
            actors = {str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1))}
            for path in actors.intersection(unit_paths):
                pairs = contact_pairs[unit_paths[path]]
                for actor in actors:
                    if actor.rsplit("/", 1)[-1] in ("link_gripper_up", "link_gripper_down"):
                        finger = actor.rsplit("/", 1)[-1]
                        pair = tuple(sorted((header.collider0, header.collider1)))
                        if header.type == ContactEventType.CONTACT_LOST:
                            pairs.pop(pair, None)
                        elif header.num_contact_data:
                            pairs[pair] = finger
                contacts[unit_paths[path]] = set(pairs.values())

    for body in scene.units.values():
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
    subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    physx = get_physx_interface()
    physx.start_simulation()
    dt = 1. / config["physics_hz"]
    q, grip = np.asarray(config["home"], dtype=float), 0.
    previous = np.r_[q, 0., 0.]
    exchange = Exchange(model, args.camera)
    demo, status, error, report = None, "idle", "", None
    start_demo = args.demo or args.smoke
    sim_time, frames = 0., 0
    deadline = time.monotonic() + 180 if args.smoke else float("inf")
    try:
        with serve(args.socket, exchange):
            print(f"Engineer world ready: {args.socket}", flush=True)
            while app.is_running():
                wall_start = time.monotonic()
                if wall_start > deadline:
                    raise TimeoutError("Physics smoke check exceeded 180 seconds")
                for _ in range(4):
                    actual = scene.positions()
                    if start_demo and sim_time > .6:
                        start_demo = False
                        demo = PickDemo(model, config, actual[:6], scene.object_position())
                        status, error = "running", ""
                    while not exchange.queue.empty():
                        try:
                            message = exchange.queue.get_nowait()
                        except Empty:
                            break
                        if message["op"] == "command" and demo is None:
                            q, grip = np.asarray(message["q"]), message.get("grip", grip)
                        elif message["op"] == "gripper" and demo is None:
                            # A finger command must not overwrite the arm target with its tracking error.
                            grip = message["grip"]
                        elif message["op"] == "demo" and demo is None:
                            start_demo = True
                        elif message["op"] == "stop":
                            demo, start_demo, status = None, False, "stopped"
                            q, grip = actual[:6].copy(), float(np.clip(actual[6], -.03, 0.))
                    if demo:
                        try:
                            q, grip = demo.step(dt, scene.object_position(), contacts["EnergyUnit"], actual)
                            if demo.result:
                                report, demo, status = demo.result, None, "passed"
                                print("PICK_RESULT " + json.dumps(report), flush=True)
                        except (ValueError, RuntimeError) as exc:
                            demo, status, error = None, "failed", str(exc)
                            q, grip = actual[:6].copy(), float(np.clip(actual[6], -.03, 0.))
                            if args.smoke:
                                raise
                            print(f"Pick demo failed: {error}", flush=True)
                    scene.command(q, grip)
                    physx.update_simulation(dt, sim_time)
                    physx.update_transformations(False, True, True, False)
                    sim_time += dt
                    position = scene.positions()
                    velocity = (position - previous) / dt
                    previous = position
                    units = {}
                    for name, body in scene.units.items():
                        pose = transform(body)
                        units[name] = {"position": pose[:3, 3].tolist(), "axis": pose[:3, 2].tolist(),
                                       "contacts": sorted(contacts[name])}
                    with exchange.lock:
                        exchange.state = {"ready": True, "time": sim_time, "q": position[:6].tolist(),
                                          "velocity": velocity[:6].tolist(), "grip": float(position[6]),
                                          "units": units, "object_position": units["EnergyUnit"]["position"],
                                          "contacts": units["EnergyUnit"]["contacts"],
                                          "demo": status, "error": error,
                                          "report": report}
                frames += 1
                if camera and not exchange.captures.empty():
                    # Freeze PhysX while Kit resolves both render outputs at this timestamp.
                    future = exchange.captures.get_nowait()
                    try:
                        future.set_result(camera.capture(app, sim_time, position))
                    except Exception as exc:
                        traceback.print_exc()
                        future.set_exception(exc)
                elif frames % (30 if args.headless else (3 if camera else 1)) == 0:
                    app.update()
                if report and args.smoke:
                    if args.report:
                        args.report.parent.mkdir(parents=True, exist_ok=True)
                        args.report.write_text(json.dumps(report, indent=2) + "\n")
                    break
                if not args.smoke:
                    time.sleep(max(0., 4 * dt - (time.monotonic() - wall_start)))
    finally:
        physx.reset_simulation()
        subscription = None


if __name__ == "__main__":
    main()

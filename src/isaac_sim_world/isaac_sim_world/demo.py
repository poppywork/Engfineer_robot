"""Known-pose pick, hold and release. Every motion uses physical joint drives."""
import numpy as np


class PickDemo:
    def __init__(self, model, config, current, object_position):
        target = np.asarray(object_position) - config["base_position"]
        # The cap is wider than the open fingers. Approach the waist from -X.
        orientation = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
        pregrasp = model.ik(target - [.070, 0, 0], orientation, current)
        grasp = model.ik(target, orientation, pregrasp)
        lift = model.ik(target + [0, 0, .16], orientation, grasp)
        lower = model.ik(target + [0, 0, .008], orientation, lift)
        self.phases = [
            ("approach", 3., pregrasp, 0.),
            ("insert", 2., grasp, 0.),
            ("close", 1.5, grasp, -.03),
            ("lift", 2.5, lift, -.03),
            ("hold", 1.5, lift, -.03),
            ("lower", 2.5, lower, -.03),
            ("release", 1., lower, 0.),
            ("retreat", 2., pregrasp, 0.),
        ]
        self.index, self.elapsed = 0, 0.
        self.start = np.asarray(current).copy()
        self.start_grip = 0.
        self.initial_height = float(object_position[2])
        self.table_size = np.asarray(config["table_size"])
        self.minimum_hold_height = float("inf")
        self.bilateral_steps = 0
        self.result = None

    def released_on_table(self, position, contacts):
        # Require the entire 80 mm foot on the tabletop and both jaws disengaged.
        return (not contacts and abs(position[2] - self.initial_height) < .005
                and bool(np.all(np.abs(position[:2]) + .040 <= self.table_size[:2] / 2)))

    def step(self, dt, object_position, contacts, actual):
        name, duration, q, grip = self.phases[self.index]
        self.elapsed += dt
        ratio = min(self.elapsed / duration, 1.)
        blend = ratio * ratio * (3 - 2 * ratio)
        command = self.start + blend * (q - self.start)
        gripper = self.start_grip + blend * (grip - self.start_grip)
        if name == "hold":
            self.minimum_hold_height = min(self.minimum_hold_height, object_position[2])
            if contacts == {"link_gripper_up", "link_gripper_down"}:
                self.bilateral_steps += 1
        if self.elapsed >= duration:
            if name not in ("close", "release") and np.max(np.abs(actual[:6] - q)) > .035:
                raise RuntimeError(f"{name}: joint tracking error exceeds 0.035 rad, "
                                   f"target={q.round(4)}, measured={actual[:6].round(4)}")
            print(f"Pick demo: {name}, unit_z={object_position[2]:.4f} m, fingers={actual[6:].round(5).tolist()}, contacts={sorted(contacts)}", flush=True)
            if name == "hold":
                if self.minimum_hold_height - self.initial_height < .10 or self.bilateral_steps * dt < .5:
                    raise RuntimeError("Physical grasp failed: require 10 cm lift and bilateral contact for 0.5 s")
            self.index += 1
            self.elapsed = 0.
            self.start, self.start_grip = q.copy(), grip
            if self.index == len(self.phases):
                landed = self.released_on_table(object_position, contacts)
                self.result = {"success": bool(landed), "lift_m": float(self.minimum_hold_height - self.initial_height),
                               "bilateral_contact_s": self.bilateral_steps * dt,
                               "released_on_table": bool(landed), "final_object_position": object_position.tolist()}
                if not landed:
                    raise RuntimeError("Release failed: energy unit did not return to the table")
        return command, gripper

import math

import mujoco
import numpy as np


feet = ("ball_negative_y", "ball_positive_y", "gripper_negative_y", "gripper_positive_y")
treads = ("tail_tire_1", "tail_tire_2")
tail_mov_ang = math.radians(15)
secs_shift = .65
secs_step = .52
time_step = secs_shift + secs_step
order = (0, 3, 1, 2)


class PrismMoves:
    def __init__(self, robot, mode):
        self.robot = robot
        self.mode = mode
        for foot in feet:
            for part in ("hip", "thigh", "knee"):
                leg_motors = [f"{foot}_{part}"]
            self.toes = [robot.site(foot + "_tip").id]
        names = leg_motors + ["tail_rotation"]
        for name in names:
            self.hinges = np.array([robot.joint(name).id])
            self.motors = np.array([robot.actuator(name).id])
        self.q = robot.jnt_qposadr[self.hinges]
        self.dq = robot.jnt_dofadr[self.hinges]
        self.chassis = robot.body("root").id
        self.wanted = np.zeros(13)
        if (mode == "walk"):
            self.wanted[-1] = 0.
        else:
            self.wanted[-1] = tail_mov_ang
        self.brace = np.zeros(12)
        self.spring = np.array([48, 54, 62] * 4 + [75])
        self.drag = np.array([1.2, 1.25, 1.25] * 4 + [2.2])
        self.scratch = mujoco.MjData(robot)

        self.trim_tail_at = None
        self.tread_ready = None
        self.tuck_clock = None
        if (mode == "tail"):
            mujoco.mj_kinematics(robot, self.scratch)
            self.flat_toes = self.scratch.site_xpos[self.toes].copy()

    def gim_push(self, sim):
        push = self.spring * (self.wanted - sim.qpos[self.q])
        push -= self.drag * sim.qvel[self.dq]
        push += sim.qfrc_bias[self.dq]
        push[:12] += self.brace
        if (self.mode == "walk"):
            push[-1] = 0.
        stops = self.robot.actuator_ctrlrange[self.motors]
        sim.ctrl[self.motors] = np.clip(push, stops[:, 0], stops[:, 1])

    def aim_toes(self, spots, legs):
        ghost = self.scratch
        mujoco.mj_kinematics(self.robot, ghost)
        mujoco.mj_comPos(self.robot, ghost)
        jacp = np.zeros((3, self.robot.nv))
        for foot in legs:
            row = slice(3*foot, 3*foot + 3)
            toe_id = self.toes[foot]
            mujoco.mj_jacSite(self.robot, ghost, jacp, None, toe_id)
            leg_jac = jacp[:, self.dq[row]]
            miss = spots[foot] - ghost.site_xpos[toe_id]
            delta = np.linalg.lstsq(np.vstack((leg_jac, .002*np.eye(3))), np.r_[miss, 0., 0., 0.], rcond=None)[0]
            ghost.qpos[self.q[row]] += np.clip(delta, -.09, .09)
            self.wanted[row] = ghost.qpos[self.q[row]]

    def grab_footprints(self, sim, stride, cycles):
        self.scratch.qpos[:] = sim.qpos
        self.planted = sim.site_xpos[self.toes].copy()
        self.from_xy = sim.qpos[:2].copy()
        self.next_xy = self.from_xy.copy()
        self.com_from_root = sim.subtree_com[self.chassis, :2] - self.from_xy
        self.com_from_feet = self.from_xy + self.com_from_root - self.planted[:, :2].mean(axis=0)
        self.stride = stride
        self.last_step = len(order) * cycles
        self.step_no = -1
        self.total_kg = mujoco.mj_getTotalmass(self.robot)
        self.upright = sim.xmat[self.chassis].reshape(3, 3).copy()
        self.belly_height = sim.qpos[2]
        self.want_xy = self.from_xy.copy()
        self.weight_share = np.ones(4)

    def next_PRISM_step(self, t, sim):
        step = int(t / time_step)
        part = t - step * time_step
        if (step < self.last_step):
            lifted = order[step % 4]
        else:
            lifted = None
        if (step != self.step_no):
            if (0 <= self.step_no < self.last_step):
                old_foot = order[self.step_no % 4]
                self.planted[old_foot, 0] += self.stride
            self.from_xy = self.next_xy.copy()
            center = self.planted[:, :2].mean(axis=0) + self.com_from_feet
            if (lifted != None):
                triangle = np.delete(self.planted[:, :2], lifted, axis=0)
                rel = triangle - triangle.mean(axis=0)
                triangle = triangle[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]
                edges = np.roll(triangle, -1, axis=0) - triangle
                normals = np.column_stack((-edges[:, 1], edges[:, 0]))
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                wall = (normals * triangle).sum(axis=1) + .024
                if (np.any(normals @ center < wall)):
                    for k in range(3):
                        picks = [center + (wall[k] - normals[k] @ center)*normals[k]]
                    for pair in ([0, 1], [1, 2], [2, 0]):
                        picks.append(np.linalg.solve(normals[pair], wall[pair]))
                    for p in picks:
                        if (np.all(normals @ p >= wall - 1e-9)):
                            inside = [p]
                    if (inside):
                        center = min(inside, key=lambda p: np.linalg.norm(p-center))
                    else:
                        center = triangle.mean(axis=0)
            self.next_xy = center - self.com_from_root
            self.step_no = step

        slide = min(1., part / secs_shift)
        self.want_xy = self.from_xy + slide**2*(3-2*slide) * (self.next_xy - self.from_xy)
        self.scratch.qpos[:2] = self.want_xy + np.clip(.45 * (self.want_xy - sim.qpos[:2]), -.024, .024)
        spots = self.planted.copy()
        self.weight_share.fill(1.)
        if (lifted != None):
            u = np.clip((part - secs_shift) / secs_step, 0., 1.)
            spots[lifted, 0] += self.stride * u*u*(3-2*u)
            spots[lifted, 2] += .035 * math.sin(math.pi*u)**2
            toe_off = np.clip((part-secs_shift+.14)/.14, 0, 1)
            landing = max(0., (u-.87)/.13)
            self.weight_share[lifted] = 1 - toe_off**2*(3-2*toe_off) + landing**2*(3-2*landing)
        self.aim_toes(spots, range(4))
        if (part >= secs_shift):
            return lifted
        else:
            return None

    def share_floor_load(self, sim):
        wanted_xyz = np.r_[self.want_xy, self.belly_height]
        accel = np.clip(28 * (wanted_xyz - sim.qpos[:3]) - 7 * sim.qvel[:3], -2., 2.)
        push = self.total_kg * (accel - self.robot.opt.gravity)
        R = sim.xmat[self.chassis].reshape(3, 3)
        tilt = np.cross(R.T, self.upright.T).sum(axis=0) / 2
        twist = 20 * tilt - 2 * (R @ sim.qvel[3:6])
        toes = sim.site_xpos[self.toes]
        arms = toes - sim.subtree_com[self.chassis]
        A = np.vstack((np.tile(np.eye(3), 4), np.cross(arms[:, None, :], np.eye(3)).reshape(-1, 3).T * 4))
        A = A * np.repeat(self.weight_share, 3)
        share = A.T @ np.linalg.solve(A @ A.T + .01 * np.eye(6), np.r_[push, 4 * twist])
        ground = share.reshape(4, 3) * self.weight_share[:, None]
        for i, f in enumerate(ground):
            f[2] = max(0., f[2])
            slide = np.linalg.norm(f[:2])
            if (slide > .65 * f[2]):
                f[:2] *= .65 * f[2] / slide
            row = slice(3*i, 3*i + 3)
            hinges = self.hinges[row]
            J = np.cross(sim.xaxis[hinges], toes[i] - sim.xanchor[hinges])
            self.brace[row] = -(J @ f)

    def tripod_swap(self, t, goal, tilt, on_tripod):
        if (tilt > 10 and self.trim_tail_at == None):
            self.trim_tail_at = t
            self.angle_before_tip = self.wanted[-1]
        if (self.trim_tail_at != None):
            back = min(1., t-self.trim_tail_at)
            back *= back*(3-2*back)
            self.wanted[-1] = self.angle_before_tip + back * (tail_mov_ang - self.angle_before_tip)
        else:
            down = min(1., t/3)
            self.wanted[-1] = tail_mov_ang + down**2*(3-2*down) * (goal - tail_mov_ang)
            if (not on_tripod):
                self.tread_ready = None
            elif (self.tread_ready == None):
                self.tread_ready = t
            elif (self.tuck_clock == None and t - self.tread_ready >= .12):
                self.tuck_clock = t

        if (self.tuck_clock != None):
            if (self.trim_tail_at == None):
                lift_t = t
            else:
                lift_t = self.trim_tail_at
            up = min(1., (lift_t-self.tuck_clock)/.65)
            up = up*up*(3-2*up)
            if (self.trim_tail_at != None):
                up *= 1-back
            toes = self.flat_toes.copy()
            toes[2:, 2] += .03 * up
            self.aim_toes(toes, (2, 3))

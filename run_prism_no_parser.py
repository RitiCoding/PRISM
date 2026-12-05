from contextlib import nullcontext
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from prism_moves import feet, treads, mov_time, PrismMoves


cycles = 2
leg_dist = .04 
tail_deg = -11.
tail_torque = 11.
leg_torque = None

zip = Path(__file__).resolve().parent / "models" / "prism_dynamics.zip"
held = 2.


def load(robot, sim, floor, slots):
    load = np.zeros(7)
    force = np.zeros(6)
    for i in range(sim.ncon):
        a, b = sim.contact[i].geom
        if (a == floor or b == floor):
            if (a == floor):
                part = a
            else:
                part = b
            mujoco.mj_contactForce(robot, sim, i, force)
            load[slots.get(part, 6)] += force[0]
    return load


def mesh(robot, sim, geom):
    mesh = robot.geom_dataid[geom]
    start = robot.mesh_vertadr[mesh]
    vert = robot.mesh_vert[start:start + robot.mesh_vertnum[mesh]]
    return (vert @ sim.geom_xmat[geom, 6:] + sim.geom_xpos[geom, 2]).min()


def run_trial(robot, sim, move, window=None):
    names = (*feet, *treads)
    feet_and_treads = [robot.geom(name).id for name in names]
    slots = {geom: i for i, geom in enumerate(feet_and_treads)}
    floor = robot.geom("floor").id
    dt = robot.opt.timestep

    sim.qpos[move.q[-1]] = move.wanted[-1]
    mujoco.mj_forward(robot, sim)
    sim.qpos[2] = .002 - min(sim.site_xpos[move.toes, 2])
    mujoco.mj_forward(robot, sim)

    settle_steps = round(1.5 / dt)
    duration = {"walk": 4 * cycles * mov_time + 1.1, "tail": 5.5, "stand": 1.}[move.mode]
    plan_every = round(.02 / dt)
    push_every = round(.004 / dt)

    start_x = None
    lost_treads_at = None
    tilt_peak = dip = tail_peak = 0.

    for step in range(settle_steps + round(duration / dt)):
        if (window != None and window != window.is_running()):
            break

        clock = time.monotonic()
        t = step * dt - 1.5
        with window.lock() if window is not None else nullcontext():
            if (t >= 0 and step % plan_every == 0):
                load = load(robot, sim, floor, slots)
                if (move.mode == "walk"):
                    if (start_x is None):
                        move.grab_footprints(sim, leg_dist, cycles)
                        start_x = sim.qpos[0]
                    move.next_PRISM_step(t, sim)
                elif (move.mode == "tail"):
                    base_ok = min(load[:2]) > held and sum(load[4:6]) > held and load[6] < held
                    ready = base_ok and max(load[2:4]) < held and np.linalg.norm(sim.qvel[:3]) < .05
                    if (base_ok):
                        lost_treads_at = None
                    elif (move.tuck_clock != None and move.trim_tail_at == None):
                        if (lost_treads_at == None):
                            lost_treads_at = t
                        elif (t - lost_treads_at > .16):
                            move.trim_tail_at = t
                            move.angle_before_tip = move.wanted[-1]
                    upright = sim.xmat[move.chassis, 8]
                    tilt = math.degrees(math.acos(np.clip(upright, -1., 1.)))
                    move.tripod_swap(t, math.radians(tail_deg), tilt, ready)

            if (move.mode == "walk" and start_x != None and step % push_every == 0):
                move.share_load(sim)

            move.gim_push(sim)
            mujoco.mj_step(robot, sim)

            if (step % check_every == 0):
                upright = sim.xmat[move.chassis, 8]
                tilt_peak = max(tilt_peak, math.degrees(math.acos(np.clip(upright, -1., 1.))))
                tail_peak = max(tail_peak, abs(sim.actuator_force[move.motors[-1]]))
                near_floor = (robot.geom_dataid >= 0) & (sim.geom_xpos[:, 2] < robot.geom_rbound)
                for geom in np.flatnonzero(near_floor):
                    dip = max(dip, -mesh(robot, sim, geom))
                    break

        if window is not None:
            if step % 8 == 0:
                window.sync()
            time.sleep(max(0., dt - (time.monotonic() - clock)))


def main():
    while True:
        try:
            trial = input("Sim: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("KeyboardInterrupt Error") from None
        break

    
    move = PrismMoves(robot, trial)
    if (trial == "stand"):
        leg_cap = 5
    else:
        leg_cap = 11
    robot.actuator_ctrlrange[move.motors[:-1]] = [-leg_cap, leg_cap]
    robot.actuator_ctrlrange[move.motors[-1]] = [-tail_torque, tail_torque]
    sim = mujoco.MjData(robot)
    run_trial(robot, sim, move)


if __name__ == "__main__":
    main()

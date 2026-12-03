"""Whether the robot can actually take a task's key object: RoboTwin's expert (its own grasp poses and motion
planner) grasps it and lifts it. A scene whose key object no arm can take tests the arm, not perception.

It moves the scene, so it runs last on an episode (seed validation builds every seed anew).
"""

from __future__ import annotations

LIFT_M = 0.05


def expert_lift(world, actor, lift: float = LIFT_M) -> tuple[bool, str]:
    """Try the arm on the object's side first, then the other: (True, arm) when a grasp and lift worked."""
    from robotwin.envs.utils.action import ArmTag

    env = world.env
    entity = getattr(actor, "actor", actor)
    x = float(entity.get_pose().p[0])
    tried = []
    for arm in (("left", "right") if x < 0 else ("right", "left")):
        z0 = float(entity.get_pose().p[2])
        env.plan_success = True
        with world.scene_lock:
            try:
                env.move(env.grasp_actor(actor, arm_tag=ArmTag(arm), pre_grasp_dis=0.1))
                if env.plan_success:
                    env.move(env.move_by_displacement(arm_tag=ArmTag(arm), z=lift))
            except AssertionError:          # no grasp pose of the object suits this arm
                env.plan_success = False
        risen = float(entity.get_pose().p[2]) - z0
        if env.plan_success and risen > 0.6 * lift:
            return True, arm
        tried.append(f"{arm}: {'no plan' if not env.plan_success else f'rose {risen * 100:.1f} cm'}")
        if abs(float(entity.get_pose().p[2]) - z0) > 0.01:
            break                                   # the first try moved it: the second would judge a new scene
    return False, "; ".join(tried)

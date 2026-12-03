"""Test solution of in_drawer_pick: the described battery teleported from the open drawer onto the plate."""

#: the head camera sees part of a battery on about half the seeds (they sit 11 cm behind the drawer front, the
#: gripper needs them near the centre line); the seed search rejects those, every dev seed passes the check
PASSIVE_MIN = 1


def solve(world):
    from dapm_bench.tasks._cabinet import settle_on

    env = world.env
    p = env.xyz(env.plate)
    settle_on(env, env.target, p[:2], env.box(env.plate)["min"][2] + 0.012)

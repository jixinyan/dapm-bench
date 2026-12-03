# Scripted check (no model calls): are pictures and measurements fresh when the agent makes no motion between
# them? The world moves on in real time (turntable_pick: the turntable turns). Two reads 5 s apart in one cell,
# then one more in the next cell, without any action in between.
# %%
import time
import numpy as np

a, s1 = robot.image("head"), robot.state().step
m1 = robot.measure("cube")
time.sleep(5.0)
b, s2 = robot.image("head"), robot.state().step
m2 = robot.measure("cube")
changed = int((np.abs(a.astype(int) - b.astype(int)).max(axis=-1) > 30).sum())
print(f"FRESH-CHECK same cell: steps {s1} -> {s2}, pixels changed {changed}")
print("FRESH-CHECK m1", m1.center_xyz, "m2", m2.center_xyz)
# %%
c, s3 = robot.image("head"), robot.state().step
m3 = robot.measure("cube")
changed = int((np.abs(b.astype(int) - c.astype(int)).max(axis=-1) > 30).sum())
print(f"FRESH-CHECK next cell: steps {s2} -> {s3}, pixels changed {changed}")
print("FRESH-CHECK m3", m3.center_xyz)

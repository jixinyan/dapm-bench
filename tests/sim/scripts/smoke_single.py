# Cells of the smoke episodes (HexaShell's script gateway runs one per turn, then finishes): look, move, look.
# %%
print(robot.state())
robot.look("head")
# %%
robot.goto("left", by=(0.0, 0.0, 0.03))
print(robot.state())
# %%
robot.look(["head", "left_wrist"])

# Real time

This benchmark runs in real time. The world keeps moving while you think, write code or wait for a reply:
every second you spend, the simulation advances one second. Objects can move by themselves (a turntable
turns, a ball rolls, things slide), and what you saw a few seconds ago may no longer be where it was.

- Motions still take the time they need; a picture shows the world at the moment it was taken (rendering
  itself costs no simulated time).
- The episode has a time limit (the task card gives it as a step budget: one step is 0.2 s of simulated
  time). It counts simulated time, not your commands, so long pauses spend it too.
- Prefer code that looks, decides and acts in one cell over many short replies: a reply costs seconds.
- For anything that moves, measure it at least twice, estimate its motion from the time between the two
  measurements (`robot.state()` reports the step, i.e. the simulated time), and aim where it will be.

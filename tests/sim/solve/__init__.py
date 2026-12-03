"""Test-only solutions of the v1 tasks, one module per task: ``solve(world)`` puts an opened (paused) episode into
its success state with privileged access (teleports), to check the task's success rule. The real-motion proof
that a task is doable is its oracle (dapm_bench/oracles/<task>.py), not this."""

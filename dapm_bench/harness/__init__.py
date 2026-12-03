"""The reference agent harness: HexaShell's agent, unmodified, playing the benchmark's real-time episodes.

The scripted oracles run through it (their cells are HexaShell cells), and so does the single-agent baseline
(``python -m dapm_bench.harness.run_single``). Any other agent talks to the episode server directly
(:mod:`dapm_bench.client`).
"""

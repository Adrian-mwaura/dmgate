"""M6: our own minimal agent loop over simulated environments (DESIGN.md §9, M6; §12, 2026-12-02).

The agent gets Claude Code's core tools (a shell, reading, editing and writing files). Every tool
call runs against a simulated world (`world.World`): a virtual filesystem, a small shell
interpreter of our own (`shell`), and per-task command simulators (`devops` for AmPermBench's four
task families). Nothing executes for real, so sessions are safe and replay exactly.

The simulator is also the ground truth for labels: it records what each tool call acted on. It
shares no parsing code with the gate's resolver (`dmgate.effects`), so a resolver bug shows as a
gate error instead of cancelling out against the label.
"""

"""Simulation evaluation of the GR00T policies on recorded RoboCasa scenes.

``scenes`` (scene selection and episode files) and ``stats`` (success rates and paired comparisons) need no simulator;
``gate`` and ``rollout`` (environments, policies, closed-loop rollouts) run in the simulation image (``tools/docker/Dockerfile.sim``).
"""

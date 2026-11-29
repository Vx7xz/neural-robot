"""neural-robot: an LLM "teacher" that designs reward functions for robot RL.

Phase 1 runs on a small CPU simulator (Gymnasium + Stable-Baselines3) so the
whole loop can be built and tested without a GPU. Isaac Lab plugs in later
behind the same interfaces (see ``trainer.py``).
"""

__version__ = "0.1.0"

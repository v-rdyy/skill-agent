"""Task sets and their splits.

To add a task set, write one module in this folder that defines NAME, final(), pool()
and optionally notes about its limits. See medcalcbench.py.

final() returns the final test tasks. pool() returns tasks from separate training data,
which splits.py divides into "train" and "dev". It must never return final test tasks.
"""

from skillagent.tasks.base import SPLITS, Task, load_split, task_sets

__all__ = ["SPLITS", "Task", "load_split", "task_sets"]

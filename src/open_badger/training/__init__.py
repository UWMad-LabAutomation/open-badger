"""Training: datasets of a job, the optimization loop, checkpointing, run manifests and sweeps.

``run`` drives a job end to end (``scripts/train.py``); ``datasets`` builds its train and held-out sets;
``loop`` holds the model, optimizer, schedule, data loader, training loop and evaluation; ``checkpointing``
the rolling checkpoints and best snapshots; ``manifest`` the record of a run; ``sweeps`` sequential experiment
plans; ``audit`` parameter and optimizer reports.
"""

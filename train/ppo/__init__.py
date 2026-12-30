"""Policy-gradient (PPO) self-play training, without search: ``python -m train.ppo``.

- ``config``: ``PPOConfig``, a ``TrainingConfig`` JSON file's ``"ppo"`` section
- ``vec_env``: thousands of games stepped in parallel by worker processes
- ``learner``: rollouts, advantages, and the update
- ``match``: raw-policy matches between two models, for evaluation
- ``distill``: training a new network to copy a strong one, for a run to start from
- ``__main__``: the training loop, checkpoints, and resuming

The design and its evidence are in ``1889/v3-design.md``; ``train/PIPELINE.md``
("PPO") lists what differs from textbook PPO. Only 1889's packed layout is
supported; what is specific to 1889 is in ``games/g1889_ppo.py``.
"""

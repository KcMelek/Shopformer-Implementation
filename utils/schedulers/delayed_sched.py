"""
utils/schedulers/delayed_sched.py
==================================
`DelayedCosineAnnealingLR`: keeps the learning rate constant for
`delay_epochs`, then anneals it with a cosine schedule over the remaining
`cosine_annealing_epochs`. Referenced (via `from utils.schedulers.delayed_sched
import *`) by `models_graph/gcae/gcae_training.py::init_scheduler`, and made
available as a `--ae_sched cosine_delayed` / `--sched cosine_delayed` option.
"""

import math
from torch.optim.lr_scheduler import _LRScheduler


class DelayedCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, delay_epochs, cosine_annealing_epochs, eta_min=0, last_epoch=-1):
        self.delay_epochs = delay_epochs
        self.cosine_annealing_epochs = max(cosine_annealing_epochs, 1)
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.delay_epochs:
            return list(self.base_lrs)

        t = self.last_epoch - self.delay_epochs
        return [
            self.eta_min + (base_lr - self.eta_min) *
            (1 + math.cos(math.pi * t / self.cosine_annealing_epochs)) / 2
            for base_lr in self.base_lrs
        ]

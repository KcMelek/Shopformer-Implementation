"""
utils/train_utils_final.py
===========================
Small set of generic training helpers used by the (provided) GCAE stage-1
trainer, `models_graph/gcae/gcae_training.py`:

    from utils.train_utils_final import calc_reg_loss

Only `calc_reg_loss` is imported there, so that's all this module needs to
provide, but a couple of related helpers are included since they are the
natural companions of a "training_final" utility module and keep
`main_gcae.py` compact.
"""

import torch


def calc_reg_loss(model, reg_type='l2', avg=True, exclude_bias=True):
    """
    Simple weight-decay-style regularization term, added on top of the
    reconstruction loss during GCAE (stage 1) training:

        loss = reco_loss + 1e-3 * args.alpha * calc_reg_loss(model)

    (see models_graph/gcae/gcae_training.py::Trainer.train)
    """
    reg_loss = None
    if exclude_bias:
        parameters = [p for name, p in model.named_parameters() if 'bias' not in name and p.requires_grad]
    else:
        parameters = [p for p in model.parameters() if p.requires_grad]

    num_params = max(len(parameters), 1)

    if reg_type.lower() == 'l2':
        for param in parameters:
            term = 0.5 * torch.sum(param ** 2)
            reg_loss = term if reg_loss is None else reg_loss + term
    elif reg_type.lower() == 'l1':
        for param in parameters:
            term = torch.sum(torch.abs(param))
            reg_loss = term if reg_loss is None else reg_loss + term
    else:
        raise ValueError(f"Unknown reg_type: {reg_type}")

    if reg_loss is None:
        # No parameters matched (e.g. empty model) -> return a 0 that still
        # participates correctly in autograd graphs built from `model`.
        device = next(model.parameters()).device
        return torch.zeros(1, device=device).sum()

    if avg:
        reg_loss = reg_loss / num_params
    return reg_loss


def count_parameters(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

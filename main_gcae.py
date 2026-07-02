"""
main_gcae.py
============
Stage 1 of Shopformer training (Sec. 3.1 / Fig. 3, "Stage 1" box): train a
Graph Convolutional Autoencoder (GCAE) to reconstruct raw pose sequences.
Once trained, only its encoder is kept (see `models_graph/gcae/gcae.py::Encoder_T`)
and reused as the frozen tokenizer for stage 2 (`main_to.py`).

This script was the missing piece connecting the fully-implemented
`models_graph/gcae/gcae.py` (the GCAE model) and
`models_graph/gcae/gcae_training.py` (its `Trainer`) to the rest of the
pipeline; both were provided in the repository but nothing invoked them.

Usage
-----
    python3 main_gcae.py --dataset Poselift \
        --pose_path_train DATA/Poselift/pose/train \
        --pose_path_test DATA/Poselift/pose/test \
        --mask_root DATA/Poselift/gt/test_frame_mask \
        --seg_len 24 --seg_stride 12 --num_kp 18 \
        --ae_epoch 20 --ae_lr 1e-3 --h_d 8 --conv_oper sagc \
        --encoder_path ./checkpoints/gcae/checkpoint_best.pth.tar

The resulting checkpoint's directory is what you then pass to
`main_to.py --encoder_path .../checkpoint_best.pth.tar` for stage 2.
"""

import os
import random

import numpy as np
import torch
import torch.nn as nn

from args import init_parser, init_sub_args, create_exp_dirs
from dataset import get_dataset_and_loader
from data_utils import trans_list
from models_graph.gcae.gcae import GCAE
from models_graph.gcae.gcae_training import Trainer, init_optimizer, init_scheduler
from utils.train_utils_token import dump_args, init_model_params


def main():
    print('Start GCAE (stage 1) training...')
    parser = init_parser()
    args = parser.parse_args()

    if args.seed == 999:
        args.seed = torch.initial_seed()
        np.random.seed(0)
    else:
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(args.seed)
        np.random.seed(0)

    args, model_args = init_sub_args(args)
    args.ckpt_dir = create_exp_dirs(args.exp_dir, dirmap=args.dataset + '_gcae')

    # The GCAE is trained unsupervised, purely on the (normal-behavior-only)
    # training split; augmentation via the affine pose transforms in
    # data_utils.trans_list is applied identically to how stage 2 uses them.
    dataset, loader = get_dataset_and_loader(args, trans_list=trans_list, only_test=False)

    model = GCAE(**init_model_params(args))
    model.to(args.device)

    # gcae_training.Trainer.adjust_lr() falls back to the generic
    # `args.lr` / `args.lr_decay` attributes whenever no scheduler object is
    # used (i.e. --ae_sched exp_decay, the default); alias them here so that
    # path works without requiring every caller to duplicate --ae_lr as --lr.
    args.lr = args.ae_lr
    args.lr_decay = args.ae_lr_decay

    loss_fn = nn.MSELoss()

    optimizer_f = init_optimizer(args.ae_optimizer, lr=args.ae_lr, weight_decay=args.ae_weight_decay)
    scheduler_f = init_scheduler(args.ae_sched, lr=args.ae_lr, epochs=args.ae_epoch)

    trainer = Trainer(args, model, loss_fn, loader['train'], loader['test'],
                       optimizer_f=optimizer_f, scheduler_f=scheduler_f)

    encoder_dir = os.path.dirname(args.encoder_path) or '.'
    os.makedirs(encoder_dir, exist_ok=True)
    trainer.args.ckpt_dir = encoder_dir  # gcae_training.Trainer writes checkpoints under args.ckpt_dir

    checkpoint_filename = os.path.basename(args.encoder_path)
    dump_args(args, path=os.path.join(encoder_dir, 'gcae_arguments.yaml'))

    trainer.train(checkpoint_filename=checkpoint_filename, args=args, num_epochs=args.ae_epoch)

    # `Trainer.save_checkpoint` only writes `checkpoint_best.pth.tar` when
    # `is_best=True` is passed explicitly (never done inside `train()` as
    # provided) -- so mirror the *last* epoch checkpoint onto the exact path
    # requested via --encoder_path, which is what main_to.py expects to load.
    last_ckpt = os.path.join(trainer.args.ckpt_dir, checkpoint_filename)
    if os.path.abspath(last_ckpt) != os.path.abspath(args.encoder_path):
        import shutil
        shutil.copy(last_ckpt, args.encoder_path)

    print(f"GCAE tokenizer checkpoint saved to: {args.encoder_path}")


if __name__ == '__main__':
    main()

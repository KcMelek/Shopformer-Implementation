"""
args.py
=======
Command line argument parsing for Shopformer.

This file was missing from the public release of the repository, but is
imported by ``main_to.py`` (``from args import create_exp_dirs`` and
``from args import init_parser, init_sub_args``) and, indirectly, by
``main_gcae.py``. The design below follows the exact usage pattern found in
``main_to.py``:

* Every CLI flag that is meant to configure the *transformer* / *tokenizer*
  stage is exposed twice:
    - once on the "flat" ``args`` namespace (e.g. ``args.token_config``,
      ``args.dropout``), because some parts of ``main_to.py`` read directly
      from ``args`` (see the eval branch, which checks ``args.token_config``,
      ``args.mask_root`` etc.)
    - once on a ``model_args`` sub-namespace produced by ``init_sub_args``,
      which strips the ``model_`` prefix from any flag that has it
      (e.g. ``--model_num_heads`` -> ``model_args.num_heads``). This mirrors
      how ``main_to.py`` builds the ``TransformerPredictor`` using
      ``model_args.num_heads`` / ``model_args.latent_dim`` /
      ``model_args.num_layers`` while still reading ``args.dropout`` for the
      dropout probability.

Nothing here is subtle; it is deliberately a thin, well documented
convenience layer so the rest of the codebase (which *was* provided) works
unmodified.
"""

import argparse
import os
import copy
import torch


def init_parser(default_dataset='Poselift'):
    parser = argparse.ArgumentParser(description='Shopformer: pose-based shoplifting detection')

    # ------------------------------------------------------------------ #
    # General / experiment bookkeeping
    # ------------------------------------------------------------------ #
    parser.add_argument('--dataset', type=str, default=default_dataset,
                         help="Dataset name, e.g. 'Poselift'")
    parser.add_argument('--exp_dir', type=str, default='./exp_dir',
                         help='Root directory under which experiment/checkpoint '
                              'sub-directories are created')
    parser.add_argument('--seed', type=int, default=999,
                         help='Random seed. 999 means "use a random seed" '
                              '(kept for parity with main_to.py logic)')
    parser.add_argument('--device', type=str,
                         default='cuda:0' if torch.cuda.is_available() else 'cpu',
                         help='Torch device string')

    # ------------------------------------------------------------------ #
    # Data / pose-segment configuration
    # ------------------------------------------------------------------ #
    parser.add_argument('--pose_path_train', type=str, default='DATA/Poselift/pose/train',
                         help='Directory containing training pose JSON files')
    parser.add_argument('--pose_path_test', type=str, default='DATA/Poselift/pose/test',
                         help='Directory containing test pose JSON files')
    parser.add_argument('--mask_root', type=str, default='DATA/Poselift/gt/test_frame_mask',
                         help='Directory with per-clip frame-level ground-truth .npy masks '
                              '(only needed for the test split)')
    parser.add_argument('--seg_len', type=int, default=24, help='Number of frames per pose segment')
    parser.add_argument('--seg_stride', type=int, default=12, help='Stride (in frames) between segments')
    parser.add_argument('--num_kp', type=int, default=18,
                         help='Number of keypoints per pose (COCO17 + neck -> 18, matches openpose layout)')
    parser.add_argument('--headless', action='store_true', default=False,
                         help='Use a headless (14 keypoint) skeleton graph instead of the full 18-joint one')
    parser.add_argument('--vid_res', type=str, default='1280x720', help='WxH resolution used for pose normalization')
    parser.add_argument('--symm_range', action='store_true', default=True,
                         help='Normalize pose coordinates to the symmetric [-1, 1] range')
    parser.add_argument('--relative', action='store_true', default=False,
                         help='Use relative-pose (root-relative) representation; doubles token width')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)

    # ------------------------------------------------------------------ #
    # Stage 1: GCAE tokenizer training
    # ------------------------------------------------------------------ #
    parser.add_argument('--ae_in_channels', type=int, default=2, help='(x, y) channels fed into the GCAE')
    parser.add_argument('--h_d', type=int, default=8,
                         help='Base hidden-dim multiplier for the GCAE (referred to as h_dim in gcae.py). '
                              'Also used by main_to.py to compute the transformer input dimension for the '
                              '"graph" token configuration: input_dim = h_d * num_kp * 4')
    parser.add_argument('--conv_oper', type=str, default='sagc', choices=['sagc', 'gcn'],
                         help='Graph convolution operator used inside the GCAE ST-GCN blocks')
    parser.add_argument('--ae_epoch', type=int, default=20, help='Number of epochs to train the GCAE (stage 1)')
    parser.add_argument('--ae_lr', type=float, default=1e-3)
    parser.add_argument('--ae_lr_decay', type=float, default=0.99)
    parser.add_argument('--ae_optimizer', type=str, default='adam')
    parser.add_argument('--ae_sched', type=str, default='exp_decay',
                         choices=['exp_decay', 'cosine', 'cosine_warmup', 'cosine_delayed', 'tri'])
    parser.add_argument('--ae_weight_decay', type=float, default=1e-5)
    parser.add_argument('--alpha', type=float, default=1.0,
                         help='Weight of the L2 regularization term added to the GCAE reconstruction loss')
    parser.add_argument('--encoder_path', type=str, default='./checkpoints/gcae/checkpoint_best.pth.tar',
                         help='Path to the trained GCAE checkpoint, used as the frozen tokenizer in stage 2')
    parser.add_argument('--CTR_path', type=str, default='',
                         help='Optional path to an alternative (non-GCAE) tokenizer checkpoint. '
                              'Not used by the paper; kept for API compatibility with main_to.py '
                              '(token_config == "CTR").')

    # ------------------------------------------------------------------ #
    # Stage 2: transformer training / evaluation
    # ------------------------------------------------------------------ #
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train the transformer')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--model_optimizer', type=str, default='adam')
    parser.add_argument('--model_lr', type=float, default=5e-5)
    parser.add_argument('--model_weight_decay', type=float, default=1e-5)
    parser.add_argument('--sched', type=str, default='exp_decay',
                         choices=['exp_decay', 'cosine', 'cosine_warmup', 'cosine_delayed', 'tri'])
    parser.add_argument('--model_save_dir', type=str, default='./checkpoints/shopformer')
    parser.add_argument('--model_loss', type=str, default='mse')
    parser.add_argument('--model_a', type=float, default=1.0, help='Weight for the primary MSE reconstruction term')
    parser.add_argument('--model_b', type=float, default=0.0, help='Reserved weight (kept for parity, unused by mse)')
    parser.add_argument('--model_c', type=float, default=0.0, help='Reserved weight (kept for parity, unused by mse)')
    parser.add_argument('--model_d', type=float, default=0.0, help='Reserved weight (kept for parity, unused by mse)')
    parser.add_argument('--token_config', type=str, default='graph', choices=['graph', 'CTR'],
                         help='Which tokenizer feeds the transformer. "graph" == the GCAE tokenizer described '
                              'in the paper (Sec 3.1). "CTR" is a stub extension point, not part of the paper.')
    parser.add_argument('--model_num_heads', type=int, default=2, help='Transformer attention heads (T)')
    parser.add_argument('--model_num_layers', type=int, default=2, help='Transformer encoder/decoder layers (L)')
    parser.add_argument('--model_latent_dim', type=int, default=64,
                         help='Transformer feed-forward dimensionality (F)')

    # ------------------------------------------------------------------ #
    # Evaluation / checkpoint loading
    # ------------------------------------------------------------------ #
    parser.add_argument('--model_ckpt_dir', type=str, default=None,
                         help='If set, skip training and evaluate this transformer checkpoint on the test split')
    parser.add_argument('--save_results', action='store_true', default=False,
                         help='Dump per-clip (frame, gt, score) csv files during evaluation')
    parser.add_argument('--save_results_dir', type=str, default='./results/')

    return parser


def init_sub_args(args):
    """
    Build the `model_args` sub-namespace expected throughout the codebase.

    Every CLI flag prefixed with ``model_`` is copied onto ``model_args``
    with the prefix stripped (``--model_num_heads`` -> ``model_args.num_heads``).
    A handful of shared flags that are *not* prefixed with ``model_`` but are
    still needed by the model / trainer (``token_config``, ``seg_len``,
    ``num_kp``, ``dropout``, ``device`` ...) are copied over unprefixed as
    well, so code can use either ``args.X`` or ``model_args.X`` interchangeably
    for those particular fields (this matches how ``main_to.py`` mixes both).
    """
    model_args = copy.deepcopy(args)

    shared_fields = ['token_config', 'seg_len', 'seg_stride', 'num_kp', 'dropout',
                      'device', 'relative', 'headless', 'h_d', 'encoder_path', 'CTR_path']
    for field in shared_fields:
        if hasattr(args, field):
            setattr(model_args, field, getattr(args, field))

    for key, value in vars(args).items():
        if key.startswith('model_'):
            setattr(model_args, key[len('model_'):], value)

    # Convenience aliases used by CostumLoss(model_args.loss, a=.., b=.., c=.., d=..)
    model_args.loss = getattr(args, 'model_loss', 'mse')
    model_args.a = getattr(args, 'model_a', 1.0)
    model_args.b = getattr(args, 'model_b', 0.0)
    model_args.c = getattr(args, 'model_c', 0.0)
    model_args.d = getattr(args, 'model_d', 0.0)

    return args, model_args


def create_exp_dirs(exp_dir, dirmap=''):
    """
    Create (and return) `exp_dir/dirmap/checkpoints`, mirroring the classic
    GEPC / STG-NF experiment-directory layout that gcae_training.Trainer and
    utils.train_utils_token.Trainer expect via `args.ckpt_dir`.
    """
    ckpt_dir = os.path.join(exp_dir, dirmap, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    return ckpt_dir

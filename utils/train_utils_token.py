"""
utils/train_utils_token.py
===========================
Stage-2 training utilities: everything `main_to.py` imports besides the
transformer model itself and the dataset:

    from utils.train_utils_token import dump_args, init_model_params, Trainer,
                                          init_optimizer, init_scheduler, CostumLoss
    from utils.train_utils_token import load_trained_encoder, load_trained_CTR

This is the piece that realizes Sec. 3.2 / Fig. 3 (stage 2) of the paper:
freeze the GCAE encoder trained in stage 1, use it to tokenize pose
sequences on the fly, and train the transformer encoder-decoder to
reconstruct that token sequence. At evaluation time, the per-sample
reconstruction MSE is the "normality score" (high score == more likely to
be a shoplifting event) that `utils/eval2.py::score_dataset` consumes.
"""

import os
import time
from functools import partial

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from models_graph.gcae.gcae import GCAE, Encoder_T


# ---------------------------------------------------------------------- #
# Misc small helpers
# ---------------------------------------------------------------------- #
def dump_args(args, path=None):
    """Persist the run configuration next to the checkpoints, as yaml."""
    import yaml
    if path is None:
        path = os.path.join(getattr(args, 'model_save_dir', '.'), 'arguments.yaml')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(vars(args), f)


def init_model_params(args):
    """
    Build the kwargs dict needed to construct a `GCAE` instance from a
    flat argument namespace (shared by main_gcae.py stage-1 training and
    the encoder-loading helper below, so both use exactly the same
    architecture hyper-parameters).
    """
    return dict(
        in_channels=getattr(args, 'ae_in_channels', 2),
        h_dim=getattr(args, 'h_d', 8),
        graph_args={'strategy': 'spatial', 'layout': 'openpose',
                    'headless': getattr(args, 'headless', False)},
        dropout=getattr(args, 'dropout', 0.0),
        input_frames=getattr(args, 'seg_len', 24),
        conv_oper=getattr(args, 'conv_oper', 'sagc'),
    )


# ---------------------------------------------------------------------- #
# Loss
# ---------------------------------------------------------------------- #
class CostumLoss:
    """
    Per-sample reconstruction loss used both to train the transformer and
    to compute the "normality score" at evaluation time (Sec 3.2: "the MSE
    loss between the reconstructed sequence and the encoder input sequence
    is used as the training loss and the basis for computing the normality
    score during evaluation").

    `a, b, c, d` are kept for API parity with the CLI (`--model_a/b/c/d`) in
    case additional loss terms are added later; only `a` (the primary MSE
    weight) is used here, matching what the paper describes (a single
    reconstruction MSE, no auxiliary terms).
    """

    def __init__(self, loss_type='mse', a=1.0, b=0.0, c=0.0, d=0.0):
        self.loss_type = loss_type.lower()
        self.a, self.b, self.c, self.d = a, b, c, d

    def calculate(self, target, recon):
        if self.loss_type != 'mse':
            raise ValueError(f"Unsupported loss type: {self.loss_type}")
        se = (target - recon) ** 2
        per_sample = se.reshape(se.size(0), -1).mean(dim=1)
        return self.a * per_sample


# ---------------------------------------------------------------------- #
# Optimizer / scheduler factories (mirrors models_graph/gcae/gcae_training.py)
# ---------------------------------------------------------------------- #
def init_optimizer(type_str, **kwargs):
    if type_str.lower() == 'adam':
        opt_f = optim.Adam
    elif type_str.lower() == 'sgd':
        opt_f = optim.SGD
    else:
        return None
    return partial(opt_f, **kwargs)


def init_scheduler(type_str, lr, epochs, warmup=3):
    from utils.schedulers.delayed_sched import DelayedCosineAnnealingLR
    from utils.schedulers.cosine_annealing_with_warmup import CosineAnnealingWarmUpRestarts

    sched_f = None
    if type_str.lower() == 'exp_decay':
        sched_f = None
    elif type_str.lower() == 'cosine':
        sched_f = partial(optim.lr_scheduler.CosineAnnealingLR, T_max=epochs)
    elif type_str.lower() == 'cosine_warmup':
        sched_f = partial(CosineAnnealingWarmUpRestarts, T_0=epochs, T_up=warmup, eta_max=lr)
    elif type_str.lower() == 'cosine_delayed':
        sched_f = partial(DelayedCosineAnnealingLR, delay_epochs=warmup, cosine_annealing_epochs=epochs)
    elif (type_str.lower() == 'tri') and (epochs >= 8):
        sched_f = partial(optim.lr_scheduler.CyclicLR, base_lr=lr / 10, max_lr=lr * 10,
                           step_size_up=epochs // 8, mode='triangular2', cycle_momentum=False)
    else:
        print("Unable to initialize scheduler, defaulting to exp_decay")

    return sched_f


# ---------------------------------------------------------------------- #
# Frozen tokenizer loading
# ---------------------------------------------------------------------- #
def load_trained_encoder(checkpoint_path, args):
    """
    Load a GCAE checkpoint trained in stage 1 (see main_gcae.py) and wrap
    its (frozen) encoder as the "tokenizer module" described in Sec. 3.1.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"GCAE checkpoint not found at {checkpoint_path}. Run stage 1 first "
            f"(main_gcae.py), or point --encoder_path at an existing checkpoint.")

    model = GCAE(**init_model_params(args))
    # weights_only=False: our own checkpoints also pickle the argparse.Namespace
    # of training args alongside the state_dict (see gcae_training.Trainer.
    # save_checkpoint); PyTorch >=2.6 defaults weights_only=True which would
    # reject that. Only load checkpoints you trust the source of.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    return Encoder_T(model)


def load_trained_CTR(checkpoint_path, args):
    """
    Placeholder loader for a "CTR" (relative-pose) tokenizer variant.

    The paper (and this repository) only defines and evaluates the GCAE
    based tokenizer (`token_config == "graph"`). `--token_config CTR` is
    kept in `args.py` purely so `main_to.py`'s branch is reachable/importable,
    but no CTR tokenizer architecture is specified anywhere in the paper, so
    we deliberately fail loudly instead of guessing an architecture.
    """
    raise NotImplementedError(
        "token_config='CTR' is not implemented: the Shopformer paper only "
        "describes and evaluates the GCAE-based tokenizer. Use "
        "--token_config graph (the default).")


# ---------------------------------------------------------------------- #
# Stage-2 Trainer
# ---------------------------------------------------------------------- #
class Trainer:
    """
    Trains `model` (a TransformerPredictor) to reconstruct GCAE-tokenized
    pose sequences.

    Constructed as:
        Trainer(model_args, Transformer_model, loader['train'], loader['test'],
                optimizer_f=ae_optimizer_f, scheduler_f=ae_scheduler_f)

    and run as:
        trainer.train(checkpoint_filename='trans', args=args)

    Note the split between `self.args` (the `model_args` sub-namespace,
    holding loss weights / token_config / architecture hyperparameters) and
    the `args` parameter of `train()` (the top-level namespace, holding
    `epochs`, `device`, `model_save_dir`, `encoder_path`, ...) - this
    mirrors exactly how `main_to.py` calls this class.
    """

    def __init__(self, args, model, train_loader, test_loader, optimizer_f=None, scheduler_f=None):
        self.args = args  # model_args
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader

        if optimizer_f is None:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        else:
            self.optimizer = optimizer_f(self.model.parameters())

        self.scheduler_f = scheduler_f
        self.scheduler = scheduler_f(self.optimizer) if scheduler_f is not None else None

        self._encoder_cache = None

    # ------------------------------------------------------------------ #
    def _get_tokenizer(self, args):
        if self._encoder_cache is None:
            if getattr(self.args, 'token_config', 'graph') == 'graph':
                self._encoder_cache = load_trained_encoder(args.encoder_path, args)
            else:
                self._encoder_cache = load_trained_CTR(args.CTR_path, args)
            self._encoder_cache.to(args.device)
            self._encoder_cache.eval()
        return self._encoder_cache

    def _tokenize(self, encoder, data):
        """
        data: (B, C=2, T, V) raw pose -> (B, N_tokens, C_enc * V) tokens.
        Mirrors the tokenization performed in main_to.py's evaluation branch:
        the token axis is moved next to the batch dimension *before*
        flattening, so each of the N tokens keeps its own C_enc*V feature
        vector intact, matching Sec. 3.2 of the paper ("each token has a
        dimensionality of C x K").
        """
        with torch.no_grad():
            encoded = encoder(data)                                   # (B, C_enc, N_tokens, V, 1)
            b, c, n_tokens, v, _ = encoded.shape
            tokens = encoded.squeeze(-1).permute(0, 2, 1, 3).contiguous()
            tokens = tokens.view(b, n_tokens, c * v)                   # (B, N_tokens, C_enc*V)
        return tokens

    # ------------------------------------------------------------------ #
    def save_checkpoint(self, epoch, args, filename, is_best=False):
        save_dir = getattr(args, 'model_save_dir', './checkpoints/shopformer')
        os.makedirs(save_dir, exist_ok=True)
        state = {
            'epoch': epoch + 1,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        path = os.path.join(save_dir, filename)
        torch.save(state, path)
        if is_best:
            torch.save(state, os.path.join(save_dir, 'checkpoint_best.pth.tar'))
        return path

    # ------------------------------------------------------------------ #
    def train(self, checkpoint_filename='trans', args=None):
        device = args.device
        self.model.to(device)
        encoder = self._get_tokenizer(args)

        loss_func = CostumLoss(self.args.loss, a=self.args.a, b=self.args.b,
                                c=self.args.c, d=self.args.d)

        best_loss = float('inf')
        for epoch in range(args.epochs):
            self.model.train()
            epoch_losses = []
            start = time.time()
            for data_batch in tqdm(self.train_loader, desc=f'[stage2] epoch {epoch}'):
                data = data_batch[0].to(device, non_blocking=True)
                data = data[:, 0:2, :, :].to(torch.float32)

                tokens = self._tokenize(encoder, data)
                recon = self.model(tokens, tokens)

                per_sample_loss = loss_func.calculate(tokens, recon)
                loss = per_sample_loss.mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_losses.append(loss.item())

            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float('nan')
            print(f"[stage2] epoch {epoch} done, loss={mean_loss:.7f}, took={time.time() - start:.1f}s")

            if self.scheduler is not None:
                self.scheduler.step()

            is_best = mean_loss < best_loss
            best_loss = min(mean_loss, best_loss)
            self.save_checkpoint(epoch, args, filename=f'{checkpoint_filename}_checkpoint.pth.tar', is_best=is_best)

        return self.model

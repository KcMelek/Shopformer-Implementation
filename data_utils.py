"""
dataset.py
==========
Missing counterpart to `pose_utils.py` / `data_utils.py`. Both of those files
were provided in the repository and already implement all the *segment
generation* and *pose normalization* logic (`gen_clip_seg_data_np`,
`normalize_pose`, ...); what was missing is the glue that turns a directory
of PoseLift JSON pose files into a `torch.utils.data.Dataset` /
`DataLoader`, which is what `main_to.py` imports:

    from dataset import get_dataset_and_loader
    ...
    from utils.eval2 import score_dataset   # (eval2.py itself calls
                                              #  `from dataset import shanghaitech_hr_skip`)

Expected on-disk layout (as documented in README.md)::

    DATA/
    └── Poselift/
        ├── gt/
        │   └── test_frame_mask/
        │       └── {scene}_{clip}....npy      # per-clip binary frame mask
        └── pose/
            ├── train/
            │   └── {scene}_{clip}.json
            └── test/
                └── {scene}_{clip}.json

Each pose JSON file is expected to follow the common AlphaPose/HRNet-tracked,
per-person-then-per-frame format used throughout the GEPC / STG-NF / PoseLift
family of datasets (this is the layout `pose_utils.gen_clip_seg_data_np` /
`single_pose_dict2np`, both already provided in the repo, actually parse)::

    {
        "<person_id>": {
            "<frame_idx>": {"keypoints": [x1, y1, x2, y2, ...], "scores": [...]},
            ...
        },
        ...
    }

If a dataset variant names files differently, only `_parse_scene_clip_id`
below needs to change.
"""

import os
import re
import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from pose_utils import gen_clip_seg_data_np
from data_utils import normalize_pose


def shanghaitech_hr_skip(is_shanghaitech_hr, scene_id, clip_id):
    """
    STG-NF/GEPC exclude a handful of ShanghaiTech clips whose ground truth is
    known to be unreliable. Shopformer/PoseLift do not need this, so this is
    a no-op unless explicitly running on 'ShanghaiTech-HR'.
    """
    if not is_shanghaitech_hr:
        return False
    # Scenes/clips historically excluded when evaluating the "HR" (human
    # related only) subset of ShanghaiTech. Kept only for API parity with
    # eval2.py; PoseLift never triggers this branch.
    excluded = {(1, 130), (1, 135), (1, 136), (6, 144), (6, 145)}
    return (int(scene_id), int(clip_id)) in excluded


def _parse_scene_clip_id(filename):
    """
    Extract (scene_id, clip_id) from a pose json filename.
    Expected convention: '{scene_id}_{clip_id}....json', matching the mask
    filename convention consumed by eval2.get_clip_score.
    Falls back to (0, running index) if the filename doesn't match.
    """
    base = os.path.basename(filename)
    match = re.match(r'^(\d+)_(\d+)', base)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


class PoseSegDataset(Dataset):
    """
    Loads every pose JSON file in `json_dir`, splits each tracked person's
    trajectory into fixed-length segments via `gen_clip_seg_data_np`, and
    exposes them as a flat, indexable dataset of
    (segment, metadata) pairs.

    `segment` shape: (3, seg_len, num_kp) -> channel-first (x, y, conf), to
    match the `(N, C, T, V)` convention consumed by the GCAE
    (`data[:, 0:2, :, :]` is then taken by the trainers to drop confidence).
    """

    def __init__(self, json_dir, args, is_test=False, trans_list=None):
        self.json_dir = json_dir
        self.args = args
        self.is_test = is_test
        self.trans_list = trans_list if trans_list is not None else [None]
        self.headless = getattr(args, 'headless', False)

        segs, meta = self._load_all_clips()
        self.segs_data_np = segs.astype(np.float32)          # (N, seg_len, V, 3)
        self.metadata = np.array(meta, dtype=object)          # (N, 4): scene, clip, person, start_frame

    # ------------------------------------------------------------------ #
    def _load_all_clips(self):
        if not os.path.isdir(self.json_dir):
            raise FileNotFoundError(
                f"Pose directory not found: {self.json_dir}. See README.md for the "
                f"expected DATA/Poselift/pose/{{train,test}} layout.")

        json_files = sorted(f for f in os.listdir(self.json_dir) if f.endswith('.json'))
        if len(json_files) == 0:
            raise FileNotFoundError(f"No .json pose files found under {self.json_dir}")

        all_segs, all_meta = [], []
        total_persons = 0
        max_track_len = 0
        empty_files = 0
        for idx, fname in enumerate(json_files):
            with open(os.path.join(self.json_dir, fname), 'r') as f:
                clip_dict = json.load(f)

            scene_id, clip_id = _parse_scene_clip_id(fname)
            if scene_id is None:
                scene_id, clip_id = 0, idx

            total_persons += len(clip_dict)
            for person_frames in clip_dict.values():
                max_track_len = max(max_track_len, len(person_frames))

            segs_np, segs_meta, _, _, _ = gen_clip_seg_data_np(
                clip_dict,
                seg_stride=self.args.seg_stride,
                seg_len=self.args.seg_len,
                scene_id=scene_id,
                clip_id=clip_id,
                global_pose_data=[],
                dataset='Poselift',
            )
            if segs_np.shape[0] == 0:
                empty_files += 1
                continue
            all_segs.append(segs_np)
            all_meta.extend(segs_meta)

        if len(all_segs) == 0:
            raise ValueError(
                f"No segments could be generated from any of the {len(json_files)} pose file(s) in "
                f"{self.json_dir} (--seg_len={self.args.seg_len}, --seg_stride={self.args.seg_stride}).\n"
                f"  - {total_persons} person track(s) found across all files.\n"
                f"  - Longest single person track seen: {max_track_len} frame(s).\n"
                f"A segment requires a person track with at least --seg_len ({self.args.seg_len}) "
                f"*consecutive* frames (missing_th=2 tolerance). Likely causes:\n"
                f"  1) --seg_len is larger than your tracks (longest track above is {max_track_len}) "
                f"-> lower --seg_len (and re-train the GCAE with the same value, since its architecture "
                f"is hardcoded for a 12-frame input by default).\n"
                f"  2) The JSON layout doesn't match what pose_utils.py expects: "
                f"{{'<person_id>': {{'<frame_idx>': {{'keypoints': [...], 'scores': <float>}}}}}}. "
                f"Inspect one file with `json.load(open(path)).keys()` and one nested value to confirm.")

        segs_np, segs_meta = None, None
            if segs_np.shape[0] == 0:
                continue
            all_segs.append(segs_np)
            all_meta.extend(segs_meta)

        segs_data_np = np.concatenate(all_segs, axis=0)
        return segs_data_np, all_meta

    # ------------------------------------------------------------------ #
    def __len__(self):
        return self.segs_data_np.shape[0] * len(self.trans_list)

    def __getitem__(self, index):
        n_trans = len(self.trans_list)
        seg_idx = index // n_trans
        trans_idx = index % n_trans

        seg = self.segs_data_np[seg_idx]           # (T, V, 3)
        transform = self.trans_list[trans_idx]

        seg_norm = normalize_pose(
            seg[None, ...],
            vid_res=getattr(self.args, 'vid_res', '1280x720'),
            symm_range=getattr(self.args, 'symm_range', True),
        )[0]

        if transform is not None:
            # PoseTransform expects (C, T, V) - move channel first
            seg_ctv = np.transpose(seg_norm, (2, 0, 1))
            seg_ctv = transform(seg_ctv)
            seg_norm = np.transpose(seg_ctv, (1, 2, 0))
        else:
            seg_ctv = np.transpose(seg_norm, (2, 0, 1))

        sample = torch.from_numpy(seg_ctv.astype(np.float32))  # (3, T, V)
        return sample, trans_idx, seg_idx


def get_dataset_and_loader(args, trans_list=None, only_test=False):
    """
    Build {'train', 'test'} datasets/loaders. Mirrors the call signature used
    in main_to.py:  dataset, loader = get_dataset_and_loader(args, trans_list=trans_list,
                                                               only_test=(pretrained_model is not None))
    """
    dataset = {}
    loader = {}

    if not only_test:
        train_set = PoseSegDataset(args.pose_path_train, args, is_test=False, trans_list=trans_list)
        dataset['train'] = train_set
        loader['train'] = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                      num_workers=getattr(args, 'num_workers', 0), drop_last=True)

    test_set = PoseSegDataset(args.pose_path_test, args, is_test=True, trans_list=[None])
    dataset['test'] = test_set
    loader['test'] = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=getattr(args, 'num_workers', 0), drop_last=False)

    return dataset, loader
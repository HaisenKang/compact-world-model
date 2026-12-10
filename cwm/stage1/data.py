"""Stage 1 data: the official JEPA-WMs datasets, split, image transform and DINOv2 wrapper (commit 13cf1d9), and the
cache of frozen patch features.

Splits: PushT uses its train and val folders; Wall and PointMaze use the official 90/10 split of the episodes (seed
234). Validation episodes are never trained on.
"""
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("DINO_REPO", "./jepa-wms")
DSET = os.environ.get("JEPAWM_DSET", "./datasets")
WORK = os.environ.get("CWM_WORK", "./work")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TASKS = ("pusht", "wall", "point_maze")
DATA_SEED = 234            # `data.seed` in the released configs
SPLIT_RATIO = 0.9          # `data.custom.split_ratio` in the released configs
ENCODER = "dinov2_vits14"
FEATURE_KEY = "x_norm_patchtokens"
# `data_aug` block of the released JEPA-WM configs (no augmentation, ImageNet normalization).
DATA_AUG = dict(
    auto_augment=False,
    random_horizontal_flip=False,
    motion_shift=False,
    random_resize_aspect_ratio=[1.0, 1.0],
    random_resize_scale=[1.777, 1.777],
    reprob=0.0,
    normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
)


def strict_float32():
    """Full float32 on the GPU (no TF32), so frozen features do not depend on the batch size.
    Call before computing any frozen feature."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def official_transform():
    from app.plan_common.datasets.transforms import make_transforms

    return make_transforms(img_size=224, **DATA_AUG)


def _hub_load_local_first():
    """Make torch.hub.load("facebookresearch/dinov2", ...) use the cached repository when there is one, instead of
    asking GitHub for the default branch on every call (same code and weights)."""
    if getattr(torch.hub.load, "_cwm_local_first", False):
        return
    orig = torch.hub.load

    def load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2" and kwargs.get("source", "github") == "github":
            local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
            if os.path.isfile(os.path.join(local, "hubconf.py")):
                kwargs["source"] = "local"
                return orig(local, model, *args, **kwargs)
        return orig(repo_or_dir, model, *args, **kwargs)

    load._cwm_local_first = True
    torch.hub.load = load


def official_encoder(device, feature_key=FEATURE_KEY):
    """The official DINOv2 wrapper, frozen: patch features [B, 256, 384], or [B, 1, 384] for "x_norm_clstoken"."""
    from app.plan_common.models.dino import DinoEncoder

    _hub_load_local_first()
    enc = DinoEncoder(name=ENCODER, feature_key=feature_key).to(device).eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def official_split_indices(n):
    """Episode ids of the official train / validation split for Wall and PointMaze
    (`random_split_traj` with a generator seeded by the data seed)."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(DATA_SEED)).tolist()
    n_train = int(SPLIT_RATIO * n)
    return perm[:n_train], perm[n_train:]


def build_datasets(task, transform=None):
    """Returns {split: (official dataset object, sorted episode ids)} for split in train, val."""
    if task == "pusht":
        from app.plan_common.datasets.pusht_dset import PushTDataset

        out = {}
        for split in ("train", "val"):
            ds = PushTDataset(transform=transform, data_path=f"{DSET}/pusht_noise/{split}",
                              normalize_action=True, with_velocity=True)
            out[split] = (ds, list(range(len(ds))))
        return out
    if task == "wall":
        from app.plan_common.datasets.wall_dset import WallDataset

        ds = WallDataset(data_path=f"{DSET}/wall_single", transform=transform, normalize_action=True)
    elif task == "point_maze":
        from app.plan_common.datasets.point_maze_dset import PointMazeDataset

        ds = PointMazeDataset(data_path=f"{DSET}/point_maze", transform=transform, normalize_action=True)
    else:
        raise ValueError(task)
    train, val = official_split_indices(len(ds))
    return {"train": (ds, sorted(train)), "val": (ds, sorted(val))}


def cache_dir(task):
    return os.path.join(WORK, "cache", task)


def feats_path(task, split):
    return os.path.join(cache_dir(task), f"feats_{split}.npy")


def index_path(task, split):
    return os.path.join(cache_dir(task), f"index_{split}.pt")


def stats_path(task):
    """Per-channel mean and std of the training features, and the mean feature per patch position."""
    return os.path.join(cache_dir(task), "stats.pt")


def reference_path(task, k):
    """Probe and cost-quality numbers of the model-free reference representations."""
    return os.path.join(cache_dir(task), f"reference_k{k}.json")


class FeatureCache:
    """Cached frozen features of one split: `feats[row]` is [256, 384] float16, one row per frame."""

    def __init__(self, task, split):
        self.task, self.split = task, split
        self.path = feats_path(task, split)
        self.feats = np.load(self.path, mmap_mode="r")
        self.index = torch.load(index_path(task, split))
        self.episode = self.index["episode"].numpy()
        self.t = self.index["t"].numpy()
        self.stored_state = self.index["state"]        # as stored in the dataset files
        self.state = self.stored_state
        self.state_source = "dataset"
        # Wall: the stored positions drift from the images after step 0, so the positions measured from the
        # images (wall_fix.py) are used instead.
        fix = os.path.join(cache_dir(task), "true_positions.pt")
        if task == "wall" and os.path.exists(fix):
            pos = torch.load(fix)["positions"]
            self.state = pos[self.index["episode"], self.index["t"]]
            self.state_source = "measured from the images"

    def __len__(self):
        return self.feats.shape[0]

    def get(self, rows):
        """Rows (any order) -> float16 tensor [n, 256, 384]. Reads in sorted order for speed."""
        rows = np.asarray(rows)
        order = np.argsort(rows, kind="stable")
        out = np.empty((len(rows),) + self.feats.shape[1:], dtype=np.float16)
        out[order] = self.feats[rows[order]]
        return torch.from_numpy(out)


class RandomBatches(torch.utils.data.IterableDataset):
    """Endless stream of random training batches read from the feature cache."""

    def __init__(self, path, n_rows, batch_size, seed):
        self.path, self.n_rows, self.batch_size, self.seed = path, n_rows, batch_size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 1000 * (info.id if info else 0))
        feats = np.load(self.path, mmap_mode="r")
        while True:
            idx = np.sort(rng.integers(0, self.n_rows, size=self.batch_size))
            yield torch.from_numpy(feats[idx])

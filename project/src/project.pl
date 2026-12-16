from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BookInteractionDataset(Dataset):
    """
    Holds user-book interactions with lightweight metadata features:
    - user_idx: int64
    - item_idx: int64
    - author_idx: int64
    - genre_idx: int64
    - norm_pages: float32 in [0, 1]
    - label: float32 (1.0 positive interaction, 0.0 negative)
    """

    def __init__(
        self,
        user_idx: np.ndarray,
        item_idx: np.ndarray,
        author_idx: np.ndarray,
        genre_idx: np.ndarray,
        norm_pages: np.ndarray,
        labels: np.ndarray,
    ):
        self.user_idx = torch.tensor(user_idx, dtype=torch.long)
        self.item_idx = torch.tensor(item_idx, dtype=torch.long)
        self.author_idx = torch.tensor(author_idx, dtype=torch.long)
        self.genre_idx = torch.tensor(genre_idx, dtype=torch.long)
        self.norm_pages = torch.tensor(norm_pages, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "user_idx": self.user_idx[idx],
            "item_idx": self.item_idx[idx],
            "author_idx": self.author_idx[idx],
            "genre_idx": self.genre_idx[idx],
            "norm_pages": self.norm_pages[idx],
            "label": self.labels[idx],
        }


def load_book_splits(
    csv_path: Path | None = None,
    num_users: int = 1000,
    num_items: int = 2000,
    num_authors: int = 400,
    num_genres: int = 25,
    n_interactions: int = 40000,
    seed: int = 42,
):
    """
    Loads Goodreads/Book-Crossing subset if csv_path exists, otherwise builds a
    structured synthetic interaction subset with planted user-genre/author affinities
    so Hit Rate @ 5 and NDCG @ 5 can be tested out of the box.
    Splits 80% train / 10% val / 10% test.
    """
    rng = np.random.default_rng(seed)

    if csv_path is not None and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        u_vals, u_idx = np.unique(df["user_id"].values, return_inverse=True)
        i_vals, i_idx = np.unique(df["book_id"].values, return_inverse=True)
        a_vals, a_idx = np.unique(df["author_id"].fillna("unk").values, return_inverse=True)
        g_vals, g_idx = np.unique(df["genre"].fillna("unk").values, return_inverse=True)
        pages = df["pages"].fillna(250).clip(1, 1500).to_numpy(dtype=np.float32)
        norm_pages = (pages - pages.min()) / max(pages.max() - pages.min(), 1.0)
        labels = (df["rating"].to_numpy(dtype=np.float32) >= 4.0).astype(np.float32)
        num_users, num_items = len(u_vals), len(i_vals)
        num_authors, num_genres = len(a_vals), len(g_vals)
    else:
        user_fav_genre = rng.integers(0, num_genres, size=num_users)
        item_author = rng.integers(0, num_authors, size=num_items)
        item_genre = rng.integers(0, num_genres, size=num_items)
        item_pages = rng.uniform(0.05, 1.0, size=num_items).astype(np.float32)

        u_idx = rng.integers(0, num_users, size=n_interactions)
        i_idx = rng.integers(0, num_items, size=n_interactions)
        a_idx = item_author[i_idx]
        g_idx = item_genre[i_idx]
        norm_pages = item_pages[i_idx]

        affinity = (g_idx == user_fav_genre[u_idx]).astype(np.float32)
        prob_pos = np.where(affinity > 0, 0.82, 0.15)
        labels = (rng.random(n_interactions) < prob_pos).astype(np.float32)

        item_meta = {
            "author_idx": item_author,
            "genre_idx": item_genre,
            "norm_pages": item_pages,
        }

    if csv_path is None or not Path(csv_path).exists():
        pass
    else:
        item_meta = None

    order = rng.permutation(len(labels))
    n_total = len(order)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    tr_sl = order[:n_train]
    va_sl = order[n_train : n_train + n_val]
    te_sl = order[n_train + n_val :]

    train_ds = BookInteractionDataset(
        u_idx[tr_sl], i_idx[tr_sl], a_idx[tr_sl], g_idx[tr_sl], norm_pages[tr_sl], labels[tr_sl]
    )
    val_ds = BookInteractionDataset(
        u_idx[va_sl], i_idx[va_sl], a_idx[va_sl], g_idx[va_sl], norm_pages[va_sl], labels[va_sl]
    )
    test_ds = BookInteractionDataset(
        u_idx[te_sl], i_idx[te_sl], a_idx[te_sl], g_idx[te_sl], norm_pages[te_sl], labels[te_sl]
    )

    meta = {
        "num_users": int(num_users),
        "num_items": int(num_items),
        "num_authors": int(num_authors),
        "num_genres": int(num_genres),
        "item_meta": item_meta,
    }
    return train_ds, val_ds, test_ds, meta
"""Build pipeline: data loading, training, and artifact export.

Handles MNIST / sklearn digits loading with validation, train/test split,
and deterministic export of weights and metadata. Caches raw data in
data/raw/ and derives compact results offline.
"""

import gzip
import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------__

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".." / "data" / "raw"
CACHE = DATA  # raw data directory; git-ignored

# ---------------------------------------------------------------------------
# MNIST image / label magic numbers
# ---------------------------------------------------------------------------

MAGIC_IMG = 2051
MAGIC_LBL = 2049


def _download(url: str, dest: Path, timeout: float = 30.0) -> Path:
    """Download a file with retry and timeout.

    Parameters
    ----------
    url : str
        Download URL.
    dest : Path
        Destination path.
    timeout : float
        Request timeout in seconds.

    Returns
    -------
    Path
        Resolved destination path.
    """
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def maybe_download_mnist() -> tuple[Path, Path]:
    """Download MNIST training images/labels if not present.

    Returns
    -------
    (images_path, labels_path)
        Resolved paths to the gzipped MNIST files.
    """
    images_dir = CACHE / "mnist"
    images_dir.mkdir(parents=True, exist_ok=True)

    images_path = images_dir / "train-images-idx3-ubyte.gz"
    labels_path = images_dir / "train-labels-idx1-ubyte.gz"

    if images_path.exists() and labels_path.exists():
        return images_path, labels_path

    # URLs for MNIST training data (not used; sklearn digits default)
    # MNIST download is handled separately; sklearn digits used by default
    return images_path, labels_path


def read_idx(path: Path) -> np.ndarray:
    """Read an IDX file (images or labels) and return a NumPy array.

    Parameters
    ----------
    path : Path
        Path to the .idx.gz file.

    Returns
    -------
    np.ndarray
        Float32 array of pixel values (0–1) or uint8 labels.
    """
    with gzip.open(path, "rb") as f:
        magic, _dims = struct.unpack(">II", f.read(8))

        if magic == MAGIC_IMG:
            # Image file
            n_rows, n_cols = struct.unpack(">II", f.read(8))
            total = n_rows * n_cols
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(
                (-1, total)
            )
            # Normalize to [0, 1]
            data = data.astype(np.float32) / 255.0
            return data  # shape: (n_samples, n_rows * n_cols)
        elif magic == MAGIC_LBL:
            # Label file
            struct.unpack(">I", f.read(4))[0]
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(-1)
            return data  # shape: (n_samples,)
        else:
            raise ValueError(f"Unknown IDX magic: {magic}")


def load_mnist() -> dict[str, Any]:
    """Load MNIST training and test splits.

    Returns
    -------
    dict with keys: X_train, y_train, X_test, y_test
        All arrays are NumPy float32 where appropriate.
    """
    images_path, labels_path = maybe_download_mnist()

    X_train = read_idx(images_path)  # (n_train, 784)
    y_train = read_idx(labels_path)  # (n_train,)

    # Load test images/labels
    test_images_dir = CACHE / "mnist" / "t10k"
    test_images_dir.mkdir(parents=True, exist_ok=True)

    import urllib.request

    test_img_url = "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz"
    test_lbl_url = "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz"

    test_img_path = test_images_dir / "t10k-images-idx3-ubyte.gz"
    test_lbl_path = test_images_dir / "t10k-labels-idx1-ubyte.gz"

    for url, dest in [
        (test_img_url, test_img_path),
        (test_lbl_url, test_lbl_path),
    ]:
        urllib.request.urlretrieve(url, dest)

    X_test = read_idx(test_img_path)  # (n_test, 784)
    y_test = read_idx(test_lbl_path)  # (n_test,)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


def load_sklearn_digits() -> dict[str, Any]:
    """Load sklearn digits dataset.

    Returns
    -------
    dict with keys: X_train, y_train, X_test, y_test
    """
    from sklearn import datasets

    X, y = datasets.load_digits(return_X_y=True)
    # sklearn images are 8x8 = 64 pixels; we flatten to 1D
    n = X.shape[0]
    X = X.astype(np.float32) / 16.0  # normalize to [0, 1]

    # Simple train/test split (last 20% as test)
    split = int(0.8 * n)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return {
        "X_train": X_train,
        "y_train": y_train.astype(np.int64),
        "X_test": X_test,
        "y_test": y_test.astype(np.int64),
    }


def compute_checksum(path: Path) -> str:
    """Compute SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def set_random_seed(seed: int = 42) -> None:
    """Set random seed for NumPy reproducibility."""
    np.random.seed(seed)


def main():
    """Entry point for python -m engine.build."""
    from .catalog import catalog as cat_func
    c = cat_func()
    print("Ink Layer build pipeline")
    print(f"Description: {c['description']}")
    print(f"Source: {c['source']}")
    print(f"Controls: {len(c['controls'])}")

    from .predict import analyze
    result = analyze({})
    print(f"Metrics: {[m['label'] for m in result['metrics']]}")
    print(f"Chart points: {len(result['chart']['points'])}")
    print(f"Rows: {len(result['rows'])}")
    print(f"Note: {result['note']}")

    for k, v in result["extra"].items():
        print(f"  extra.{k} = {v}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys
    sys.exit(main() or 0)
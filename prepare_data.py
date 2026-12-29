"""Download and cache the benchmark datasets."""
import argparse

from resishrink.data import CACHE, DATASETS, prepare_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--force", action="store_true", help="download again even if cached")
    args = ap.parse_args()
    for name in args.datasets:
        meta = prepare_dataset(name, force=args.force)
        print(f"{name:15s} rows={meta['n']:6d} inputs={meta['d']:3d} target={meta['target']}", flush=True)
    print(f"Cache: {CACHE}")


if __name__ == "__main__":
    main()

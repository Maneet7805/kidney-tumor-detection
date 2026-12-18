"""Picture layout check: python gui/check_layout.py   (also runs on every pull request)

Standard: data/<member>/train/ and data/<member>/test/ hold ALL of the member's pictures (the test folder is
also the demo set). Image files are case_XXXXX_zNNN.png (or .npz), either directly in the folder (masks next to
them, ending in _kidney / _tumor) or in an images/ subfolder (masks in a masks/ subfolder).
Fails if one patient is in both folders or a folder is too small. A member without the folders only gets a warning.
"""
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_TRAIN, MIN_TEST = 40, 10          # images per organ, from the brief


def patients(folder):
    """Patient numbers and the number of image files in one folder (or its images/ subfolder). Masks are not counted."""
    files = [p for p in folder.glob("case_*_z???.*") if p.suffix in (".png", ".npz") and not re.search(r"_(kidney|tumor|tumour)$", p.stem)]
    files += [p for p in (folder / "images").glob("case_*_z???.*") if p.suffix in (".png", ".npz")]
    return {int(re.match(r"case_0*(\d+)_", p.name).group(1)) for p in files}, len(files)


def main():
    failed = False
    for member in ("tumourA", "kidney1", "kidney2", "tumourB"):
        train, test = DATA / member / "train", DATA / member / "test"
        if not (train.is_dir() and test.is_dir()):
            print(f"{member}: WARNING not on the standard layout yet (data/{member}/train and test)")
            continue
        (p_train, n_train), (p_test, n_test) = patients(train), patients(test)
        problems = ([f"patients in both train and test: {sorted(p_train & p_test)}"] if p_train & p_test else []) \
            + ([f"only {n_train} training images (need {MIN_TRAIN})"] if n_train < MIN_TRAIN else []) \
            + ([f"only {n_test} test images (need {MIN_TEST})"] if n_test < MIN_TEST else [])
        print(f"{member}: {'FAIL ' + '; '.join(problems) if problems else 'ok'} "
              f"({n_train} train from {len(p_train)} patients, {n_test} test from {len(p_test)} patients)")
        failed |= bool(problems)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

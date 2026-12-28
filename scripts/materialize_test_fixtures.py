"""Materialize POSIX symlinked test fixtures on Windows checkouts.

The upstream tests use symbolic links under tests/labelme_tests/data.  Git on
Windows without symlink support checks them out as small text files that hold
the relative target path.  This helper replaces those placeholders with real
copies so the legacy tests can run; restore them with
``git checkout -- tests/labelme_tests/data`` afterwards if desired.
"""

import os
import os.path as osp


def main():
    here = osp.dirname(osp.abspath(__file__))
    data_dir = osp.join(
        osp.dirname(here), "tests", "labelme_tests", "data"
    )
    changed = 0
    for root, _, files in os.walk(data_dir):
        for name in files:
            path = osp.join(root, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
            except (UnicodeDecodeError, OSError):
                continue
            if "\n" in text or len(text) >= 300:
                continue
            target = osp.abspath(osp.join(root, text))
            if not osp.isfile(target):
                continue
            try:
                if osp.getsize(path) == osp.getsize(target):
                    continue
            except OSError:
                continue
            with open(target, "rb") as src, open(path, "wb") as dst:
                dst.write(src.read())
            changed += 1
            print("materialized {} <- {}".format(path, target))
    print("Done: {} fixture(s) materialized".format(changed))


if __name__ == "__main__":
    main()

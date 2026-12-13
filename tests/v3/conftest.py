import os
from pathlib import Path

import pytest

REAL_DATA = Path(os.environ.get("MMRR_DATA_ROOT", "")) / "microlens" / "train.tsv"


@pytest.fixture
def toy_data(tmp_path):
    root = tmp_path / "data" / "microlens"
    root.mkdir(parents=True)
    (root / "train.tsv").write_text("u1\t1 2 3 4\nu2\t5 6 7\nu3\t1 3 5 7 9\nu4\t2 4 6\nu5\t8 9 10\n",
                                    encoding="utf-8")
    (root / "val.tsv").write_text("v1\t" + " ".join(str(i) for i in range(1, 60)) + "\nv2\t3 4 5\n",
                                  encoding="utf-8")
    (root / "test.tsv").write_text("t1\t9 8 7 6\n", encoding="utf-8")
    return tmp_path / "data"


requires_real_data = pytest.mark.skipif(not REAL_DATA.is_file(), reason="needs MMRR_DATA_ROOT with microlens/")

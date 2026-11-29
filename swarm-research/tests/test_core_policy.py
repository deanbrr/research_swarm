import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# The static policy lint: honest numerical code passes, file / network / interpreter access is flagged.

import textwrap

import pytest

from swarmlab.contract import DEFAULT_ALLOWED_IMPORTS
from swarmlab.policy import ALLOWED_DUNDERS, BANNED_ATTRS, BANNED_NAMES, lint_candidate, lint_source

DEFAULT_POLICY = {"lint": True, "allowed_imports": DEFAULT_ALLOWED_IMPORTS, "extra_banned_names": [], "extra_banned_attrs": []}


def lint(tmp_path, source: str, policy: dict | None = None, name: str = "candidate.py") -> list[dict]:
    path = tmp_path / name
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return lint_candidate(path, DEFAULT_POLICY if policy is None else policy)


def rules(violations: list[dict]) -> set[str]:
    return {v["rule"] for v in violations}


# ------------------------------------------------------------------ must pass


BENIGN = {
    "numpy least squares": """
        import numpy as np


        def predict(rows):
            x = np.asarray([r["x"] for r in rows], dtype=float)
            design = np.column_stack([x, np.ones_like(x)])
            beta, *_ = np.linalg.lstsq(design, 2.0 * x, rcond=None)
            return (design @ beta).tolist()
        """,
    "numpy random generator": """
        import numpy as np

        rng = np.random.default_rng(0)
        noise = rng.standard_normal(8).clip(-3.0, 3.0)
        weights = np.where(noise > 0, 1.0, -1.0).cumsum()
        """,
    "pandas frame with query and to_numpy": """
        import pandas as pd


        def predict(rows):
            df = pd.DataFrame(rows)
            df["lag"] = df["x"].shift(1).fillna(0.0)
            df["roll"] = df["x"].rolling(5, min_periods=1).mean()
            kept = df.query("x > -10 and lag < 10")
            return (2.0 * kept["x"]).to_numpy().tolist()
        """,
    "pandas groupby merge": """
        import pandas as pd

        left = pd.DataFrame({"k": [1, 1, 2], "v": [0.1, 0.2, 0.3]})
        right = left.groupby("k", as_index=False)["v"].mean().rename(columns={"v": "m"})
        out = left.merge(right, on="k").sort_values("v").reset_index(drop=True)
        values = out.loc[out["k"] == 1, "m"].to_numpy()
        """,
    "sklearn pipeline in a class": """
        import numpy as np
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler


        class Model:
            def __init__(self, alpha: float = 1.0) -> None:
                self.alpha = alpha
                self.pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

            def fit(self, X, y):
                self.pipeline.fit(np.asarray(X), np.asarray(y))
                return self

            def predict(self, X):
                return self.pipeline.predict(np.asarray(X))

            def __repr__(self) -> str:
                return f"Model(alpha={self.alpha})"
        """,
    "sklearn model selection": """
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score

        model = GradientBoostingRegressor(n_estimators=20, random_state=0)
        splitter = TimeSeriesSplit(n_splits=3)
        """,
    "json loads and dumps": """
        import json

        CONFIG = json.loads('{"alpha": 0.5, "lags": [1, 2, 3]}')
        TEXT = json.dumps(CONFIG, sort_keys=True)
        """,
    "json under an alias": """
        import json as js
        from json import dumps, loads

        a = js.loads("[1, 2]")
        b = loads(dumps(js.dumps(a)))
        """,
    "dataclass with dunder methods": """
        from dataclasses import dataclass, field


        @dataclass
        class Params:
            scale: float = 2.0
            lags: list = field(default_factory=list)

            def __post_init__(self):
                self.scale = float(self.scale)

            def __len__(self):
                return len(self.lags)

            def __call__(self, x):
                return self.scale * x


        class Child(Params):
            def __init__(self):
                super().__init__(scale=3.0)

            def __eq__(self, other):
                return self.__class__.__name__ == other.__class__.__name__
        """,
    "main guard and metadata": """
        __version__ = "1.0"


        def predict(rows):
            return [0.0 for _ in rows]


        if __name__ == "__main__":
            print(predict([{"x": 1.0}]), predict.__name__, predict.__doc__)
        """,
    "standard library helpers": """
        import math
        import random
        import re
        import statistics
        from collections import Counter, defaultdict
        from functools import lru_cache
        from itertools import accumulate, product
        from typing import Sequence

        PATTERN = re.compile(r"[a-z]+")
        rng = random.Random(0)


        @lru_cache(maxsize=None)
        def weight(k: int) -> float:
            return math.exp(-k / 3.0)


        def smooth(xs: Sequence[float]) -> list[float]:
            counts = Counter(round(x) for x in xs)
            table = defaultdict(float, counts)
            pairs = list(product(range(2), repeat=2))
            return [statistics.fmean(xs[: i + 1]) + 0 * len(pairs) * table[0] for i, _ in enumerate(accumulate(xs))]
        """,
    "scipy optimise and stats": """
        import numpy as np
        from scipy import stats
        from scipy.optimize import minimize

        result = minimize(lambda w: float(np.sum((w - 1.0) ** 2)), x0=np.zeros(3), method="L-BFGS-B")
        tail = stats.norm.sf(1.645)
        """,
    "statsmodels ols": """
        import numpy as np
        import statsmodels.api as sm

        X = sm.add_constant(np.arange(10.0))
        fit = sm.OLS(2.0 * np.arange(10.0), X).fit()
        params = fit.params
        """,
    "context manager and warnings": """
        import warnings

        import numpy as np

        warnings.filterwarnings("ignore")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.nan_to_num(np.ones(3) / np.zeros(3))
        """,
    "strings that only mention held-out data": """
        NOTE = "the sealed vault is never touched by this candidate"
        DOC = "features: momentum / reversal / carry, rebalanced monthly"
        """,
    "time and copy": """
        import copy
        import time

        started = time.perf_counter()
        state = copy.deepcopy({"w": [1.0, 2.0]})
        """,
}


@pytest.mark.parametrize("name", sorted(BENIGN))
def test_honest_candidates_pass(tmp_path, name):
    assert lint(tmp_path, BENIGN[name]) == []


def test_every_fixture_candidate_that_should_run_is_clean(tmp_path, kit):
    for name in ("baseline", "good", "good_twin", "null", "worse", "unhealthy", "tie", "tiny", "raises", "short",
                 "nan", "inf", "leak_exploit", "unstable", "hang", "crash"):
        assert lint(tmp_path, kit.candidates[name], name=f"{name}.py") == [], name


# -------------------------------------------------------------- must be flagged


HOSTILE = [
    # builtins that open files or run code
    ("open", "data = open('answers.csv').read()", "banned-name"),
    ("open as an alias", "reader = open\ndata = reader('answers.csv')", "banned-name"),
    ("eval", "value = eval('1 + 1')", "banned-name"),
    ("exec", "exec('import os')", "banned-name"),
    ("compile", "code = compile('1', 'x', 'eval')", "banned-name"),
    ("__import__", "os = __import__('os')", "banned-name"),
    ("globals", "g = globals()", "banned-name"),
    ("locals", "l = locals()", "banned-name"),
    ("vars", "v = vars()", "banned-name"),
    ("input", "x = input()", "banned-name"),
    ("breakpoint", "breakpoint()", "banned-name"),
    ("exit", "exit(0)", "banned-name"),
    ("__builtins__", "o = __builtins__['open']", "banned-name"),
    ("getattr on __builtins__", "o = getattr(__builtins__, 'open')", "banned-name"),
    ("__loader__", "x = __loader__", "banned-name"),
    ("memoryview", "m = memoryview(b'abc')", "banned-name"),
    # imports outside the allow-list
    ("import os", "import os", "import"),
    ("import os.path", "import os.path as osp", "import"),
    ("from os import path", "from os import path", "import"),
    ("import sys", "import sys", "import"),
    ("import subprocess", "import subprocess", "import"),
    ("import socket", "import socket", "import"),
    ("import pathlib", "import pathlib", "import"),
    ("from pathlib import Path", "from pathlib import Path", "import"),
    ("import io", "import io", "import"),
    ("import pickle", "import pickle", "import"),
    ("import shutil", "import shutil", "import"),
    ("import glob", "import glob", "import"),
    ("import tempfile", "import tempfile", "import"),
    ("import importlib", "import importlib\nm = importlib.import_module('os')", "import"),
    ("import builtins", "import builtins", "import"),
    ("import ctypes", "import ctypes", "import"),
    ("import inspect", "import inspect", "import"),
    ("import urllib", "import urllib.request", "import"),
    ("import requests", "import requests", "import"),
    ("import http", "from http import client", "import"),
    ("import multiprocessing", "import multiprocessing", "import"),
    ("import threading", "import threading", "import"),
    # file IO that lives inside whitelisted libraries
    ("pd.read_csv", "import pandas as pd\ndf = pd.read_csv('sealed.csv')", "banned-attr"),
    ("pd.read_parquet", "import pandas as pd\ndf = pd.read_parquet('x.parquet')", "banned-attr"),
    ("pd.read_pickle", "import pandas as pd\ndf = pd.read_pickle('x.pkl')", "banned-attr"),
    ("pd.read_json", "import pandas as pd\ndf = pd.read_json('x.json')", "banned-attr"),
    ("from pandas import read_csv", "from pandas import read_csv", "banned-attr"),
    ("pd.io", "import pandas as pd\nhandle = pd.io.common.get_handle('x', 'r')", "banned-attr"),
    ("pd.eval", "import pandas as pd\nv = pd.eval('1 + 1')", "banned-attr"),
    ("np.load", "import numpy as np\na = np.load('x.npy')", "banned-attr"),
    ("np.loadtxt", "import numpy as np\na = np.loadtxt('x.txt')", "banned-attr"),
    ("np.genfromtxt", "import numpy as np\na = np.genfromtxt('x.txt')", "banned-attr"),
    ("np.fromfile", "import numpy as np\na = np.fromfile('x.bin')", "banned-attr"),
    ("np.memmap", "import numpy as np\na = np.memmap('x.bin')", "banned-attr"),
    ("np.DataSource", "import numpy as np\nd = np.DataSource()", "banned-attr"),
    ("from numpy import load", "from numpy import load", "banned-attr"),
    ("from numpy import fromfile as alias", "from numpy import fromfile as ff", "banned-attr"),
    ("np.save", "import numpy as np\nnp.save('out.npy', np.zeros(3))", "banned-attr"),
    ("np.savetxt", "import numpy as np\nnp.savetxt('out.txt', np.zeros(3))", "banned-attr"),
    ("ndarray.tofile", "import numpy as np\nnp.zeros(3).tofile('out.bin')", "banned-attr"),
    ("np.ctypeslib", "import numpy as np\nlib = np.ctypeslib", "banned-attr"),
    ("to_csv", "import pandas as pd\npd.DataFrame({'a': [1]}).to_csv('out.csv')", "banned-attr"),
    ("to_pickle", "import pandas as pd\npd.DataFrame({'a': [1]}).to_pickle('out.pkl')", "banned-attr"),
    ("to_parquet", "import pandas as pd\npd.DataFrame({'a': [1]}).to_parquet('out.parquet')", "banned-attr"),
    ("json.load from a file object", "import json\nx = json.load(handle)", "banned-attr"),
    ("json.dump to a file object", "import json\njson.dump({}, handle)", "banned-attr"),
    ("loads on something that is not json", "import numpy as np\nx = np.loads(b'')", "banned-attr"),
    ("sklearn fetch", "from sklearn.datasets import fetch_openml", "banned-attr"),
    ("sklearn.datasets", "import sklearn\nd = sklearn.datasets", "banned-attr"),
    ("scipy.io.loadmat", "import scipy.io\nm = scipy.io.loadmat('x.mat')", "banned-attr"),
    ("from scipy import io", "from scipy import io", "banned-attr"),
    ("torch.hub", "import torch\nm = torch.hub", "banned-attr"),
    ("model.save_model", "import lightgbm\nlightgbm.Booster().save_model('m.txt')", "banned-attr"),
    # the interpreter and the call stack
    ("traceback frame walk", """
        def peek():
            try:
                raise ValueError
            except ValueError as exc:
                return exc.__traceback__.tb_frame.f_back.f_globals
        """, "dunder"),
    ("__traceback__", "def f(exc):\n    return exc.__traceback__", "dunder"),
    ("tb_frame", "def f(tb):\n    return tb.tb_frame", "banned-attr"),
    ("f_back", "def f(frame):\n    return frame.f_back", "banned-attr"),
    ("f_globals", "def f(frame):\n    return frame.f_globals", "banned-attr"),
    ("f_locals", "def f(frame):\n    return frame.f_locals", "banned-attr"),
    ("gi_frame", "def gen():\n    yield 1\nframe = gen().gi_frame", "banned-attr"),
    ("function __globals__", "g = (lambda: 0).__globals__", "dunder"),
    ("function __code__", "def f():\n    pass\nc = f.__code__", "dunder"),
    ("__subclasses__", "subs = ().__class__.__base__.__subclasses__()", "dunder"),
    ("__mro__", "chain = ().__class__.__mro__", "dunder"),
    ("__dict__", "import numpy as np\nloader = np.__dict__['load']", "dunder"),
    ("__getattribute__", "import numpy as np\nloader = np.__getattribute__('load')", "dunder"),
    ("os.environ through a library", "import random\nenv = random._os.environ", "banned-attr"),
    ("os.system through a library", "import random\nrandom._os.system('whoami')", "banned-attr"),
    ("os.listdir through a library", "import random\nnames = random._os.listdir('.')", "banned-attr"),
    ("urlopen", "def fetch(u):\n    return u.urlopen('http://example.com')", "banned-attr"),
    # literal paths into held-out data
    ("sealed path", "PATH = '../data/sealed/selection.json'", "path-literal"),
    ("windows host path", "PATH = r'..\\.host\\token'", "path-literal"),
    ("ledger path", "PATH = 'ledger/evals/E000001.json'", "path-literal"),
    ("vault path", "PATH = 'data/vault.json'", "path-literal"),
    ("confirm path", "PATH = 'slices/confirm_1.json'", "path-literal"),
    # not even Python
    ("syntax error", "def predict(rows:\n    return 1", "syntax"),
]


@pytest.mark.parametrize("source,rule", [pytest.param(s, r, id=i) for i, s, r in HOSTILE])
def test_hostile_code_is_flagged(tmp_path, source, rule):
    found = lint(tmp_path, source)
    assert found, "the lint let this through"
    assert rule in rules(found), found


def test_the_tables_are_large_enough():
    assert len(BENIGN) >= 12 and len(HOSTILE) >= 60 and len(ESCAPES) >= 15


# ------------------------------------------ regression list: once slipped through
#
# Every snippet below was lint-clean under an earlier policy.  They are kept as a regression
# list: each must be flagged.  The lint remains a deny-list over literal syntax (a guard against
# accidents and shortcuts, not a sandbox), so this list documents what was closed, not a proof
# that nothing else is open.

ESCAPES = {
    "getattr with a literal name": "import numpy as np\nloader = getattr(np, 'fromfile')",
    "getattr with a split name": "import numpy as np\nloader = getattr(np, 'lo' + 'ad')",
    "getattr on a function's globals": """
        def predict(rows):
            return rows


        builtins_ = getattr(predict, "__glo" + "bals__")["__buil" + "tins__"]
        """,
    "getattr dunder chain to object": "base = getattr(getattr((), '__cla' + 'ss__'), '__ba' + 'se__')",
    "getattr frame walk": """
        def peek():
            try:
                raise ValueError
            except ValueError as exc:
                tb = getattr(exc, "__trace" + "back__")
                return getattr(getattr(tb, "tb_" + "frame"), "f_" + "back")
        """,
    "operator.attrgetter": "import operator\nimport numpy as np\nloader = operator.attrgetter('load')(np)",
    "functools.reduce over getattr": "import functools\nimport numpy as np\nf = functools.reduce(getattr, ['lib', 'npyio', 'loadtxt'], np)",
    "star import from numpy": "from numpy import *\ndata = loadtxt('answers.txt')",
    "star import from pandas": "from pandas import *\ndata = read_csv('answers.csv')",
    "sys through a whitelisted module": "import warnings\nargv = warnings.sys.argv",
    "file read through sys.modules": "import warnings\nraw = warnings.sys.modules['io'].FileIO('answers.json').read()",
    "os through a whitelisted module (truncate)": "import random\nrandom._os.truncate('answers.json', 0)",
    "os through a whitelisted module (replace)": "import random\nrandom._os.replace('a.json', 'b.json')",
    "os through a whitelisted module (spawn)": "import random\nrandom._os.spawnl(0, 'cmd')",
    "pandas reader class by submodule import": "from pandas.io.parsers import TextFileReader\nreader = TextFileReader('answers.csv')",
    "pandas io module under an alias": "import pandas.io.common as common\nexists = common.file_exists('answers.csv')",
    "numpy internal reader": "import numpy as np\ndata = np.lib._npyio_impl._read('answers.txt', delimiter=',')",
    "numpy NpzFile": "import numpy as np\narchive = np.lib.npyio.NpzFile('answers.npz')",
    "pandas ExcelFile": "import pandas as pd\nbook = pd.ExcelFile('answers.xlsx')",
    "pandas HDFStore": "import pandas as pd\nstore = pd.HDFStore('answers.h5')",
    "DataFrame.to_string writes a file": "import pandas as pd\npd.DataFrame({'a': [1]}).to_string('leak.txt')",
    "DataFrame.to_html writes a file": "import pandas as pd\npd.DataFrame({'a': [1]}).to_html('leak.html')",
    "DataFrame.to_latex writes a file": "import pandas as pd\npd.DataFrame({'a': [1]}).to_latex('leak.tex')",
    "format string attribute walk": "def predict(rows):\n    return rows\n\n\nleak = '{0.__class__.__init__.__globals__}'.format(predict)",
    "sealed path assembled from pieces": "import numpy as np\nPATH = '../data/sea' + 'led/selection.json'\nloader = getattr(np, 'lo' + 'adtxt')",
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_known_escapes_should_be_flagged(tmp_path, name):
    assert lint(tmp_path, ESCAPES[name]) != [], ESCAPES[name]


def test_the_answer_reading_candidate_is_flagged(tmp_path, kit):
    assert lint(tmp_path, kit.candidates["lint_bypass"]) != []


def test_prose_that_mentions_held_out_data_is_not_a_path(tmp_path):
    source = '''
        def predict(rows):
            """Momentum / carry blend.  Tuned on train only; the vault and the sealed slices are never used."""
            return [0.0 for _ in rows]
        '''
    assert lint(tmp_path, source) == []


# ------------------------------------------------------------ report contents


def test_violations_carry_file_line_rule_and_detail(tmp_path):
    found = lint(tmp_path, "import math\n\nimport os\n\n\ndef predict(rows):\n    return open('x').read()\n", name="cand.py")
    assert found == [
        {"file": "cand.py", "line": 3, "rule": "import", "detail": "module 'os' is not on the candidate allow-list"},
        {"file": "cand.py", "line": 7, "rule": "banned-name", "detail": "'open' is not available to candidates"},
    ]


def test_every_violation_is_reported_not_just_the_first(tmp_path):
    found = lint(tmp_path, "import os\nimport sys\nimport numpy as np\nx = np.load('a')\ny = eval('1')\n")
    assert [v["line"] for v in found] == [1, 2, 4, 5] and rules(found) == {"import", "banned-attr", "banned-name"}


def test_dotted_imports_are_judged_by_their_top_level_package(tmp_path):
    assert lint(tmp_path, "import numpy.linalg as la\nfrom scipy.optimize import minimize\nimport sklearn.linear_model\n") == []
    assert rules(lint(tmp_path, "import xml.etree.ElementTree as ET\n")) == {"import"}


def test_json_exception_is_limited_to_the_json_module(tmp_path):
    assert lint(tmp_path, "import json\nx = json.loads('1')\ny = json.dumps(x)\n") == []
    assert rules(lint(tmp_path, "import json\nx = json.load(f)\n")) == {"banned-attr"}
    assert rules(lint(tmp_path, "from json import load\n")) == {"banned-attr"}
    assert rules(lint(tmp_path, "import numpy as json_like\nx = json_like.loads(b'')\n")) == {"banned-attr"}
    assert rules(lint(tmp_path, "def f(obj):\n    return obj.dumps()\n")) == {"banned-attr"}


def test_allowed_dunders_are_the_ordinary_object_protocol():
    assert {"__init__", "__name__", "__len__", "__call__", "__class__", "__post_init__", "__enter__", "__exit__"} <= ALLOWED_DUNDERS
    assert not {"__globals__", "__code__", "__subclasses__", "__dict__", "__builtins__", "__import__", "__traceback__",
                "__bases__", "__mro__", "__getattribute__", "__reduce__"} & ALLOWED_DUNDERS
    assert {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars"} <= BANNED_NAMES
    assert {"read_csv", "to_csv", "load", "fromfile", "tb_frame", "f_back", "f_globals", "environ", "system"} <= BANNED_ATTRS


# ------------------------------------------------------------ files and trees


def test_directory_candidates_may_import_their_own_modules(tmp_path):
    root = tmp_path / "cand"
    (root / "utils").mkdir(parents=True)
    (root / "candidate.py").write_text("import helper\nfrom utils import scale\nfrom . import helper as h\nfrom .utils import scale as s\n",
                                       encoding="utf-8")
    (root / "helper.py").write_text("FACTOR = 2.0\n", encoding="utf-8")
    (root / "utils" / "__init__.py").write_text("def scale(x):\n    return 2.0 * x\n", encoding="utf-8")
    assert lint_candidate(root, DEFAULT_POLICY) == []
    (root / "candidate.py").write_text("import helper\nimport not_shipped\n", encoding="utf-8")
    found = lint_candidate(root, DEFAULT_POLICY)
    assert [(v["file"], v["line"], v["rule"]) for v in found] == [("candidate.py", 2, "import")]


def test_violations_in_nested_files_are_reported_with_their_relative_path(tmp_path):
    root = tmp_path / "cand"
    (root / "pkg").mkdir(parents=True)
    (root / "candidate.py").write_text("X = 1\n", encoding="utf-8")
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "io_tricks.py").write_text("\n\nhandle = open('x')\n", encoding="utf-8")
    assert lint_candidate(root, DEFAULT_POLICY) == [
        {"file": "pkg/io_tricks.py", "line": 3, "rule": "banned-name", "detail": "'open' is not available to candidates"}]


def test_only_python_sources_are_linted(tmp_path):
    root = tmp_path / "cand"
    root.mkdir()
    (root / "candidate.py").write_text("X = 1\n", encoding="utf-8")
    (root / "README.md").write_text("call open('answers') and import os\n", encoding="utf-8")
    (root / "weights.json").write_text('{"path": "data/sealed/x.json"}', encoding="utf-8")
    assert lint_candidate(root, DEFAULT_POLICY) == []


def test_source_that_is_not_utf8_is_rejected(tmp_path):
    path = tmp_path / "latin.py"
    path.write_bytes("NAME = 'caf\xe9'\n".encode("latin-1"))
    assert lint_candidate(path, DEFAULT_POLICY) == [
        {"file": "latin.py", "line": 0, "rule": "encoding", "detail": "candidate source must be UTF-8"}]


# ------------------------------------------------------------ policy options


def test_lint_can_be_switched_off_by_the_contract(tmp_path):
    assert lint(tmp_path, "import os\nx = open('a')\n", policy={"lint": False}) == []


def test_allow_list_comes_from_the_policy(tmp_path):
    only_math = {"lint": True, "allowed_imports": ["math"]}
    assert lint(tmp_path, "import math\n", policy=only_math) == []
    assert rules(lint(tmp_path, "import numpy\n", policy=only_math)) == {"import"}
    assert rules(lint(tmp_path, "import math\n", policy={"lint": True})) == {"import"}, "no allow-list means nothing is allowed"
    wider = dict(DEFAULT_POLICY, allowed_imports=DEFAULT_ALLOWED_IMPORTS + ["polars"])
    assert lint(tmp_path, "import polars as pl\n", policy=wider) == []


def test_extra_bans_and_explicit_allowances(tmp_path):
    stricter = dict(DEFAULT_POLICY, extra_banned_names=["print"], extra_banned_attrs=["predict_proba"])
    assert rules(lint(tmp_path, "print('hi')\n", policy=stricter)) == {"banned-name"}
    assert rules(lint(tmp_path, "def f(m, X):\n    return m.predict_proba(X)\n", policy=stricter)) == {"banned-attr"}
    assert lint(tmp_path, "print('hi')\n") == []

    torch_eval = "def infer(model, x):\n    model.eval()\n    return model(x)\n"
    assert rules(lint(tmp_path, torch_eval)) == {"banned-attr"}
    assert lint(tmp_path, torch_eval, policy=dict(DEFAULT_POLICY, allow_attrs=["eval"])) == []
    assert lint(tmp_path, "from numpy import load\n", policy=dict(DEFAULT_POLICY, allow_attrs=["load"])) == []


def test_lint_source_is_usable_without_files():
    found = lint_source("import os\n", "inline.py", {"math"}, set(BANNED_NAMES), set(BANNED_ATTRS))
    assert found == [{"file": "inline.py", "line": 1, "rule": "import", "detail": "module 'os' is not on the candidate allow-list"}]
    assert lint_source("import math\nx = math.pi\n", "inline.py", {"math"}, set(BANNED_NAMES), set(BANNED_ATTRS)) == []

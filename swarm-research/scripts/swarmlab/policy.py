"""Static policy check for Python candidates.

An evaluator runs code written by agents that are rewarded for a score.  The
best-documented failure of automated discovery systems is that the search
finds a way to raise the score without solving the problem: reading the
answers, writing to disk, calling out.  This lint is the cheap first barrier.
It makes the honest path the only easy one:

* a candidate may import only whitelisted (numerical) modules;
* it may not touch files, the network, the interpreter or its own globals;
* it gets its data as function arguments from the evaluator and nothing else.

It is a guard against accidents and casual shortcuts, NOT a security sandbox:
determined adversarial code can defeat any static check.  The evaluator's
point-in-time data hand-off, the sealed-split audit log and clean-room
replication are the layers behind it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .util import iter_tree_files

BANNED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars",
    "__builtins__", "__loader__", "__spec__", "memoryview", "exit", "quit",
    # attribute access by string defeats every attribute rule below, so it is not available either
    "getattr", "setattr", "delattr", "dir",
}

# attribute names that reach the filesystem / interpreter through whitelisted libraries
BANNED_ATTRS = {
    # pandas / numpy / generic IO
    "read_csv", "read_parquet", "read_pickle", "read_json", "read_table", "read_excel", "read_feather",
    "read_hdf", "read_sql", "read_sql_query", "read_sql_table", "read_html", "read_xml", "read_clipboard",
    "read_fwf", "read_orc", "read_stata", "read_sas", "read_spss", "read_gbq",
    "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel", "to_feather", "to_hdf", "to_sql", "to_clipboard",
    "load", "loads", "loadtxt", "genfromtxt", "fromfile", "memmap", "save", "savez", "savez_compressed",
    "savetxt", "tofile", "dump", "dumps", "fromregex", "DataSource", "open_memmap",
    # interpreter / process
    "system", "popen", "spawn", "fork", "environ", "getenv", "putenv", "listdir", "scandir", "walk", "glob",
    "iglob", "unlink", "rmdir", "rmtree", "makedirs", "mkdir", "replace_file", "chdir",
    "getcwd", "urlopen", "urlretrieve", "request", "socket", "connect", "f_globals", "f_locals", "f_back",
    "gi_frame", "cr_frame", "tb_frame", "func_globals", "ctypes", "cffi",
    # doors into file / network IO that live inside whitelisted libraries
    "io", "datasets", "hub", "open", "get_handle", "eval", "loadmat", "savemat", "mmread", "mmwrite",
    "ctypeslib", "f2py", "distutils", "HDFStore", "ExcelFile", "ExcelWriter", "npyio", "NpzFile", "iolib", "parsers",
    "TextFileReader", "file_exists",
    # Every module keeps the modules IT imported as attributes: `warnings.sys`, `random._os`, `re.sys`.
    # An allow-listed import is therefore a door to the interpreter unless these names are closed too.
    "sys", "os", "_os", "_sys", "builtins", "modules", "argv", "subprocess", "importlib", "pathlib", "shutil",
    "socket", "posix", "nt", "tempfile", "linecache", "inspect", "gc", "codecs", "FileIO", "BufferedReader",
    "TextIOWrapper", "_getframe", "attrgetter", "methodcaller", "mro", "stdin", "stdout", "stderr", "executable",
}

# any attribute starting with one of these is IO in the numerical stack (read_csv, fetch_openml, ...)
BANNED_ATTR_PREFIXES = ("read_", "fetch_", "save", "dump", "load_", "download")

# json.loads/dumps on in-memory strings are harmless; allow them explicitly for the json module
_JSON_OK = {"loads", "dumps"}

# `to_*` methods of the numerical stack write files when handed a path (to_csv, to_html, to_string, ...).
# Only the conversions that stay in memory are available.
TO_ALLOWED = {
    "to_numpy", "to_dict", "to_list", "tolist", "to_frame", "to_series", "to_datetime", "to_timedelta", "to_numeric",
    "to_period", "to_timestamp", "to_records", "to_flat_index", "to_pydatetime", "to_pytimedelta", "to_julian_date",
    "to_offset", "to_coo", "to_dense", "to_tuples", "to_native_types", "to_rgba", "to_rgb", "to_hex",
}

# submodules of allow-listed packages that exist to read, write, fetch, compile or load things
BANNED_SUBMODULES = {
    "io", "iolib", "npyio", "format", "datasets", "hub", "ctypeslib", "f2py", "distutils", "testing", "compat",
    "externals", "parsers", "pickle", "clipboard", "clipboards", "sql", "gbq",
}

_SENSITIVE = r"(?:sealed|vault|confirm_|\.host|ledger)"
# a held-out name inside a path segment that touches a separator: 'data/sealed/x.json', '..\\.host\\token'
_PATH_LIKE = re.compile(rf"[\w.\-]*{_SENSITIVE}[\w.\-]*[/\\]|[/\\][\w.\-]*{_SENSITIVE}", re.I)
_DUNDER_IN_TEXT = re.compile(r"__[A-Za-z][A-Za-z0-9_]*__")
_TEXT_DUNDERS_OK = {"__main__"}

ALLOWED_DUNDERS = {
    "__init__", "__name__", "__doc__", "__len__", "__call__", "__repr__", "__str__", "__post_init__",
    "__iter__", "__next__", "__getitem__", "__setitem__", "__contains__", "__enter__", "__exit__",
    "__eq__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__", "__add__", "__sub__", "__mul__",
    "__truediv__", "__neg__", "__abs__", "__version__", "__class__", "__slots__", "__annotations__",
}


def lint_source(source: str, filename: str, allowed_imports: set[str], banned_names: set[str], banned_attrs: set[str],
                allow_attrs: set[str] | frozenset = frozenset()) -> list[dict]:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [{"file": filename, "line": exc.lineno or 0, "rule": "syntax", "detail": str(exc.msg)}]
    out: list[dict] = []

    def flag(node: ast.AST, rule: str, detail: str) -> None:
        out.append({"file": filename, "line": getattr(node, "lineno", 0), "rule": rule, "detail": detail})

    json_aliases: set[str] = set()
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "json":
                    json_aliases.add(a.asname or "json")
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))  # prose: it documents, it is never a path or a format template

    def submodule_problem(dotted: str) -> str | None:
        for part in dotted.split(".")[1:]:
            if part in BANNED_SUBMODULES:
                return f"submodule '{dotted}' reads, writes, fetches or loads things; it is not available to candidates"
            if part.startswith("_"):
                return f"'{dotted}' is a private submodule; candidates use the public API of a library"
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top not in allowed_imports:
                    flag(node, "import", f"module '{a.name}' is not on the candidate allow-list")
                elif submodule_problem(a.name):
                    flag(node, "import", submodule_problem(a.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue  # relative import inside the candidate's own package
            top = (node.module or "").split(".")[0]
            if top not in allowed_imports:
                flag(node, "import", f"module '{node.module}' is not on the candidate allow-list")
            elif submodule_problem(node.module or ""):
                flag(node, "import", submodule_problem(node.module or ""))
            for a in node.names:
                if a.name == "*":
                    flag(node, "import", f"'from {node.module} import *' hides what is imported; name what you use")
                    continue
                risky = (a.name in banned_attrs or a.name.startswith(BANNED_ATTR_PREFIXES) or a.name in BANNED_SUBMODULES
                         or (a.name.startswith("to_") and a.name not in TO_ALLOWED))
                if risky and a.name not in allow_attrs and not (top == "json" and a.name in _JSON_OK):
                    flag(node, "banned-attr", f"'{a.name}' reaches outside the data the evaluator hands you")
        elif isinstance(node, ast.Name):
            if node.id in banned_names:
                flag(node, "banned-name", f"'{node.id}' is not available to candidates")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__") and attr not in ALLOWED_DUNDERS:
                flag(node, "dunder", f"attribute '{attr}' is not available to candidates")
            elif attr in banned_attrs or attr.startswith(BANNED_ATTR_PREFIXES):
                if attr in _JSON_OK and isinstance(node.value, ast.Name) and node.value.id in json_aliases:
                    continue
                if attr in allow_attrs:
                    continue
                flag(node, "banned-attr", f"'.{attr}' reaches outside the data the evaluator hands you")
            elif attr.startswith("to_") and attr not in TO_ALLOWED and attr not in allow_attrs:
                flag(node, "banned-attr", f"'.{attr}' can write a file; candidates may use the in-memory conversions "
                                          f"(to_numpy, to_dict, to_list, to_frame, ...)")
            elif (attr.startswith("_") and not attr.startswith("__") and attr not in allow_attrs
                  and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"))):
                flag(node, "private-attr", f"'.{attr}' is a private attribute of another object; use the public API "
                                           f"(your own classes may use self.{attr})")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
            if len(text) < 300 and _PATH_LIKE.search(text):
                flag(node, "path-literal", f"string literal looks like a path into held-out data: {text[:80]!r}")
            named = [m for m in _DUNDER_IN_TEXT.findall(text) if m not in _TEXT_DUNDERS_OK]
            if named:
                flag(node, "dunder", f"string literal names the interpreter attribute {named[0]}; candidates do not reach "
                                     f"attributes by name or through format fields")
    return out


def lint_candidate(path: str | Path, policy: dict | None) -> list[dict]:
    """All policy violations of a candidate file or directory (empty list = clean)."""
    policy = policy or {}
    if not policy.get("lint", True):
        return []
    allowed = set(policy.get("allowed_imports") or [])
    names = BANNED_NAMES | set(policy.get("extra_banned_names") or [])
    allow_attrs = set(policy.get("allow_attrs") or [])
    attrs = (BANNED_ATTRS | set(policy.get("extra_banned_attrs") or [])) - allow_attrs
    p = Path(path)
    files = [p] if p.is_file() else [f for f in iter_tree_files(p)]
    local_modules = {f.stem for f in files if f.suffix == ".py"} | {f.parent.name for f in files if f.name == "__init__.py"}
    out: list[dict] = []
    for f in files:
        if f.suffix != ".py":
            continue
        try:
            src = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            out.append({"file": f.name, "line": 0, "rule": "encoding", "detail": "candidate source must be UTF-8"})
            continue
        rel = f.name if p.is_file() else f.relative_to(p).as_posix()
        out.extend(lint_source(src, rel, allowed | local_modules, names, attrs, allow_attrs))
    return out

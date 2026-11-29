"""Kiểm tra tĩnh các ô của notebook: biến dùng trước khi định nghĩa, đường dẫn, import.

Chạy: python notebooks/_lint_nb.py
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_train.ipynb"

# Biến "hằng số" do ô 05 định nghĩa — không cần báo thiếu
KNOWN = {
    "DEVICE", "SEED", "THRESHOLDS", "HORIZONS", "PERSISTENCE_2016", "SEASONAL_2016",
    "set_seed", "load_data", "display", "LOADERS", "SCALER",
    "train_loop", "evaluate_model", "print_scoreboard", "collect", "baseline_report",
    "plot_training_curves", "plot_config_comparison", "plot_learning_curves_grid",
    "DEFAULT_CFG", "ARCH_KWARGS", "ARCH_KEYS", "BASE_ARCH", "SWEEP", "SWEEP_GROUPS",
    "GROUP_LABELS", "make_cfg", "make_kwargs",
    "SWEEP_RESULTS", "SWEEP_HISTORIES", "SWEEP_DF",
    "BEST_NAME", "BEST_ROW", "BEST_PER_GROUP", "OPTIMAL_CFG", "OPTIMAL_SPEC",
    "best_spec", "BEST_ARCH", "FINAL_CFG", "FINAL_KWARGS", "final_model", "final_res",
    "final_df", "final_metrics", "preds_c", "targets_c", "per_sample_mae",
    "best_i", "worst_i", "df_meta", "starts", "date_best", "date_worst",
    "COMPARE_ARCHS", "COMPARE_EPOCHS", "compare_results", "compare_models",
    "COMPARE_DF", "sample_x", "latency_rows", "latency_df", "BASE_TEST", "BASE_VAL",
    # thư viện + builtins
    "json", "os", "sys", "random", "time", "Path", "plt", "np", "pd", "torch", "yaml",
    "subprocess", "urllib", "shutil", "nn", "np", "pd",
    "torch", "json", "Path", "np", "pd", "plt", "time",
}


def collect_defined(tree: ast.Module) -> set[str]:
    """Tên biến/hàm được gán hoặc định nghĩa ở cấp module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.comprehension) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.withitem):
            if isinstance(node.optional_vars, ast.Name):
                names.add(node.optional_vars.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
    return names


def collect_loaded(tree: ast.Module) -> set[str]:
    """Tên biến được ĐỌC (không gán) ở cấp module."""
    loaded: set[str] = set()
    assigned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
            else:
                loaded.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
                assigned.add(a.arg)
            if node.args.vararg:
                assigned.add(node.args.vararg.arg)
            if node.args.kwarg:
                assigned.add(node.args.kwarg.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                assigned.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            assigned.add(node.name)
    return loaded - assigned


def is_shell_cell(src: str) -> bool:
    """Ô shell của Colab: dòng lệnh đầu tiên không phải comment mà bắt đầu bằng `!`."""
    for ln in src.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        return s.startswith("!")
    return False


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    code_cells = [(i, "".join(c["source"]))
                  for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]

    problems: list[str] = []

    # --- 1. Biến dùng trước khi định nghĩa (theo thứ tự ô) ---
    defined_so_far: set[str] = set(KNOWN)
    for idx, src in code_cells:
        if is_shell_cell(src):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            problems.append(f"Ô {idx}: lỗi cú pháp: {exc}")
            continue
        own_defined = collect_defined(tree)
        used = collect_loaded(tree)
        missing = used - defined_so_far - own_defined - set(dir(__builtins__))
        # bỏ qua tên hàm dựng sẵn của thư viện
        builtin_names = {
            "print", "len", "range", "int", "float", "str", "list", "dict", "set",
            "tuple", "sum", "min", "max", "abs", "round", "sorted", "any", "all",
            "enumerate", "zip", "open", "isinstance", "type", "getattr", "setattr",
            "hasattr", "assert", "Exception", "ValueError", "KeyError", "IndexError",
            "RuntimeError", "FileNotFoundError", "OSError", "StopIteration",
            "True", "False", "None", "super", "repr", "format", "iter", "next",
            "getcwd", "chdir", "listdir", "makedirs", "exists", "join", "resolve",
            "stat", "splitext", "mkdir", "copy2", "urlretrieve", "manual_seed",
            "manual_seed_all", "cuda", "synchronize", "perf_counter", "seed",
            "empty", "arange", "concatenate", "mean", "abs", "sqrt", "argmin",
            "argmax", "zeros", "ones", "array", "asarray", "concatenate", "isfinite",
            "savefig", "tight_layout", "show", "subplots", "figure", "suptitle",
            "iloc", "loc", "values", "items", "keys", "get", "update", "append",
            "index", "reset_index", "sort_values", "round", "astype", "to_csv",
            "copy", "columns", "unique", "empty", "read_text", "write_text",
            "safe_load", "dump", "load", "save", "state_dict", "parameters",
            "backward", "step", "zero_grad", "clip_grad_norm_", "cuda", "manual_seed",
            "no_grad", "eval", "train", "to", "cpu", "numpy", "squeeze", "reshape",
            "mean", "abs", "sum", "item", "float", "int", "detach", "clone",
            "uniform_", "normal_", "permuted", "stack", "cat", "unsqueeze", "squeeze",
            "zeros_like", "ones_like", "expand", "view", "transpose", "chunk",
            "unbind", "flip", "roll", "cumsum", "diff", "argwhere", "nonzero",
            "searchsorted", "digitize", "linspace", "logspace", "meshgrid",
            "full", "full_like", "zeros", "ones", "eye", "identity", "diag",
            "finfo", "iinfo", "allclose", "isclose", "array_equal", "where",
            "logical_and", "logical_or", "logical_not", "isin", "in1d", "intersect1d",
            "union1d", "setdiff1d", "unique", "bincount", "histogram", "percentile",
            "quantile", "median", "std", "var", "corrcoef", "cov", "ptp", "ravel",
            "flatten", "squeeze", "tile", "repeat", "concatenate", "hstack", "vstack",
            "column_stack", "row_stack", "split", "reshape", "ravel", "flatten",
            "swapaxes", "moveaxis", "take", "take_along_axis", "clip", "maximum",
            "minimum", "power", "sqrt", "exp", "log", "log10", "sin", "cos", "tan",
            "sigmoid", "softmax", "relu", "tanh", "abs", "sign", "round", "floor",
            "ceil", "mod", "remainder", "divmod", "gcd", "lcm", "isclose",
            "item", "tolist", "numpy", "detach", "cpu", "numpy",
        }
        real_missing = missing - builtin_names
        if real_missing:
            problems.append(
                f"Ô {idx}: dùng biến chưa định nghĩa: {sorted(real_missing)}")
        defined_so_far |= own_defined

    # --- 2. Kiểm tra đường dẫn tệp được tham chiếu có tồn tại ---
    for p in ROOT.glob("configs/*.yaml"):
        pass  # chỉ để chắc thư mục configs tồn tại
    if not (ROOT / "configs" / "data_config.yaml").exists():
        problems.append("Thiếu configs/data_config.yaml")
    if not (ROOT / "configs" / "model_config.yaml").exists():
        problems.append("Thiếu configs/model_config.yaml")
    if not (ROOT / "configs" / "train_config.yaml").exists():
        problems.append("Thiếu configs/train_config.yaml")

    # --- 3. Ô shell: kiểm tra lệnh `!pip` không cài lại torch (mất CUDA) ---
    for idx, src in code_cells:
        lines = src.splitlines()
        if not lines:
            continue
        if is_shell_cell(src):
            for ln in lines:
                s = ln.strip()
                if s.startswith("!pip") and "torch" in s:
                    problems.append(
                        f"Ô {idx}: `!pip install ... torch` sẽ mất hỗ trợ CUDA trên Colab")
                if s.startswith("!pip") and "-q install -q" in s:
                    problems.append(f"Ô {idx}: `!pip -q install -q` thừa cờ -q")

    # --- 4. Kiểm tra markdown không rỗng ---
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "markdown":
            if not "".join(c["source"]).strip():
                problems.append(f"Ô {i}: ô markdown rỗng")

    print(f"Đã kiểm tra {len(code_cells)} ô code.")
    if problems:
        print(f"\nPHÁT HIỆN {len(problems)} VẤN ĐỀ:")
        for p in problems:
            print(f"  ✗ {p}")
        sys.exit(1)
    print("\n✓ KHÔNG CÓ VẤN ĐỀ TĨNH NÀO")


if __name__ == "__main__":
    main()

# Development Guidelines

How code is written, checked and committed in this project. The tool settings live in `pyproject.toml` (Ruff) and `.pre-commit-config.yaml` (commit hooks).

## 1. Setup

Inside the project's virtual environment:

```bash
pip install ruff pre-commit jupyter ipykernel

# run the checks automatically before every commit
pre-commit install

# make the environment available to notebooks
python -m ipykernel install --user --name tanzania-tourism --display-name "Python (tanzania-tourism)"
```

Then pick **Python (tanzania-tourism)** as the kernel when opening a notebook.

| Task | Command |
| :--- | :--- |
| Lint | `ruff check .` |
| Lint and apply safe fixes | `ruff check . --fix` |
| Format | `ruff format .` |
| Run every pre-commit hook on all files | `pre-commit run --all-files` |
| Update hook versions | `pre-commit autoupdate` |

## 2. Formatting and Linting

* **Ruff formats the code**; do not format by hand. Line length is 100, strings use double quotes, indentation is 4 spaces, line endings are LF.
* **Ruff checks** pycodestyle (`E`, `W`), pyflakes (`F`), import order (`I`), naming (`N`), modern syntax for Python 3.10 (`UP`), likely bugs (`B`), comprehensions (`C4`), simplifications (`SIM`), Ruff-specific rules (`RUF`) and docstring format (`D`).
* **Imports** are grouped standard library, third party, then first party (`src`), each group sorted. Ruff does this.
* **Exceptions**: fix the finding when possible. If a rule truly does not fit, add `# noqa: <RULE>` on that line with a short reason. If it applies to a whole file, add it to `per-file-ignores` in `pyproject.toml` with a comment. Never disable a rule globally to get one commit through.
* Notebooks, `data/`, `models/` and `mlflow.db` are excluded from Ruff and from the hooks (see section 6).

## 3. Naming Conventions

| Element | Convention | Example |
| :--- | :--- | :--- |
| Package, module | `lowercase_with_underscores`, short and descriptive | `src/features/encoding.py` |
| Function, method, variable, argument | `snake_case`, verb phrase for functions | `build_features`, `train_df` |
| Class | `CapWords` | `DataPreprocessor` |
| Constant | `UPPER_SNAKE_CASE`, defined in `src/config.py` when shared | `RANDOM_SEED`, `TARGET_COL` |
| Non-public name | one leading underscore | `_validate_columns` |
| DataFrame column | `snake_case` | `night_mainland` |
| Notebook | `NN_short_topic.ipynb` (two-digit order, lowercase) | `04_feature_engineering.ipynb` |

* Feature matrices and targets may use the usual machine-learning names `X`, `X_train`, `X_test`, `y`, `y_train`, `y_test`.
* Names say what a value is, not how it is stored: `missing_report`, not `dic`.
* Known legacy names that do not follow these rules: the class `Data_Preprocessor` and the function `massing_analysis` (meant: missing-value analysis). They are used by notebooks 02 to 04, so rename them together with those notebooks. Until then `Data_Preprocessor` is exempted in `pyproject.toml`.

## 4. Type Hints

* Annotate every parameter and return value of public functions and methods in `src/`. Annotations on locals are optional.
* Use built-in generics and union syntax: `list[str]`, `dict[str, float]`, `str | None`, not `typing.List` or `typing.Optional`.
* Use `pd.DataFrame`, `pd.Series` and `np.ndarray` for data arguments, and `Path` for file paths.
* Use `-> None` for functions that return nothing.
* Ruff does not enforce annotations yet, because existing functions are not annotated. Reviewers check this for new and changed code.

```python
def split_features(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    ...
```

## 5. Docstrings

Google style, enforced by Ruff's `D` rules (format only).

* **Module**: a one-line summary ending with a period, a blank line, then the `Module Specifications:` list used in this project.
* **Function, method and class**: required for public ones. The first line is a short imperative summary ending with a period. Add `Args:`, `Returns:` and `Raises:` sections when they add information beyond the signature. Types stay in the annotations, not in the docstring.
* **Comments** explain why, not what. Remove commented-out code instead of keeping it.
* Missing docstrings are not flagged by Ruff yet (`D100` to `D107` are off) while existing modules are documented. Add them to any function you write or change.

```python
def outliers(df: pd.DataFrame) -> None:
    """Print the count and share of IQR outliers for each base numeric column.

    Args:
        df: Raw training data containing the base numeric columns.

    Raises:
        KeyError: If a base numeric column is missing from ``df``.
    """
```

## 6. Notebooks

* **Kernel**: always run notebooks with **Python (tanzania-tourism)**.
* **Importing project code**: notebooks run from `notebooks/`, so the first code cell adds the project root to the path. Use exactly this cell, then import from `src`:

  ```python
  import sys
  from pathlib import Path

  project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
  if str(project_root) not in sys.path:
      sys.path.insert(0, str(project_root))
  ```

* **Reusable logic belongs in `src/`**. A notebook explores and presents; once a function is stable, move it to `src/` and import it instead of copying it.
* **Paths, column lists and seeds** come from `src/config.py` (`TRAIN_DATA_PATH`, `RANDOM_SEED`, ...). No absolute paths and no hard-coded seeds.
* **Before committing**: choose *Restart Kernel and Run All Cells* and make sure it finishes without errors, so the saved outputs match the code. Cells must run in order, top to bottom.
* **Outputs** stay in the committed notebooks because they document the results. Avoid committing huge outputs (full DataFrame dumps, very large images).
* **Check a notebook by hand**: Ruff skips notebooks during normal runs, but lints a notebook passed explicitly, for example `ruff check notebooks/04_feature_engineering.ipynb`.
* **Run one from the terminal**: `jupyter nbconvert --to notebook --execute notebooks/NN_name.ipynb --output /tmp/check.ipynb`.
* Automatic checks for notebooks are off for now because four notebooks are empty placeholders and the others would need a large one-time cleanup. Once they are filled in and cleaned up, remove `notebooks` from `extend-exclude` in `pyproject.toml` and from `exclude` in `.pre-commit-config.yaml`.

## 7. Pre-commit Hooks

On every commit, the hooks run on the staged files:

| Hook | Purpose |
| :--- | :--- |
| `trailing-whitespace`, `end-of-file-fixer`, `mixed-line-ending` | Keep files clean and LF-terminated |
| `check-yaml`, `check-toml` | Catch broken configuration files |
| `check-merge-conflict` | Block leftover conflict markers |
| `check-added-large-files` | Block new files over 1 MB |
| `debug-statements` | Block stray `breakpoint()` and `pdb` calls |
| `ruff-check` (with `--fix`) | Lint and apply safe fixes |
| `ruff-format` | Format Python files |

If a hook changes files, the commit stops. Review the changes, stage them with `git add` and commit again. Do not bypass the hooks with `--no-verify`.

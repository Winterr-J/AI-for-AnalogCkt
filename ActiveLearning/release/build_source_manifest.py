"""Static M4 inventory only: no project import, simulator, provider or AL call.

This is a conservative import closure including conditional/legacy imports,
not a proof of runtime reachability. Per-circuit dynamic resources need their
own verified preparation receipt. Outputs stay beside this audit script.
"""

import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def git(*args):
    result = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}",
                             "--no-optional-locks", *args], cwd=ROOT, capture_output=True, check=True)
    return result.stdout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output_dir=None):
    out = OUT if output_dir is None else Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tracked = set(git("ls-files", "-z").decode().split("\0"))
    changed = set(git("diff", "--name-only", "-z", "HEAD").decode().split("\0"))
    reasons, pending, done = defaultdict(set), [], set()
    external, dynamic, errors = set(), [], []

    def add(path, reason):
        path = Path(path)
        if path.is_file() and path.resolve().is_relative_to(ROOT):
            name = path.relative_to(ROOT).as_posix()
            reasons[name].add(reason)
            if name not in done and path.suffix == ".py":
                pending.append(name)

    def module(name, reason):
        if name.split(".")[0] in {"stage_a", "stage_b"}:
            name = "param_extraction." + name
        base = ROOT.joinpath(*name.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            add(path, reason)
        # Importing submodules also executes their parent package initializers.
        for parent in base.parents:
            if parent == ROOT or not parent.is_relative_to(ROOT):
                break
            add(parent / "__init__.py", "parent package: " + name)

    for folder in ("simplified", "inverse_design", "real_evaluation", "release"):
        for path in (ROOT / "ActiveLearning" / folder).glob("*.py"):
            add(path, "M4 seed")
    for name in ("main", "active_learning", "experiment_logging", "onboarding.runtime_provider",
                 "onboarding.auto_config", "onboarding.models", "common.mmr", "d0_initialization",
                 "profiling", "focused_profiling", "InitializeD0.sampling.initial_sampler",
                 "InitializeD0.validation.parameter_validator", "batch_runner_v2.simplified",
                 "batch_runner_v2.simplified_child"):
        module("ActiveLearning." + name, "M4 seed / source-loaded geometry")
    # Freeze the previously required offline regression sources and their
    # conservative imports so the release can repeat its own validation.
    for name in (
        'ActiveLearning.tests.test_simplified_production',
        'ActiveLearning.tests.test_simplified_orchestrator',
        'ActiveLearning.tests.test_simplified_candidate_bank',
        'ActiveLearning.tests.test_simplified_candidate_selector',
        'tests.test_mmr', 'tests.test_mmr_incremental', 'tests.test_batch_runner_v2',
        'tests.test_batch_runner_v2_b2a', 'tests.test_active_learning',
        'ActiveLearning.tests.test_source_release',
    ):
        module(name, 'release offline regression')
    add(ROOT/'ActiveLearning/release/release_files.json', 'explicit release whitelist')
    add(ROOT/'ActiveLearning/release/README.md', 'release verification instructions')
    add(ROOT/'requirements-server.txt', 'existing server dependency specification')
    while pending:
        name = pending.pop()
        if name in done:
            continue
        done.add(name)
        path = ROOT / name
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append({"path": name, "error": str(error)})
            continue
        dotted = name[:-3].replace("/", ".")
        package = dotted.rsplit(".", 1)[0]
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    prefix = ".".join(parts[:len(parts)-node.level+1])
                    base = ".".join(p for p in (prefix, node.module) if p)
                else:
                    base = node.module or ""
                targets = [base, *[base + "." + a.name for a in node.names if a.name != "*"]]
            for target in targets:
                top = target.split(".")[0]
                if top in {"stage_a", "stage_b"} or (ROOT / top).is_dir() or (ROOT / (top + ".py")).is_file():
                    module(target, f"static import {name}:{node.lineno}")
                elif top and top not in sys.stdlib_module_names and top != "__future__":
                    external.add(top)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "import_module", "spec_from_file_location", "run_module", "run_path"}:
                dynamic.append({"path": name, "line": node.lineno,
                                "call": ast.unparse(node)[:300]})

    # Ship source-side templates too, without pulling datasets/results into Git.
    for folder, suffixes in [("circuit_types", {".yaml", ".json", ".txt"}),
                             ("inverse_design/prompts", {".txt"}),
                             ("performance_prediction/prompts", {".txt"})]:
        for path in (ROOT / "ActiveLearning" / folder).rglob("*"):
            if path.suffix in suffixes:
                add(path, "conservative source-side template resource")
    names = sorted(reasons)
    ignored = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}",
                               "check-ignore", "--no-index", "--stdin", "-z"], cwd=ROOT,
                              input=b'\0'.join(name.encode('utf-8') for name in names)+b'\0', capture_output=True)
    if ignored.returncode not in (0, 1):
        raise RuntimeError('git check-ignore failed')
    ignored_names = {name.decode('utf-8') for name in ignored.stdout.split(b'\0') if name}
    rows = [{"path": name, "sha256": digest(ROOT/name), "size_bytes": (ROOT/name).stat().st_size,
             "git_state": ("tracked modified" if name in changed else "tracked unchanged")
                          if name in tracked else "untracked new",
             "ignored_by_current_rules": name in ignored_names,
             "scope": "conservative conditional import/template superset",
             "evidence": "; ".join(sorted(reasons[name]))} for name in names]
    with (out / "source_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    canonical = json.dumps({r["path"]:r["sha256"] for r in rows},sort_keys=True,separators=(",", ":"))
    result = {"worktree":str(ROOT), "branch":git("branch","--show-current").decode().strip(),
              "head":git("rev-parse","HEAD").decode().strip(), "files":rows,
              "source_set_sha256":hashlib.sha256(canonical.encode()).hexdigest(),
              "counts":dict(Counter(r["git_state"] for r in rows)),
              "ignored_required_or_conditional_files":sum(r["ignored_by_current_rules"] for r in rows),
              "external_import_roots_conservative":sorted(external),
              "dynamic_loading_sites":dynamic, "parse_errors":errors,
              "closure_limitations":["conditional imports are included even when bypassed",
                                     "dynamic topology/model/config resources need per-job receipts",
                                     "external packages/native libraries are not frozen by this manifest"],
              "tracked_changes":git("diff","--name-only","HEAD").decode().splitlines()}
    (out / "source_manifest.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in {
        "files","dynamic_loading_sites","tracked_changes"}},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    build(parser.parse_args().output_dir)

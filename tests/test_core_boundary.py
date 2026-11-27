"""The personal allocator is a closed set of modules: nothing in it may import research code.

The daily chain (``tools.daily_ops``) plus the backup is the part of this repository that is meant
to keep running after every research line is closed.  It is only safe to delete or move research
tools if none of the core modules reach into them, so the boundary is checked here instead of being
remembered.  Adding a module to ``CORE`` is a deliberate decision; importing a research tool from a
core module should fail this test.
"""
import ast
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"

CORE = {
    "daily_ops", "daily_allocation", "account_ledger", "plan_orders", "trading_calendar",
    "fund_vehicles", "asset_panel", "etf_premium", "rates", "data_health", "backup",
}


def _imported_modules(path):
    """Names under ``tools`` / ``src`` that a module imports, at any depth of the file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "tools":
                found |= {"tools." + alias.name for alias in node.names}
            elif node.module.startswith(("tools.", "src")):
                found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.startswith(("tools.", "src"))}
    return found


def test_every_core_module_exists():
    missing = sorted(name for name in CORE if not (TOOLS / (name + ".py")).exists())
    assert not missing, "core modules missing from tools/: %s" % ", ".join(missing)


def test_core_modules_import_only_core_modules():
    leaks = {}
    for name in sorted(CORE):
        outside = sorted(module for module in _imported_modules(TOOLS / (name + ".py"))
                         if module.split(".")[0] == "src"
                         or module.split(".", 1)[1].split(".")[0] not in CORE)
        if outside:
            leaks[name] = outside
    assert not leaks, "core modules import research or data-layer code: %r" % leaks

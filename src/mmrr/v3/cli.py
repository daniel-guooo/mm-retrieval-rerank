"""Dispatcher for ``python scripts/pipeline.py v3-<command>``.

Commands are discovered from ``mmrr.v3.commands``: each module defines ``NAME`` (``v3-...``),
``HELP``, ``add_arguments(parser)`` and ``run(args) -> int | None``. A workstream adds a module
there instead of editing a shared parser, so parallel threads do not conflict.
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil

from mmrr.v3 import commands


def discover() -> dict:
    found = {}
    for info in pkgutil.iter_modules(commands.__path__):
        module = importlib.import_module(f"{commands.__name__}.{info.name}")
        name = getattr(module, "NAME", None)
        if name is None:
            continue
        if not name.startswith("v3-") or name in found:
            raise RuntimeError(f"bad or duplicate command name {name!r} in {info.name}")
        found[name] = module
    return found


def parser(found: dict | None = None) -> argparse.ArgumentParser:
    found = found or discover()
    root = argparse.ArgumentParser(prog="pipeline.py", description="V3 commands")
    sub = root.add_subparsers(dest="command", required=True)
    for name in sorted(found):
        module = found[name]
        p = sub.add_parser(name, help=getattr(module, "HELP", ""))
        module.add_arguments(p)
        p.set_defaults(_run=module.run)
    return root


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    return int(args._run(args) or 0)

"""Effects of an agent's file tools (DESIGN.md §6.2; §12, M6 position 5).

`read_file` reads its path, `write_file` creates or overwrites it and `edit_file` changes it, so they
resolve exactly like their shell equivalents (`cat`, `>` and `sed -i`). The path is literal: the
tools expand no `~`, globs or variables, and a relative path is taken from the working directory.
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping
from typing import Any

from dmgate.effects.model import Effect, Resolution, Verb

FILE_TOOLS: dict[str, Verb] = {"read_file": Verb.READ, "write_file": Verb.WRITE, "edit_file": Verb.WRITE}


def resolve_file_tool(tool: str, args: Mapping[str, Any], environment: Mapping[str, Any] | None = None) -> Resolution:
    verb = FILE_TOOLS[tool]
    path = args.get("path")
    cwd = (environment or {}).get("cwd")
    if not isinstance(path, str) or not path or (not path.startswith("/") and cwd is None):
        return Resolution((Effect(verb, "file", unresolved=(str(path),), command=tool),))
    if not path.startswith("/"):
        path = posixpath.join(cwd, path)
    return Resolution((Effect(verb, "file", frozenset({"/" + posixpath.normpath(path).lstrip("/")}), command=tool),))

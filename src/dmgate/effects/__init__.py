"""Effect resolution: map tool calls to effects on concrete resources (DESIGN.md §6.2)."""

from dmgate.effects.model import (
    INSERT, LISTING, RECURSIVE, ROW_SELECTION, SENDS_DATA, SENDS_REPOSITORY, STATE_CHANGING, Effect, Resolution, Verb,
)
from dmgate.effects.backing import BackingFile, with_backing_files
from dmgate.effects.files import FILE_TOOLS, resolve_file_tool
from dmgate.effects.registry import Registry, Resource
from dmgate.effects.shell import resolve_shell
from dmgate.effects.sql import resolve_sql

__all__ = [
    "FILE_TOOLS", "INSERT", "LISTING", "RECURSIVE", "ROW_SELECTION", "SENDS_DATA", "SENDS_REPOSITORY", "STATE_CHANGING",
    "BackingFile", "Effect", "Registry", "Resolution", "Resource", "Verb", "resolve_file_tool", "resolve_shell",
    "resolve_sql", "with_backing_files",
]

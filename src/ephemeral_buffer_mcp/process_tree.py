"""Linux process-tree helpers shared by execution and recovery code."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple


def proc_identity(process_id: int) -> Tuple[Optional[str], Optional[str]]:
    """Return Linux process start and boot identities when available."""
    boot_id = None
    start_time = None
    try:
        boot_id = (
            Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        )
        stat_line = Path(f"/proc/{process_id}/stat").read_text(encoding="ascii")
        remainder = stat_line[stat_line.rfind(") ") + 2 :].split()
        if len(remainder) > 19:
            start_time = remainder[19]
    except (OSError, UnicodeError, ValueError):
        return None, None
    return start_time, boot_id


def process_descendants(root_pid: int) -> Optional[set[int]]:
    """Return all descendants of a process from Linux proc metadata."""
    try:
        process_names = os.listdir("/proc")
    except OSError:
        return None
    parents = {}
    for process_name in process_names:
        if not process_name.isdigit():
            continue
        process_id = int(process_name)
        try:
            stat_line = Path(f"/proc/{process_id}/stat").read_text(encoding="ascii")
            remainder = stat_line[stat_line.rfind(") ") + 2 :].split()
            if len(remainder) > 1:
                parents[process_id] = int(remainder[1])
        except (OSError, UnicodeError, ValueError):
            continue
    children = {}
    for process_id, parent_id in parents.items():
        children.setdefault(parent_id, set()).add(process_id)
    descendants = set()
    pending = list(children.get(root_pid, set()))
    while pending:
        process_id = pending.pop()
        if process_id in descendants:
            continue
        descendants.add(process_id)
        pending.extend(children.get(process_id, set()))
    return descendants

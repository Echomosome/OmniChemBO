"""JSON-only project persistence with revision checks and bounded Windows retries."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import uuid


class RevisionConflict(RuntimeError):
    """A stale UI state attempted to overwrite a newer project revision."""


class ProjectLocked(RuntimeError):
    """Another writer owns the project lock; retry manually after it finishes."""


def _retryable_replace_error(error):
    return isinstance(error, PermissionError) and getattr(error, 'winerror', None) in {5, 32, 33}


def atomic_json(path, payload, attempts=6, base_delay=0.01):
    """Replace a JSON file atomically; retry only Windows sharing/access errors.

    At most six replace attempts by default, with total scheduled backoff 0.31 s.
    A failed write leaves the previous target untouched and removes its own temp.
    """
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError('attempts must be a positive integer.')
    if base_delay < 0:
        raise ValueError('base_delay must be nonnegative.')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(attempts):
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if not _retryable_replace_error(error) or attempt + 1 == attempts:
                    raise
                time.sleep(base_delay * (2 ** attempt))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return path


@contextmanager
def _project_lock(path, attempts=6, base_delay=0.02):
    lock = Path(str(path) + '.lock')
    acquired = False
    try:
        for attempt in range(attempts):
            try:
                descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                if attempt + 1 == attempts:
                    raise ProjectLocked(f'Project is locked: {lock}. No data was overwritten. If its writer crashed, inspect the lock before removing it.') from None
                time.sleep(base_delay * (2 ** attempt))
                continue
            acquired = True
            with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
                json.dump({'pid': os.getpid(), 'created_at': datetime.now(timezone.utc).isoformat()}, handle)
            break
        yield
    finally:
        if acquired:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass


def load_project(path):
    from .real import validate_project
    with Path(path).open('r', encoding='utf-8') as handle:
        project = json.load(handle)
    validate_project(project)
    return project


def _revision_snapshot(project, root):
    """Keep immutable revision snapshots, even when a later pointer update fails.

    The top-level project JSON is authoritative. A newer snapshot can be a
    prepared but uncommitted revision following an interrupted filesystem write.
    """
    path = Path(root) / 'history' / project['project_id'] / f'revision_{project["revision"]:06d}.json'
    if path.exists():
        with path.open('r', encoding='utf-8') as handle:
            existing = json.load(handle)
        if existing != project:
            raise RevisionConflict(f'Immutable revision snapshot already has different content: {path}')
    else:
        atomic_json(path, project)
    return path


def save_project(project, root, expected_revision=None):
    """Persist new revision 0, or one update from ``expected_revision`` to +1.

    The existing JSON remains available as ``<id>.backup.json``; all revision
    snapshots are retained under ``history/<id>/``. A per-project exclusive
    lock closes the read/check/write race between concurrent sessions.
    """
    from .real import validate_project
    validate_project(project)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (project['project_id'] + '.json')
    with _project_lock(path):
        if path.exists():
            previous = load_project(path)
            if expected_revision is None or previous['revision'] != expected_revision:
                raise RevisionConflict(f'Expected revision {expected_revision}, stored revision is {previous["revision"]}. Reload before saving.')
            if project['revision'] != expected_revision + 1:
                raise RevisionConflict('An update must increment the stored revision by exactly one.')
            _revision_snapshot(previous, root)
            atomic_json(path.with_name(path.stem + '.backup.json'), previous)
        else:
            if expected_revision is not None or project['revision'] != 0:
                raise RevisionConflict('A new project must have revision 0 and no expected_revision.')
        _revision_snapshot(project, root)
        atomic_json(path, project)
    return path


def list_projects(root):
    """List project metadata without concealing corrupt files as missing projects."""
    root = Path(root)
    if not root.exists():
        return []
    result = []
    for path in sorted(root.glob('*.json')):
        if path.name.endswith('.backup.json'):
            continue
        try:
            project = load_project(path)
            result.append({'project_id': project['project_id'], 'name': project['name'],
                           'revision': project['revision'], 'path': str(path),
                           'updated_at': project.get('updated_at'), 'error': None})
        except (OSError, ValueError, KeyError, TypeError) as error:
            result.append({'project_id': path.stem, 'name': f'Unreadable project: {path.name}',
                           'revision': None, 'path': str(path), 'error': str(error)})
    return result


def restore_project(project, root, name=None):
    """Restore an export as a separate project, never overwrite its original ID."""
    from .real import validate_project
    from .real import migrate_legacy_project
    if project.get('schema') in {'curve-project-v7-rebuilt','curve-project-v9','curve-project-v10','curve-project-v11'}:
        migrated = migrate_legacy_project(project)
        if name is not None:
            migrated['name'] = name
        return save_project(migrated, root)
    validate_project(project)
    restored = deepcopy(project)
    restored['restored_from'] = {'project_id': project['project_id'], 'revision': project['revision']}
    restored['project_id'] = uuid.uuid4().hex
    restored['revision'] = 0
    restored['name'] = name if name is not None else project['name'] + ' (restored copy)'
    restored['created_at'] = datetime.now(timezone.utc).isoformat()
    restored['updated_at'] = restored['created_at']
    return save_project(restored, root)

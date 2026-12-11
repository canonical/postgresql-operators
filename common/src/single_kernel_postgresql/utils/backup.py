# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Pure helpers for the pgBackRest backup implementation."""

import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime

from single_kernel_postgresql.config.literals import (
    BACKUP_ID_FORMAT,
    MAX_ACTION_RESULT_BYTES,
    PGBACKREST_BACKUP_ID_FORMAT,
)

logger = logging.getLogger(__name__)

# matches the stored block message against these to tell an S3-caused blocked
# state apart from any other blocking condition.
ANOTHER_CLUSTER_REPOSITORY_ERROR_MESSAGE = "the S3 repository has backups from another cluster"
FAILED_TO_ACCESS_CREATE_BUCKET_ERROR_MESSAGE = (
    "failed to access/create the bucket, check your S3 settings"
)
FAILED_TO_INITIALIZE_STANZA_ERROR_MESSAGE = "failed to initialize stanza, check your S3 settings"
# The stanza check also validates the S3 repository, so its failure message must
# not assert that S3 is fine; it points at the debug-log and the S3 settings.
FAILED_TO_CHECK_STANZA_ERROR_MESSAGE = (
    "failed to check stanza, inspect the charm debug-log and verify your S3 settings"
)
CANNOT_RESTORE_PITR = "cannot restore PITR, juju debug-log for details"

S3_BLOCK_MESSAGES = [
    ANOTHER_CLUSTER_REPOSITORY_ERROR_MESSAGE,
    FAILED_TO_ACCESS_CREATE_BUCKET_ERROR_MESSAGE,
    FAILED_TO_INITIALIZE_STANZA_ERROR_MESSAGE,
    FAILED_TO_CHECK_STANZA_ERROR_MESSAGE,
]

# Standby (async-replication) cluster guard messages. ``is_standby_cluster`` is
# a bridge injected into BackupManager (a VM-only concept), so the messages live
# next to the helpers that produce them instead of the charms.
STANDBY_CLUSTER_CREATE_BACKUP_ERROR_MESSAGE = (
    "Backups are not supported on a standby cluster. "
    "Run create-backup on the primary cluster instead."
)
STANDBY_CLUSTER_LIST_BACKUPS_ERROR_MESSAGE = (
    "Backups are not supported on a standby cluster. "
    "Run list-backups on the primary cluster instead."
)
STANDBY_CLUSTER_RESTORE_ERROR_MESSAGE = (
    "Restoring backups is not supported on a standby cluster. "
    "Run restore on the primary cluster instead."
)

# Create-backup gate messages (BackupManager._can_unit_perform_backup).
BLOCKED_STATE_CREATE_BACKUP_ERROR_MESSAGE = "Unit is in a blocking state"
CLUSTER_PRIMARY_CREATE_BACKUP_ERROR_MESSAGE = (
    "Unit cannot perform backups as it is the cluster primary"
)
NOT_RUNNING_CREATE_BACKUP_ERROR_MESSAGE = (
    "Unit cannot perform backups as it's not in running state"
)
OFFLINE_DATABASE_CREATE_BACKUP_ERROR_MESSAGE = (
    "Unit cannot perform backups as the database seems to be offline"
)
STANZA_NOT_INITIALISED_CREATE_BACKUP_ERROR_MESSAGE = "Stanza was not initialised"

# Backup id recovered from a failed backup's stdout ("new backup label = ").
BACKUP_LABEL_STDOUT_PATTERN = r"(new backup label = )([0-9]{8}[-][0-9]{6}[F])$"


def extract_error_message(stderr: str, logs_path: str) -> str:
    """Extract key error message from pgBackRest stderr output.

    Since we standardize all pgBackRest commands to use --log-level-stderr=warn,
    all errors and warnings are consistently written to stderr. This makes error
    extraction predictable and avoids potential log duplication issues.

    Args:
        stderr: Standard error from pgBackRest command containing errors/warnings.
        logs_path: Path to the pgBackRest logs, reported when no message can be
            extracted.

    Returns:
        Extracted error message from stderr, prioritizing ERROR/WARN lines.
    """
    if not stderr.strip():
        return f"Unknown error occurred. Please check the logs at {logs_path}"

    # Extract lines with ERROR or WARN markers from pgBackRest stderr output
    error_lines = []
    for line in stderr.splitlines():
        if "ERROR:" in line or "WARN:" in line:
            # Clean up the line by removing debug prefixes like "P00  ERROR:"
            cleaned = re.sub(r"^.*?(ERROR:|WARN:)", r"\1", line).strip()
            error_lines.append(cleaned)

    # If we found error/warning lines, return them joined
    if error_lines:
        return "; ".join(error_lines)

    # Otherwise return the last non-empty line from stderr
    return stderr.strip().splitlines()[-1]


def is_psql_timestamp(timestamp: str) -> bool:
    """Return whether the provided timestamp is a valid PostgreSQL timestamp."""
    if not re.match(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d{1,6})?([-+](?:\d{2}|\d{4}|\d{2}:\d{2}))?$",
        timestamp,
    ):
        return False
    try:
        parse_psql_timestamp(timestamp)
        return True
    except ValueError:
        return False


def parse_psql_timestamp(timestamp: str) -> datetime:
    """Intended to use with data only after is_psql_timestamp check."""
    # With the python >= 3.11 only the datetime.fromisoformat will be sufficient without any regexes. Therefore,
    # it will not be required for the is_psql_timestamp check that ensures intended regex execution.
    t = re.sub(r"([-+]\d{2})$", r"\1:00", timestamp)
    t = re.sub(r"([-+]\d{2})(\d{2})$", r"\1:\2", t)
    t = re.sub(r"\.(\d+)", lambda x: f".{x[1]:06}", t)
    dt = datetime.fromisoformat(t)
    # Convert to the timezone-naive
    if dt.tzinfo is not None and dt.tzinfo is not UTC:
        dt = dt.astimezone(tz=UTC)
    return dt.replace(tzinfo=None)


def parse_backup_id(label: str) -> tuple[str, str]:
    """Parse backup ID as a timestamp and its type."""
    if label[-1] == "F":
        timestamp = label
        backup_type = "full"
    elif label[-1] == "D":
        timestamp = label.split("_")[1]
        backup_type = "differential"
    elif label[-1] == "I":
        timestamp = label.split("_")[1]
        backup_type = "incremental"
    else:
        raise ValueError("Unknown label format for backup ID: %s", label)

    return (
        datetime.strftime(
            datetime.strptime(timestamp[:-1], PGBACKREST_BACKUP_ID_FORMAT),
            BACKUP_ID_FORMAT,
        ),
        backup_type,
    )


def format_backup_list(backup_list, s3_parameters: dict) -> str:
    """Formats provided list of backups as a table."""
    backups = [
        "Storage bucket name: {:s}".format(s3_parameters["bucket"]),
        "Backups base path: {:s}/backup/\n".format(s3_parameters["path"]),
        "{:<20s} | {:<19s} | {:<8s} | {:<20s} | {:<23s} | {:<20s} | {:<20s} | {:<8s} | {:s}".format(
            "backup-id",
            "action",
            "status",
            "reference-backup-id",
            "LSN start/stop",
            "start-time",
            "finish-time",
            "timeline",
            "backup-path",
        ),
    ]
    backups.append("-" * len(backups[2]))
    for (
        backup_id,
        backup_action,
        backup_status,
        reference,
        lsn_start_stop,
        start,
        stop,
        backup_timeline,
        path,
    ) in backup_list:
        backups.append(
            f"{backup_id:<20s} | {backup_action:<19s} | {backup_status:<8s} | {reference:<20s} | {lsn_start_stop:<23s} | {start:<20s} | {stop:<20s} | {backup_timeline:<8s} | {path:s}"
        )
    return "\n".join(backups)


def truncate_backup_list_output(
    formatted_list: str,
    max_bytes: int = MAX_ACTION_RESULT_BYTES,
    full_list_hint: str = "Run 'pgbackrest info' for the full list.",
) -> str:
    """Cap the backup list output so it fits into a single `action-set` argument.

    Backups are kept as long as the retention window (`delete-older-than-days` is effectively
    unbounded by default), so the rendered table can grow past the kernel's per-argument limit and
    fail the action with "[Errno 7] Argument list too long". Keep the header and the newest rows,
    and insert a notice right after the table divider stating how many older rows were omitted.
    """
    if len(formatted_list.encode("utf-8")) <= max_bytes:
        return formatted_list
    lines = formatted_list.split("\n")
    divider = next((i for i, line in enumerate(lines) if line and not line.strip("-")), -1)
    header_lines, rows = lines[: divider + 1], lines[divider + 1 :]
    total_rows = len(rows)
    notice_budget = len(
        (
            f"... {total_rows} older backups omitted to fit the action result size limit; "
            f"showing the {total_rows} most recent. {full_list_hint}"
        ).encode()
    )
    used = sum(len(line.encode("utf-8")) + 1 for line in header_lines) + notice_budget
    kept: list[str] = []
    for row in reversed(rows):
        cost = len(row.encode("utf-8")) + 1
        if used + cost > max_bytes:
            break
        kept.append(row)
        used += cost
    kept.reverse()
    omitted = total_rows - len(kept)
    notice = (
        f"... {omitted} older backups omitted to fit the action result size limit; showing the "
        f"{len(kept)} most recent. {full_list_hint}"
    )
    return "\n".join([*header_lines, notice, *kept])


def generate_fake_backup_id(backup_type: str, backup_labels: Iterable[str]) -> str:
    """Creates a backup id for failed backup operations (to store log file).

    Args:
        backup_type: one of "full", "differential", or "incremental".
        backup_labels: the un-parsed pgBackRest labels of the successful
            backups currently in the repository.

    Raises:
        TypeError: a differential/incremental backup has no base backup to
            reference.
        Exception: the backup type is invalid.
    """
    if backup_type == "full":
        return datetime.strftime(datetime.now(), "%Y%m%d-%H%M%SF")
    if backup_type == "differential":
        backups = list(backup_labels)
        last_full_backup = None
        for label in backups[::-1]:
            if label.endswith("F"):
                last_full_backup = label
                break

        if last_full_backup is None:
            raise TypeError("Differential backup requested but no previous full backup")
        return f"{last_full_backup}_{datetime.strftime(datetime.now(), '%Y%m%d-%H%M%SD')}"
    if backup_type == "incremental":
        backups = list(backup_labels)
        if not backups:
            raise TypeError("Incremental backup requested but no previous successful backup")
        return f"{backups[-1]}_{datetime.strftime(datetime.now(), '%Y%m%d-%H%M%SI')}"
    else:
        raise Exception("Invalid backup type")


def fetch_backup_from_id(backup_id: str, backup_labels: Iterable[str]) -> str | None:
    """Fetches backup's pgbackrest label from backup id."""
    timestamp = (
        f"{datetime.strftime(datetime.strptime(backup_id, '%Y-%m-%dT%H:%M:%SZ'), '%Y%m%d-%H%M%S')}"
    )
    for label in backup_labels:
        if timestamp in label:
            return label

    return None


def get_nearest_timeline(
    timestamp: str, timelines: dict[str, tuple[str, str]]
) -> tuple[str, str] | None:
    """Finds the nearest timeline or backup prior to the specified timeline.

    Args:
        timestamp: the restore-to-time target, or "latest".
        timelines: merged mapping of backup ids and timeline keys to
            (stanza, timeline) pairs.

    Returns:
        (stanza, timeline) of the nearest timeline or backup. None, if there are no matches.
    """
    if timestamp == "latest":
        return max(timelines.items())[1] if len(timelines) > 0 else None
    filtered_timelines = [
        (timeline_key, timeline_object)
        for timeline_key, timeline_object in timelines.items()
        if datetime.strptime(timeline_key, BACKUP_ID_FORMAT) <= parse_psql_timestamp(timestamp)
    ]
    return max(filtered_timelines)[1] if len(filtered_timelines) > 0 else None

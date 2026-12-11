# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.
"""Tests for the workload classes: resource discovery and snap installation."""

from unittest.mock import ANY, MagicMock, Mock, PropertyMock, call, mock_open, patch

import pytest
from charmlibs import snap
from lightkube.core.exceptions import ApiError
from single_kernel_postgresql.config.exceptions import DeployedWithoutTrustError
from single_kernel_postgresql.managers.k8s import K8sManager
from single_kernel_postgresql.workload.vm import VMWorkload


def test_vm_get_available_resources_uses_cpu_count_and_available_memory():
    workload = VMWorkload(".")
    with (
        patch("os.cpu_count", return_value=4),
        patch.object(VMWorkload, "get_available_memory", return_value=8_000_000_000),
    ):
        assert workload.get_available_resources() == (4, 8_000_000_000)


def test_vm_get_available_resources_falls_back_to_one_cpu_when_undetectable():
    workload = VMWorkload(".")
    with (
        patch("os.cpu_count", return_value=None),
        patch.object(VMWorkload, "get_available_memory", return_value=1_000),
    ):
        assert workload.get_available_resources() == (1, 1_000)


def test_vm_get_available_memory_parses_memtotal_kb_to_bytes():
    """MemTotal is read in kB from /proc/meminfo and converted to bytes (* 1024)."""
    workload = VMWorkload(".")
    meminfo = (
        "SwapTotal:             0 kB\nMemTotal:       16089488 kB\nMemFree:          799284 kB\n"
    )
    with patch("builtins.open", mock_open(read_data=meminfo)):
        assert workload.get_available_memory() == 16089488 * 1024


def test_vm_get_available_memory_returns_zero_when_memtotal_absent():
    workload = VMWorkload(".")
    with patch("builtins.open", mock_open(read_data="")):
        assert workload.get_available_memory() == 0


def _node(cpu: str, memory: str) -> Mock:
    node = Mock()
    node.status.allocatable = {"cpu": cpu, "memory": memory}
    return node


def _pod(node_name: str = "node-1", container_limits: dict | None = None) -> Mock:
    pod = Mock()
    pod.spec.nodeName = node_name
    container = Mock()
    container.name = "postgresql"
    container.resources.limits = container_limits or {}
    pod.spec.containers = [container]
    return pod


@pytest.fixture
def k8s_manager() -> K8sManager:
    state = Mock()
    state.peer.unit_name = "postgresql-k8s/0"
    state.model_name = "test-model"
    return K8sManager(state, Mock(name="workload"))


def test_k8s_get_available_resources_reads_node_allocatable(k8s_manager):
    """get_node_cpu_cores and get_node_allocable_memory each look up the pod, then its node."""
    client = Mock()
    client.get.side_effect = [
        _pod(),
        _node(cpu="4", memory="8Gi"),
        _pod(),
        _node("4", "8Gi"),
        _pod(),
    ]
    with patch("single_kernel_postgresql.managers.k8s.Client", return_value=client):
        assert k8s_manager.get_available_resources() == (4, 8 * 1024**3)


def test_k8s_get_available_resources_constrains_to_container_limits(k8s_manager):
    client = Mock()
    limits = {"cpu": "2", "memory": "1Gi"}
    client.get.side_effect = [
        _pod(),
        _node(cpu="4", memory="8Gi"),
        _pod(),
        _node(cpu="4", memory="8Gi"),
        _pod(container_limits=limits),
    ]
    with patch("single_kernel_postgresql.managers.k8s.Client", return_value=client):
        assert k8s_manager.get_available_resources() == (2, 1024**3)


def test_k8s_get_available_resources_ignores_container_limits_above_node_allocatable(
    k8s_manager,
):
    """A container limit looser than the node's own allocatable resources is not a constraint."""
    client = Mock()
    limits = {"cpu": "16", "memory": "64Gi"}
    client.get.side_effect = [
        _pod(),
        _node(cpu="4", memory="8Gi"),
        _pod(),
        _node(cpu="4", memory="8Gi"),
        _pod(container_limits=limits),
    ]
    with patch("single_kernel_postgresql.managers.k8s.Client", return_value=client):
        assert k8s_manager.get_available_resources() == (4, 8 * 1024**3)


def test_k8s_get_available_resources_raises_trust_error_on_403(k8s_manager):
    response = Mock(json=Mock(return_value={"code": 403, "message": "Forbidden"}))
    error = ApiError(response=response)
    client = Mock()
    client.get.side_effect = error
    with (
        patch("single_kernel_postgresql.managers.k8s.Client", return_value=client),
        pytest.raises(DeployedWithoutTrustError),
    ):
        k8s_manager.get_available_resources()


def test_k8s_get_available_resources_reraises_non_403_api_errors(k8s_manager):
    response = Mock(json=Mock(return_value={"code": 500, "message": "Internal error"}))
    error = ApiError(response=response)
    client = Mock()
    client.get.side_effect = error
    with (
        patch("single_kernel_postgresql.managers.k8s.Client", return_value=client),
        pytest.raises(ApiError),
    ):
        k8s_manager.get_available_resources()


@pytest.fixture
def refresh_versions_dir(tmp_path, monkeypatch):
    """A working directory with a minimal refresh_versions.toml for revision=None installs."""
    (tmp_path / "refresh_versions.toml").write_text(
        'workload = "16.15"\ncharm = "16/1.19.0"\n\n'
        '[snap]\nname = "charmed-postgresql"\n\n[snap.revisions]\nx86_64 = "416"\n'
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_install_snap_package(refresh_versions_dir):
    workload = VMWorkload(".")
    with (
        patch(
            "single_kernel_postgresql.workload.vm.snap.list_one",
            side_effect=snap.NotInstalledError(
                "missing", kind="snap-not-found", value="charmed-postgresql"
            ),
        ) as installed,
        patch("single_kernel_postgresql.workload.vm.snap.ensure_installed") as ensure,
        patch("single_kernel_postgresql.workload.vm.snap.hold") as hold,
        patch("single_kernel_postgresql.workload.vm.ensure_snap_oom_protection"),
    ):
        ensure.side_effect = snap.Error("update failed")
        with pytest.raises(snap.Error):
            workload.install_snap_package(revision=None)
        hold.assert_not_called()
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_called_once_with("charmed-postgresql", revision="416")

        installed.reset_mock()
        ensure.reset_mock()
        ensure.side_effect = snap.NotInstalledError(
            "missing", kind="snap-not-found", value="charmed-postgresql"
        )
        with pytest.raises(snap.NotInstalledError):
            workload.install_snap_package(revision=None)
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_called_once_with("charmed-postgresql", revision="416")

        installed.reset_mock()
        ensure.reset_mock()
        ensure.side_effect = None
        workload.install_snap_package(revision=None)
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_called_once_with("charmed-postgresql", revision="416")
        hold.assert_called_once_with("charmed-postgresql")

        installed.reset_mock()
        ensure.reset_mock()
        hold.reset_mock()
        workload.install_snap_package(revision="42")
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_called_once_with("charmed-postgresql", revision="42")
        hold.assert_called_once_with("charmed-postgresql")

        installed.reset_mock()
        ensure.reset_mock()
        hold.reset_mock()
        installed.side_effect = None
        refresh = Mock()
        workload.install_snap_package(revision="42", refresh=refresh)
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_called_once_with("charmed-postgresql", revision="42")
        refresh.update_snap_revision.assert_called_once_with()
        hold.assert_called_once_with("charmed-postgresql")

        installed.reset_mock()
        ensure.reset_mock()
        hold.reset_mock()
        workload.install_snap_package(revision="42")
        installed.assert_called_once_with("charmed-postgresql")
        ensure.assert_not_called()
        hold.assert_not_called()
        refresh.update_snap_revision.assert_called_once_with()

        installed.reset_mock()
        ensure.reset_mock()
        hold.reset_mock()
        installed.side_effect = snap.ConnectionError("unavailable")
        refresh.reset_mock()
        with pytest.raises(snap.ConnectionError):
            workload.install_snap_package(revision="42", refresh=refresh)
        ensure.assert_not_called()
        refresh.update_snap_revision.assert_not_called()
        hold.assert_not_called()

        with patch("platform.machine", return_value="missingarch"), pytest.raises(KeyError):
            workload.install_snap_package(revision=None)
        ensure.assert_not_called()
        hold.assert_not_called()


@pytest.mark.parametrize("present,refreshing", [(False, False), (True, False), (True, True)])
def test_install_snap_package_configures_oom_before_install(
    refresh_versions_dir, present, refreshing
):
    with (
        patch("single_kernel_postgresql.workload.vm.snap.list_one") as installed,
        patch(
            "single_kernel_postgresql.workload.vm.snap.ensure_installed", return_value=False
        ) as ensure,
        patch("single_kernel_postgresql.workload.vm.snap.hold") as hold,
        patch("single_kernel_postgresql.workload.vm.snap.start") as start,
        patch("single_kernel_postgresql.workload.vm.snap.restart") as restart,
        patch("single_kernel_postgresql.workload.vm.snap.stop") as stop,
        patch(
            "single_kernel_postgresql.workload.vm.ensure_snap_oom_protection", return_value=-898
        ) as protect,
    ):
        if not present:
            installed.side_effect = snap.NotInstalledError(
                "missing", kind="snap-not-found", value="charmed-postgresql"
            )
        calls = Mock()
        calls.attach_mock(protect, "protect")
        calls.attach_mock(installed, "installed")
        calls.attach_mock(ensure, "ensure")
        calls.attach_mock(hold, "hold")
        refresh = Mock() if refreshing else None
        if refresh is not None:
            calls.attach_mock(refresh.update_snap_revision, "bookkeeping")
        VMWorkload(".").install_snap_package(revision="416", refresh=refresh)
        expected = [call.protect("charmed-postgresql"), call.installed("charmed-postgresql")]
        if not present or refreshing:
            expected.append(call.ensure("charmed-postgresql", revision="416"))
            if refreshing:
                expected.append(call.bookkeeping())
            expected.append(call.hold("charmed-postgresql"))
        assert calls.mock_calls == expected
        start.assert_not_called()
        restart.assert_not_called()
        stop.assert_not_called()


def test_install_snap_package_stops_on_oom_failure(refresh_versions_dir):
    with (
        patch("single_kernel_postgresql.workload.vm.snap.list_one") as installed,
        patch(
            "single_kernel_postgresql.workload.vm.ensure_snap_oom_protection",
            side_effect=snap.Error("cannot protect"),
        ),
    ):
        with pytest.raises(snap.Error, match="cannot protect"):
            VMWorkload(".").install_snap_package(revision="416")
        installed.assert_not_called()


@pytest.mark.parametrize("present", [True, False])
def test_vm_workload_present(refresh_versions_dir, present):
    with patch("single_kernel_postgresql.workload.vm.snap.list_one") as installed:
        if not present:
            installed.side_effect = snap.NotInstalledError(
                "missing", kind="snap-not-found", value="charmed-postgresql"
            )
        assert VMWorkload(".").workload_present is present
    installed.assert_called_once_with("charmed-postgresql")


@pytest.mark.parametrize(
    "error",
    [
        snap.ConnectionError("unavailable"),
        snap.APIError("query failed", kind="failure", value=None),
    ],
)
def test_vm_workload_present_propagates_query_errors(refresh_versions_dir, error):
    with (
        patch("single_kernel_postgresql.workload.vm.snap.list_one", side_effect=error),
        pytest.raises(type(error)) as caught,
    ):
        _ = VMWorkload(".").workload_present
    assert caught.value is error


def test_vm_stop_postgresql_runs_a_fast_pg_ctl(tmp_path):
    """PostgreSQL is stopped with a fast shutdown, bypassing the (paused) Patroni."""
    workload = VMWorkload(".")
    data_dir = tmp_path / "data" / "16" / "main"
    data_dir.mkdir(parents=True)
    (data_dir / "postmaster.pid").write_text("1234\n")
    paths = MagicMock()
    paths.data = data_dir
    completed = Mock(returncode=0, stdout=b"", stderr=b"")
    with (
        patch.object(VMWorkload, "paths", new_callable=PropertyMock, return_value=paths),
        patch.object(VMWorkload, "get_postgresql_version", return_value="16.6"),
        patch("pwd.getpwnam", return_value=MagicMock(pw_uid=1234, pw_gid=1234)),
        patch("single_kernel_postgresql.workload.vm.run", return_value=completed) as run,
    ):
        workload.stop_postgresql()

    run.assert_called_once_with(
        [
            "/snap/charmed-postgresql/current/usr/lib/postgresql/16/bin/pg_ctl",
            "stop",
            "-D",
            str(data_dir),
            "-m",
            "fast",
            "-w",
            "-t",
            "30",
        ],
        capture_output=True,
        preexec_fn=ANY,
        timeout=45,
    )


def test_vm_stop_postgresql_is_a_noop_without_a_running_postmaster(tmp_path):
    workload = VMWorkload(".")
    paths = MagicMock()
    paths.data = tmp_path / "data" / "16" / "main"
    with (
        patch.object(VMWorkload, "paths", new_callable=PropertyMock, return_value=paths),
        patch.object(VMWorkload, "get_postgresql_version", return_value="16.6"),
        patch("single_kernel_postgresql.workload.vm.run") as run,
    ):
        workload.stop_postgresql()

    run.assert_not_called()


def test_vm_stop_postgresql_escalates_to_immediate_shutdown_when_fast_fails(tmp_path):
    """A wedged fast shutdown must not hang the teardown: escalate to immediate."""
    workload = VMWorkload(".")
    data_dir = tmp_path / "data" / "16" / "main"
    data_dir.mkdir(parents=True)
    (data_dir / "postmaster.pid").write_text("1234\n")
    paths = MagicMock()
    paths.data = data_dir
    fast_failed = Mock(returncode=1, stdout=b"", stderr=b"pg_ctl: shutdown did not complete")
    immediate_ok = Mock(returncode=0, stdout=b"", stderr=b"")
    with (
        patch.object(VMWorkload, "paths", new_callable=PropertyMock, return_value=paths),
        patch.object(VMWorkload, "get_postgresql_version", return_value="16.6"),
        patch("pwd.getpwnam", return_value=MagicMock(pw_uid=1234, pw_gid=1234)),
        patch(
            "single_kernel_postgresql.workload.vm.run",
            side_effect=[fast_failed, immediate_ok],
        ) as run,
    ):
        workload.stop_postgresql()

    assert [call.args[0][5] for call in run.call_args_list] == ["fast", "immediate"]

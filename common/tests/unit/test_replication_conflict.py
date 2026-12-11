# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Physical and logical replication must be mutually exclusive on both substrates."""

from unittest.mock import Mock, PropertyMock, patch

import pytest
from ops import ActiveStatus, BlockedStatus, MaintenanceStatus
from single_kernel_postgresql.config.literals import (
    LOGICAL_REPLICATION_OFFER_RELATION,
    LOGICAL_REPLICATION_RELATION,
    REMOTE_REPLICATION_CONFLICT_STATUS,
    REPLICATION_CONFLICT_KEY,
    REPLICATION_CONFLICT_STATUS,
    REPLICATION_CONSUMER_RELATION,
    REPLICATION_OFFER_RELATION,
)

ASYNC_RELATIONS = [REPLICATION_CONSUMER_RELATION, REPLICATION_OFFER_RELATION]
LOGICAL_RELATIONS = [LOGICAL_REPLICATION_RELATION, LOGICAL_REPLICATION_OFFER_RELATION]
BLOCKED = BlockedStatus(REPLICATION_CONFLICT_STATUS)
REMOTE_BLOCKED = BlockedStatus(REMOTE_REPLICATION_CONFLICT_STATUS)


def _add_relation(harness, name):
    """Create a relation without incidental workload or relation-data side effects."""
    with harness.hooks_disabled():
        relation_id = harness.add_relation(name, f"remote-{name}")
        harness.add_relation_unit(relation_id, f"remote-{name}/0")
    return relation_id


@pytest.mark.parametrize("async_name", ASYNC_RELATIONS)
@pytest.mark.parametrize("logical_name", LOGICAL_RELATIONS)
@pytest.mark.parametrize("async_first", [True, False])
@pytest.mark.parametrize("leader", [True, False])
def test_second_relation_blocks(harness, async_name, logical_name, async_first, leader):
    with harness.hooks_disabled():
        harness.set_leader(leader)
    first, second = (async_name, logical_name) if async_first else (logical_name, async_name)
    _add_relation(harness, first)
    assert not harness.charm.state.has_replication_conflict

    # Real created/joined hooks must reject the second relation in either order.
    relation_id = harness.add_relation(second, f"remote-{second}")
    harness.add_relation_unit(relation_id, f"remote-{second}/0")
    assert harness.charm.state.has_replication_conflict
    assert harness.charm.unit.status == BLOCKED
    for name in ASYNC_RELATIONS + LOGICAL_RELATIONS:
        for relation in harness.charm.model.relations[name]:
            assert harness.get_relation_data(relation.id, harness.charm.app.name).get(
                REPLICATION_CONFLICT_KEY
            ) == ("true" if leader else None)

    # A normal status refresh must not erase the conflict.
    harness.charm.set_unit_status(ActiveStatus("Primary"))
    assert harness.charm.unit.status == BLOCKED
    statuses = harness.charm.logical_replication_manager.get_statuses("unit")
    assert [(status.status, status.message) for status in statuses] == [
        ("blocked", REPLICATION_CONFLICT_STATUS)
    ]


@pytest.fixture
def conflict(harness):
    with harness.hooks_disabled():
        harness.set_leader(True)
    async_id = _add_relation(harness, REPLICATION_OFFER_RELATION)
    logical_id = _add_relation(harness, LOGICAL_REPLICATION_RELATION)
    return async_id, logical_id


def test_async_changes_do_not_stop_or_reinitialise_database(harness, conflict):
    manager = harness.charm.async_replication_manager
    event = Mock()
    with (
        patch.object(manager, "_configure_primary_cluster") as configure,
        patch.object(manager, "_stop_database") as stop,
        patch.object(manager, "_handle_database_start") as start,
        patch.object(manager, "_clear_pgdata") as clear,
    ):
        harness.charm.async_replication._on_async_relation_changed(event)
    for operation in (configure, stop, start, clear):
        operation.assert_not_called()
    event.defer.assert_called_once_with()
    assert harness.charm.unit.status == BLOCKED


@pytest.mark.parametrize("promote", [True, False])
def test_async_actions_fail_without_changes(harness, conflict, promote):
    event = Mock(params={"scope": "cluster"})
    manager = harness.charm.async_replication_manager
    with patch.object(manager, "_handle_replication_change") as change:
        if promote:
            harness.charm.postgresql_events_handler._on_promote_to_primary(event)
        else:
            harness.charm.async_replication._on_create_replication(event)
    event.fail.assert_called_once_with(REPLICATION_CONFLICT_STATUS)
    change.assert_not_called()
    assert harness.charm.unit.status == BLOCKED


@pytest.mark.parametrize("offer", [True, False])
def test_logical_changes_do_not_create_resources(harness, conflict, offer):
    manager = harness.charm.logical_replication_manager
    event = Mock()
    with (
        patch.object(manager, "process_offer") as publish,
        patch.object(manager, "reconcile_subscriptions") as subscribe,
    ):
        handler = harness.charm.logical_replication
        callback = handler._on_offer_relation_changed if offer else handler._on_relation_changed
        callback(event)
    publish.assert_not_called()
    subscribe.assert_not_called()
    event.defer.assert_called_once_with()
    assert harness.charm.unit.status == BLOCKED


def test_logical_config_and_retry_are_guarded(harness, conflict):
    manager = harness.charm.logical_replication_manager
    event = Mock()
    with (
        patch.object(manager, "validate_subscription_request") as validate,
        patch.object(manager, "retry_validations") as retry,
    ):
        assert not harness.charm.logical_replication.apply_changed_config(event)
        harness.charm._on_logical_replication_update_status(Mock())
    validate.assert_not_called()
    retry.assert_not_called()
    event.defer.assert_called_once_with()
    assert harness.charm.unit.status == BLOCKED


@pytest.mark.parametrize("async_side", [True, False])
def test_secret_changes_are_guarded(harness, conflict, async_side):
    event = Mock()
    handler = harness.charm.async_replication if async_side else harness.charm.logical_replication
    with (
        patch.object(harness.charm.async_replication_manager, "_update_internal_secret") as update,
        patch.object(
            harness.charm.logical_replication_manager, "update_subscriptions_from_secret"
        ) as subscribe,
    ):
        handler._on_secret_changed(event)
    update.assert_not_called()
    subscribe.assert_not_called()
    event.defer.assert_called_once_with()


@pytest.mark.parametrize("remove_async", [True, False])
def test_removing_either_relation_heals_on_heartbeat(harness, conflict, remove_async):
    async_id, logical_id = conflict
    harness.charm.logical_replication.retry_validations()
    assert harness.charm.unit.status == BLOCKED
    assert (
        harness.get_relation_data(async_id, harness.charm.app.name)[REPLICATION_CONFLICT_KEY]
        == "true"
    )

    with harness.hooks_disabled():
        harness.remove_relation(async_id if remove_async else logical_id)
    assert not harness.charm.state.has_replication_conflict
    with (
        patch.object(
            harness.charm,
            "set_default_unit_status",
            side_effect=lambda: harness.charm.set_unit_status(ActiveStatus()),
        ) as reset,
        patch.object(harness.charm.logical_replication_manager, "retry_validations"),
        patch.object(
            harness.charm.postgresql_events_handler,
            "_can_run_on_update_status",
            return_value=False,
        ),
        patch.object(harness.charm.postgresql_events_handler, "_on_update_status_k8s"),
    ):
        harness.charm.on.update_status.emit()
    reset.assert_called_once_with()
    remaining_id = logical_id if remove_async else async_id
    assert REPLICATION_CONFLICT_KEY not in harness.get_relation_data(
        remaining_id, harness.charm.app.name
    )
    assert isinstance(harness.charm.unit.status, ActiveStatus)
    harness.charm.set_unit_status(ActiveStatus("Primary"))
    assert harness.charm.unit.status == ActiveStatus("Primary")


def test_logical_relation_broken_still_cleans_up(harness, conflict):
    event = Mock()
    with (
        patch.object(type(harness.charm), "primary_endpoint", PropertyMock(return_value="host")),
        patch.object(harness.charm.logical_replication_manager, "drop_subscriptions") as drop,
        patch.object(
            harness.charm.logical_replication_manager, "clean_up_published_resources"
        ) as clean,
    ):
        harness.charm.logical_replication._on_relation_broken(event)
        harness.charm.logical_replication._on_offer_relation_broken(event)
    drop.assert_called_once_with()
    clean.assert_called_once_with(event.relation.id)


def test_direct_async_data_update_is_guarded(harness, conflict):
    manager = harness.charm.async_replication_manager
    with patch.object(manager, "update_primary_cluster_data") as update:
        manager.update_async_replication_data()
    update.assert_not_called()
    relation_id, _ = conflict
    assert not harness.get_relation_data(relation_id, harness.charm.unit.name)


def test_topology_refresh_is_guarded(harness, conflict):
    with patch.object(harness.charm.logical_replication_manager, "get_offer_secret") as secret:
        harness.charm.logical_replication._on_cluster_topology_change(Mock())
    secret.assert_not_called()
    assert harness.charm.unit.status == BLOCKED


@pytest.mark.parametrize("async_name", ASYNC_RELATIONS)
@pytest.mark.parametrize("force", [True, False])
def test_remote_conflict_blocks_promotion_without_changes(harness, async_name, force):
    with harness.hooks_disabled():
        harness.set_leader(True)
        relation_id = _add_relation(harness, async_name)
        harness.update_relation_data(
            relation_id, f"remote-{async_name}", {REPLICATION_CONFLICT_KEY: "true"}
        )
        harness.update_relation_data(
            relation_id, harness.charm.app.name, {"promoted-cluster-counter": "123"}
        )
    assert not harness.charm.state.has_replication_conflict
    manager = harness.charm.async_replication_manager
    assert manager.has_remote_replication_conflict
    event = Mock(params={"scope": "cluster", "force": force})
    before = dict(harness.get_relation_data(relation_id, harness.charm.app.name))
    peer_before = dict(
        harness.get_relation_data(harness.charm.state.peer_relation.id, harness.charm.app.name)
    )
    with (
        patch.object(manager, "_handle_replication_change") as change,
        patch.object(manager, "clear_stale_promotion") as clear,
        patch.object(manager.patroni_manager, "promote_standby_cluster") as promote,
    ):
        harness.charm.postgresql_events_handler._on_promote_to_primary(event)
    event.fail.assert_called_once_with(REMOTE_REPLICATION_CONFLICT_STATUS)
    assert harness.charm.unit.status == REMOTE_BLOCKED
    change.assert_not_called()
    clear.assert_not_called()
    promote.assert_not_called()
    assert harness.get_relation_data(relation_id, harness.charm.app.name) == before
    assert (
        harness.get_relation_data(harness.charm.state.peer_relation.id, harness.charm.app.name)
        == peer_before
    )

    # Once the remote cluster clears its marker the action reaches the normal checks again.
    with harness.hooks_disabled():
        harness.update_relation_data(
            relation_id, f"remote-{async_name}", {REPLICATION_CONFLICT_KEY: ""}
        )
    assert not manager.has_remote_replication_conflict
    event = Mock(params={"scope": "cluster", "force": force})
    with (
        patch.object(manager, "clear_stale_promotion"),
        patch.object(manager, "get_primary_cluster", return_value=harness.charm.app),
        patch.object(manager, "_handle_replication_change", return_value=False) as change,
    ):
        manager.promote_to_primary(event)
    change.assert_called_once_with(event)
    event.fail.assert_not_called()


@pytest.mark.parametrize("relation_name", ASYNC_RELATIONS + LOGICAL_RELATIONS)
@pytest.mark.parametrize("leader", [True, False])
def test_remote_conflict_blocks_all_units_until_cleared(harness, relation_name, leader):
    with harness.hooks_disabled():
        harness.set_leader(leader)
        relation_id = _add_relation(harness, relation_name)
        # An extra same-type partner must not receive the remote conflict.
        other_id = harness.add_relation(relation_name, "third-cluster")
        harness.add_relation_unit(other_id, "third-cluster/0")
    manager = harness.charm.async_replication_manager
    logical = harness.charm.logical_replication_manager
    with (
        patch.object(manager, "_configure_primary_cluster") as configure,
        patch.object(manager, "_stop_database") as stop,
        patch.object(manager, "_clear_pgdata") as clear,
        patch.object(logical, "process_offer") as publish,
        patch.object(logical, "reconcile_subscriptions") as subscribe,
    ):
        # Every unit receives the remote app databag, not just the Juju leader.
        harness.update_relation_data(
            relation_id, f"remote-{relation_name}", {REPLICATION_CONFLICT_KEY: "true"}
        )
    for operation in (configure, stop, clear, publish, subscribe):
        operation.assert_not_called()
    assert not harness.charm.state.has_replication_conflict
    assert harness.charm.state.is_replication_blocked
    assert harness.charm.unit.status == REMOTE_BLOCKED

    # Neither healthy status writes nor a heartbeat may erase the remote block.
    harness.charm.set_unit_status(ActiveStatus())
    assert harness.charm.unit.status == REMOTE_BLOCKED
    with (
        patch.object(logical, "retry_validations") as retry,
        patch.object(
            harness.charm.postgresql_events_handler,
            "_can_run_on_update_status",
            return_value=False,
        ),
        patch.object(harness.charm.postgresql_events_handler, "_on_update_status_k8s"),
    ):
        harness.charm.on.update_status.emit()
    retry.assert_not_called()
    assert harness.charm.unit.status == REMOTE_BLOCKED
    statuses = logical.get_statuses("unit")
    assert [(status.status, status.message) for status in statuses] == [
        ("blocked", REMOTE_REPLICATION_CONFLICT_STATUS)
    ]
    # Do not echo the remote marker back or propagate it to third clusters.
    for local_id in (relation_id, other_id):
        assert REPLICATION_CONFLICT_KEY not in harness.get_relation_data(
            local_id, harness.charm.app.name
        )

    with harness.hooks_disabled():
        harness.update_relation_data(
            relation_id, f"remote-{relation_name}", {REPLICATION_CONFLICT_KEY: ""}
        )
    with (
        patch.object(
            harness.charm,
            "set_default_unit_status",
            side_effect=lambda: harness.charm.set_unit_status(ActiveStatus()),
        ) as reset,
        patch.object(logical, "retry_validations"),
        patch.object(
            harness.charm.postgresql_events_handler,
            "_can_run_on_update_status",
            return_value=False,
        ),
        patch.object(harness.charm.postgresql_events_handler, "_on_update_status_k8s"),
    ):
        harness.charm.on.update_status.emit()
    reset.assert_called_once_with()
    assert not harness.charm.state.is_replication_blocked
    assert harness.charm.unit.status == ActiveStatus()


@pytest.mark.parametrize("relation_name", ASYNC_RELATIONS + LOGICAL_RELATIONS)
@pytest.mark.parametrize("leader", [True, False])
def test_removed_relations_discard_deferred_joins_and_changes(
    harness, substrate, relation_name, leader
):
    with harness.hooks_disabled():
        harness.set_leader(leader)
        relation_id = _add_relation(harness, relation_name)
        other_name = (
            LOGICAL_REPLICATION_RELATION
            if relation_name in ASYNC_RELATIONS
            else REPLICATION_OFFER_RELATION
        )
        remaining_id = _add_relation(harness, other_name)
    relation = harness.model.get_relation(relation_name, relation_id)
    remote_unit = next(iter(relation.units))
    events = harness.charm.on[relation_name]
    join = (
        events.relation_created
        if substrate == "k8s" and relation_name in ASYNC_RELATIONS
        else events.relation_joined
    )
    join.emit(relation, app=relation.app, unit=remote_unit)
    events.relation_changed.emit(relation, app=relation.app, unit=remote_unit)
    assert harness.charm.unit.status == BLOCKED
    deferred_paths = {
        notice[0]
        for notice in harness.charm.framework._storage.notices()
        if relation_name.replace("-", "_") in notice[0]
    }
    assert len(deferred_paths) == 2

    with harness.hooks_disabled():
        harness.remove_relation(relation_id)
    assert not harness.model.get_relation(relation_name, relation_id).active
    assert not harness.charm.state.has_replication_conflict
    manager = harness.charm.async_replication_manager
    logical = harness.charm.logical_replication_manager
    with (
        patch.object(manager, "_stop_database") as stop,
        patch.object(manager, "_clear_pgdata") as clear,
        patch.object(logical, "get_offer_secret") as secret,
        patch.object(logical, "process_offer") as publish,
        patch.object(logical, "reconcile_subscriptions") as subscribe,
    ):
        # Ops replays deferred events before dispatching relation-broken.
        harness.charm.framework.reemit()
    for operation in (stop, clear, secret, publish, subscribe):
        operation.assert_not_called()
    assert not deferred_paths.intersection(
        notice[0] for notice in harness.charm.framework._storage.notices()
    )

    with (
        patch.object(type(harness.charm), "primary_endpoint", PropertyMock(return_value="host")),
        patch.object(manager.patroni_manager, "get_standby_leader", return_value=None),
        patch.object(logical, "drop_subscriptions"),
        patch.object(logical, "clean_up_published_resources"),
        patch.object(logical, "retry_validations"),
        patch.object(
            harness.charm,
            "set_default_unit_status",
            side_effect=lambda: harness.charm.set_unit_status(ActiveStatus()),
        ),
    ):
        events.relation_broken.emit(relation, app=relation.app)
        harness.charm.logical_replication.retry_validations()
    assert harness.charm.unit.status == ActiveStatus()
    assert REPLICATION_CONFLICT_KEY not in harness.get_relation_data(
        remaining_id, harness.charm.app.name
    )


def test_async_join_skips_an_unusable_relation(harness, conflict):
    manager = harness.charm.async_replication_manager
    event = Mock()
    with (
        patch.object(type(manager), "async_relation", PropertyMock(return_value=None)),
        patch.object(type(manager), "unit_ip", PropertyMock()) as address,
    ):
        harness.charm.async_replication._on_async_relation_joined(event)
    address.assert_not_called()
    event.defer.assert_not_called()


def test_local_conflict_message_takes_priority(harness, conflict):
    async_id, logical_id = conflict
    with harness.hooks_disabled():
        harness.update_relation_data(
            logical_id,
            f"remote-{LOGICAL_REPLICATION_RELATION}",
            {REPLICATION_CONFLICT_KEY: "true"},
        )
    assert harness.charm.state.has_remote_replication_conflict
    harness.charm.logical_replication.retry_validations()
    assert harness.charm.unit.status == BLOCKED
    assert harness.charm.state.replication_conflict_message == REPLICATION_CONFLICT_STATUS
    for relation_id in (async_id, logical_id):
        assert (
            harness.get_relation_data(relation_id, harness.charm.app.name)[
                REPLICATION_CONFLICT_KEY
            ]
            == "true"
        )


@pytest.mark.parametrize("remote", [True, False])
def test_refresh_priority_is_preserved(harness, conflict, remote):
    if remote:
        async_id, logical_id = conflict
        with harness.hooks_disabled():
            harness.remove_relation(async_id)
            harness.update_relation_data(
                logical_id,
                f"remote-{LOGICAL_REPLICATION_RELATION}",
                {REPLICATION_CONFLICT_KEY: "true"},
            )

    refresh = Mock(unit_status_higher_priority=MaintenanceStatus("Refreshing"))
    harness.charm.unit.status = MaintenanceStatus("Refreshing")
    harness.charm.set_unit_status(ActiveStatus(), refresh=refresh)
    assert harness.charm.unit.status == MaintenanceStatus("Refreshing")

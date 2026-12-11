#!/usr/bin/env python3
# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Regression test for DPE-12082.

The ex-primary cluster must re-join as a standby cluster after a failback: force-stop
the primary cluster, force-promote the standby, then restore the primary's machines.
Before the fix, the restored side split into divergent Patroni raft groups — the Juju
leader bootstrapped a single-member raft (no partner_addrs on its first standby start)
and a non-leader unit whose Patroni came up before the standby leader existed got
stranded in its own raft realm, deferring forever on
"standby leader hasn't started yet".
"""

import logging
import subprocess
import time
from collections.abc import Generator

import jubilant
import pytest
import requests
from jubilant import Juju

from tests.integration.charm.helpers import get_db_standby_leader_unit
from tests.integration.helpers.juju import (
    fast_forward,
    get_app_leader,
    get_unit_address,
    split_model,
    wait_for_apps_status,
    wait_resilient,
)

DB_APP_1 = "db1"
DB_APP_2 = "db2"

MINUTE_SECS = 60

pytestmark = pytest.mark.vm_only

logging.getLogger("jubilant.wait").setLevel(logging.WARNING)


@pytest.fixture(scope="module")
def first_model(juju: Juju) -> Generator:
    """Return the first (primary cluster) model."""
    yield juju.model


@pytest.fixture(scope="module")
def second_model(juju: Juju, request: pytest.FixtureRequest) -> Generator:
    """Create and return the second (standby cluster) model."""
    model_name = f"{juju.model}-other"

    logging.info(f"Creating model: {model_name}")
    juju.add_model(model_name)

    yield model_name
    if request.config.getoption("--keep-models"):
        return

    logging.info(f"Destroying model: {model_name}")
    juju.destroy_model(model_name, destroy_storage=True, force=True)


def test_deploy(first_model: str, architecture: str, second_model: str, charm: str) -> None:
    """Deploy a PostgreSQL cluster in each model."""
    configuration = {"profile": "testing"}
    constraints = {"arch": architecture}

    model_1 = Juju(model=first_model)
    model_1.deploy(
        charm=charm,
        app=DB_APP_1,
        base="ubuntu@24.04",
        config=configuration,
        constraints=constraints,
        num_units=3,
    )
    model_2 = Juju(model=second_model)
    model_2.deploy(
        charm=charm,
        app=DB_APP_2,
        base="ubuntu@24.04",
        config=configuration,
        constraints=constraints,
        num_units=3,
    )

    model_1.wait(
        ready=wait_for_apps_status(jubilant.all_active, DB_APP_1), timeout=20 * MINUTE_SECS
    )
    model_2.wait(
        ready=wait_for_apps_status(jubilant.all_active, DB_APP_2), timeout=20 * MINUTE_SECS
    )


def test_async_relate_and_replicate(first_model: str, second_model: str) -> None:
    """Relate the two clusters and start replication, making db2 a standby cluster."""
    model_1 = Juju(model=first_model)
    model_2 = Juju(model=second_model)

    model_1.offer(DB_APP_1, endpoint="replication-offer")

    controller, first_model_name = split_model(first_model)
    model_2.consume(f"{first_model_name}.{DB_APP_1}", controller=controller)
    model_2.integrate(DB_APP_1, f"{DB_APP_2}:replication")

    model_1.wait(
        ready=wait_for_apps_status(jubilant.any_active, DB_APP_1), timeout=10 * MINUTE_SECS
    )
    model_2.wait(
        ready=wait_for_apps_status(jubilant.any_active, DB_APP_2), timeout=10 * MINUTE_SECS
    )

    model_1.run(
        unit=get_app_leader(model_1, DB_APP_1), action="create-replication", wait=5 * MINUTE_SECS
    ).raise_on_failure()

    model_1.wait(
        ready=wait_for_apps_status(jubilant.all_active, DB_APP_1), timeout=20 * MINUTE_SECS
    )
    model_2.wait(
        ready=wait_for_apps_status(jubilant.all_active, DB_APP_2), timeout=20 * MINUTE_SECS
    )

    # db2 must now be the read-only standby cluster.
    assert get_db_standby_leader_unit(model_2, DB_APP_2)


def test_failback_rejoin(first_model: str, second_model: str) -> None:
    """Force-stop the primary cluster, promote the standby, restore the primary.

    DPE-12082: every restored unit must re-join the SAME standby cluster raft and
    reach an active state with a running standby leader — no unit may stay behind
    waiting for a standby leader that its own divergent raft view cannot see.

    The ex-primary machines are restored non-leaders first, Juju leader last: the
    restored non-leaders then spend a window stopped with Patroni down while the
    conversion flow waits for a standby leader, so every peer-relation-changed in
    that window must respect the start gate instead of bootstrapping a raft group
    the standby leader's raft can never merge with.

    The outage is armed at a 10s update-status interval and held for at least 8
    minutes: short outages leave Juju's leadership lease and agent heartbeats
    intact and queue no update-status during the dead-DC window, so neither the
    bug nor the fix's gates ever engage.
    """
    model_1 = Juju(model=first_model)
    model_2 = Juju(model=second_model)

    # Resolve every db1 unit's LXD machine (container) while the units are reachable.
    status = model_1.status()
    db1_leader = get_app_leader(model_1, DB_APP_1)
    unit_machines = {
        unit_name: status.machines[unit.machine].instance_id
        for unit_name, unit in status.get_units(DB_APP_1).items()
    }

    with fast_forward(model_1, interval="10s"):
        outage_started_at = time.monotonic()
        logging.info(
            f"Simulating the primary-side outage by force-stopping: {list(unit_machines.values())}"
        )
        for machine in unit_machines.values():
            subprocess.run(["lxc", "stop", "--force", machine], check=True)

        logging.info("Force-promoting the standby cluster while the primary is down")
        model_2.run(
            unit=get_app_leader(model_2, DB_APP_2),
            action="promote-to-primary",
            params={"scope": "cluster", "force": True},
            wait=10 * MINUTE_SECS,
        ).raise_on_failure()
        wait_resilient(
            model_2,
            ready=wait_for_apps_status(jubilant.all_active, DB_APP_2),
            timeout=20 * MINUTE_SECS,
        )

        # Hold the outage until 8 minutes have elapsed (the promote flow above
        # already consumed part of the window): Juju's leadership lease and agent
        # heartbeats must expire while db1 is down, so update-status is queued
        # immediately on power-restore instead of waiting for the next 5m tick.
        remaining = 8 * MINUTE_SECS - (time.monotonic() - outage_started_at)
        if remaining > 0:
            logging.info(f"Holding the outage for another {remaining:.0f}s")
            time.sleep(remaining)

        # Restore the non-leader units first and the Juju leader last (DPE-12082): the
        # restored non-leaders then sit stopped with Patroni down while the flow waits
        # for a standby leader, so any peer-relation-changed in that window must hit
        # the start gate. An ungated start there (pre-fix behavior) bootstraps a raft
        # group the standby leader's raft can never merge with.
        restore_order = [unit for unit in unit_machines if unit != db1_leader] + [db1_leader]
        logging.info(f"Restoring the ex-primary cluster, non-leaders first: {restore_order}")
        for unit_name in restore_order:
            subprocess.run(["lxc", "start", unit_machines[unit_name]], check=True)

        # Without the DPE-12082 fixes the restored side strands units in divergent
        # raft groups: this wait or the same-realm assertions below fail.
        wait_resilient(
            model_1,
            ready=wait_for_apps_status(jubilant.all_active, DB_APP_1),
            timeout=30 * MINUTE_SECS,
        )

        # The restored cluster must be a standby cluster with a running standby leader,
        # and EVERY unit must see the SAME raft realm from its own local view: exactly
        # one standby_leader, every member running or streaming (DPE-12082).
        standby_leader = get_db_standby_leader_unit(model_1, DB_APP_1)
        assert standby_leader

        leaders_seen: set[str] = set()
        for unit in model_1.status().get_units(DB_APP_1):
            members = requests.get(
                f"https://{get_unit_address(model_1, unit)}:8008/cluster", verify=False
            ).json()["members"]
            unit_standby_leaders = [m["name"] for m in members if m["role"] == "standby_leader"]
            assert len(unit_standby_leaders) == 1, (
                f"{unit}: expected exactly one standby_leader in its local DCS view, "
                f"got {unit_standby_leaders} — divergent raft realm"
            )
            assert all(member["state"] in ("running", "streaming") for member in members), (
                f"{unit}: raft member not streaming: {members}"
            )
            leaders_seen.add(unit_standby_leaders[0])

        # All units must agree on the same standby_leader: one shared raft realm, not
        # one per divergent group.
        assert len(leaders_seen) == 1, (
            f"Units disagree on the standby_leader ({leaders_seen}) — divergent raft realms"
        )

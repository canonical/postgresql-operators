# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Location of the charms under test: the released charms in machines/ and kubernetes/."""

from pathlib import Path

import yaml
from single_kernel_postgresql.config.enums import Substrates

# Repository root (parent of common/). On CI, the spread project is common/ copied to
# /root/spread_project, and .github/workflows/integration_test_common.yaml symlinks the charm
# directories (with the packed charms) to /root/machines and /root/kubernetes.
REPO_ROOT = Path(__file__).resolve().parents[4]

CHARM_DIRECTORIES = {
    Substrates.VM: REPO_ROOT / "machines",
    Substrates.K8S: REPO_ROOT / "kubernetes",
}


def charm_directory(substrate: Substrates) -> Path:
    """Directory of the charm under test for the substrate."""
    return CHARM_DIRECTORIES[substrate]


def charm_metadata(substrate: Substrates) -> dict:
    """metadata.yaml of the charm under test."""
    return yaml.safe_load((charm_directory(substrate) / "metadata.yaml").read_text())


def pack_instructions(substrate: Substrates, architecture: str) -> str:
    """How to pack the charm under test for an architecture."""
    return (
        f"cd {charm_directory(substrate).name}"
        f" && CHARMCRAFT_EXPERIMENTAL_MONOREPO=1 charmcraft pack -p ubuntu@24.04:{architecture}"
    )

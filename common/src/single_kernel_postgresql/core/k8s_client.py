# Copyright 2021 Canonical Ltd.
# See LICENSE file for licensing details.

"""Proxy-blind Kubernetes API client construction.

DPE-10235: the Kubernetes API is reached directly from inside the pod, never
through a hook-environment proxy — mirroring ``trust_env=False`` in the
Patroni httpx (``parallel_patroni_get_request``) and requests
(``_patroni_get``/``_patroni_post``/``_patroni_patch``) paths.

lightkube's ``trust_env`` flag doubles as the configuration source selector
(with ``config=None`` it resolves in-cluster config when true and
``~/.kube/config`` when false), so the in-cluster configuration is passed
explicitly and proxy handling is disabled separately.
"""

import contextlib

from lightkube import Client
from lightkube.config.kubeconfig import KubeConfig
from lightkube.core.exceptions import ConfigError


def kubernetes_client() -> Client:
    """Return a Kubernetes API client that ignores hook-environment proxies."""
    # Not running inside a cluster (e.g. unit tests): defer resolution to the
    # caller or the patch site instead of falling back to kubeconfig files,
    # which lightkube's own trust_env path would do.
    config = None
    with contextlib.suppress(ConfigError):
        config = KubeConfig.from_service_account()
    return Client(config=config, trust_env=False)

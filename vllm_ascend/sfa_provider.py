# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Optional, per-engine SFA extension supplied by an external KV connector."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class SFAProvider(Protocol):
    cache_builder: str

    def signature(self, config: "VllmConfig") -> str: ...
    def configure(self, config: "VllmConfig", ascend_config) -> None: ...
    def bootstrap(self, worker): ...
    def runner(self) -> type: ...
    def implementation(self, config: "VllmConfig") -> type: ...
    def builder(self, config: "VllmConfig") -> type: ...
    def indexer(self) -> type: ...
    def allocate(self, kv_cache_config, device, kernel_block_sizes, allocate) -> dict: ...


def get_sfa_provider(config: "VllmConfig") -> SFAProvider | None:
    """Keep the stateless provider local to the selected external connector."""
    transfer = getattr(config, "kv_transfer_config", None)
    name = getattr(transfer, "kv_connector", None)
    if not isinstance(name, str) or not getattr(transfer, "kv_connector_module_path", None):
        return None
    # V2 resolves the SFA implementation again during target and draft replay.
    key = (name, transfer.kv_connector_module_path)
    cached = getattr(transfer, "_ascend_sfa_provider", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    cls = KVConnectorFactory.get_connector_class(transfer)
    get_provider = getattr(cls, "get_ascend_sfa_provider", None)
    if get_provider is None:
        return None
    provider = get_provider()
    transfer._ascend_sfa_provider = (key, provider)
    return provider

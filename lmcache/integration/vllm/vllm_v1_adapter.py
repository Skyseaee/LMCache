# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generator, Optional, Union
import os

# Third Party
from vllm.config import (
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.distributed.parallel_state import (
    get_pp_group,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus
from vllm.version import __version__ as VLLM_VERSION
import torch

# First Party
# Use LMCache's own math utilities instead of vllm's
# (avoids dependency on vllm internal changes like https://github.com/vllm-project/vllm/pull/27188)
from lmcache import utils
from lmcache.integration.vllm.utils import (
    ENGINE_NAME,
    apply_mm_hashes_to_token_ids,
    extract_mm_features,
    lmcache_get_or_create_config,
)
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor, PrometheusLogger
from lmcache.utils import CacheStoreEvent, _lmcache_nvtx_annotate, cdiv
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.compute.blend import LMCBlenderBuilder
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.config_base import validate_and_set_config_value
from lmcache.v1.manager import LMCacheManager

if TYPE_CHECKING:
    # Third Party
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.forward_context import ForwardContext
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.request import Request

    # First Party
    from lmcache.v1.lookup_client.abstract_client import LookupClientInterface

logger = init_logger(__name__)


@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    vllm_cached_tokens: int
    # Number of tokens that are cached in LMCache
    lmcache_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    can_load: bool
    # Alignment boundary used by vLLM Mamba align mode, if enabled.
    mamba_alignment_tokens: Optional[int] = None


@dataclass
class SaveSpec:
    # Skip already saved tokens
    skip_leading_tokens: int
    # Whether the scheduler allow us to save the tokens
    can_save: bool


@dataclass
class DisaggSpec:
    req_id: str
    receiver_id: str
    receiver_host: str
    receiver_init_port: int
    receiver_alloc_port: int
    is_last_prefill: bool = False
    num_transferred_tokens: int = 0


tmp_disagg_tracker: dict[str, DisaggSpec] = {}


def _normalize_block_id_groups(
    block_ids: Union[None, tuple[list[int], ...], list[int], list[list[int]]],
) -> tuple[list[int], ...]:
    """Normalize vLLM block id containers into per-group block lists."""
    if block_ids is None:
        return tuple()
    if isinstance(block_ids, tuple):
        return tuple(list(group) for group in block_ids)
    if isinstance(block_ids, list):
        if len(block_ids) == 0:
            return ([],)
        if isinstance(block_ids[0], list):
            return tuple(list(group) for group in block_ids)
        return (list(block_ids),)
    raise ValueError(f"Unsupported block_ids container: {type(block_ids)}")


def _build_slot_mapping_from_block_ids(
    block_ids: list[int],
    block_size: int,
    token_count: int,
) -> torch.Tensor:
    """Expand block IDs into token-level slot mapping.

    Negative block IDs are treated as null/dummy blocks and expanded to `-1`
    slots so they remain harmless outside any active transfer range.
    """
    if token_count <= 0:
        return torch.empty(0, dtype=torch.long)

    slots: list[int] = []
    for block_id in block_ids:
        if block_id < 0:
            slots.extend([-1] * block_size)
        else:
            base_slot = block_id * block_size
            slots.extend(range(base_slot, base_slot + block_size))
        if len(slots) >= token_count:
            break

    if len(slots) < token_count:
        slots.extend([-1] * (token_count - len(slots)))

    return torch.tensor(slots[:token_count], dtype=torch.long)


def extract_request_configs(sampling_params: SamplingParams) -> Optional[dict]:
    request_configs = None
    if sampling_params and sampling_params.extra_args is not None:
        if kv_transfer_params := sampling_params.extra_args.get("kv_transfer_params"):
            for k, v in kv_transfer_params.items():
                if k.startswith("lmcache."):
                    if request_configs is None:
                        request_configs = {}
                    request_configs[k] = v
    return request_configs


@dataclass
class RequestTracker:
    # Request id
    req_id: str

    # Total prompt token length
    prompt_len: int

    # The token ids that has been scheduled so far
    token_ids: list[int]

    # The block ids that has been allocated so far
    # NOTE: allocated blocks could be more than the number of tokens
    allocated_block_ids: list[int]
    # Per-KV-group block ids as reported by vLLM.
    group_block_ids: tuple[list[int], ...]

    # The number of tokens that has been saved
    num_saved_tokens: int = 0

    # Disagg spec for the request
    disagg_spec: Optional[DisaggSpec] = None

    # Multimodal hashes and positions
    mm_hashes: Optional[list[str]] = None
    mm_positions: Optional[list["PlaceholderRange"]] = None

    # The configs of the request, includes tags and other configs
    request_configs: Optional[dict] = None

    # Whether the request is in decode phase
    is_decode_phase = False

    # Whether the request cache should be saved
    skip_save: bool = False

    @_lmcache_nvtx_annotate
    @staticmethod
    def from_new_request(
        lmcache_config: LMCacheEngineConfig,
        new_request: "NewRequestData",
        num_tokens_to_compute: int,
        lmcache_cached_tokens: int,
        skip_save: bool,
    ) -> "RequestTracker":
        """Create the request tracker from a new request.

        Args:
            lmcache_config (LMCacheEngineConfig): the LMCache engine config.
            new_request (NewRequestData): the new request data.
            num_tokens_to_compute (int): the number of tokens that will
                be 'computed', including the `num_computed_tokens` (vLLM's
                local cache hit) and new tokens that will be scheduled.
            lmcache_cached_tokens (int): the number of tokens that are
                cached in LMCache.
            request_priority (int): the priority of the request
            skip_save (bool): whether the request cache should be saved
        """
        # vLLM 0.9.0 update: request.block_ids changed from list[int] to
        # tuple[list[int]]
        # Need to check the type of request.block_ids

        group_block_ids = _normalize_block_id_groups(new_request.block_ids)
        unfolded_block_ids = group_block_ids[0].copy() if group_block_ids else []

        # NOTE: Initialized in `update_state_after_alloc`
        disagg_spec = tmp_disagg_tracker.pop(new_request.req_id, None)

        request_configs = extract_request_configs(new_request.sampling_params)

        mm_hashes, mm_positions = extract_mm_features(new_request, modify=True)

        return RequestTracker(
            req_id=new_request.req_id,
            prompt_len=len(new_request.prompt_token_ids),
            token_ids=new_request.prompt_token_ids[:num_tokens_to_compute].copy(),
            allocated_block_ids=unfolded_block_ids,
            group_block_ids=group_block_ids,
            num_saved_tokens=lmcache_cached_tokens,
            disagg_spec=disagg_spec,
            mm_hashes=mm_hashes,
            mm_positions=mm_positions,
            skip_save=skip_save,
            request_configs=request_configs,
        )

    def update(
        self,
        new_token_ids: list[int],
        new_block_ids: Union[Optional[tuple[list[int], ...]], list[int]],
        preempted: bool = False,
        lmcache_cached_tokens: int = 0,
        vllm_cached_tokens: int = 0,
        all_token_ids: Optional[list[int]] = None,
    ) -> None:
        """Update the request tracker when a running request is
        scheduled again

        vllm_cached_tokens: the number of tokens that are cached in vLLM
        is only used for preempted requests
        all_token_ids: the full token list from the vLLM request, used to
        restore token_ids for preempted requests to ensure chunk keys match
        """

        normalized_group_block_ids = _normalize_block_id_groups(new_block_ids)
        flattened_block_ids = (
            normalized_group_block_ids[0].copy() if normalized_group_block_ids else []
        )

        if preempted:
            assert all_token_ids is not None, (
                f"Preempted request {self.req_id} has no all_token_ids"
            )
            # the block ids will change after preemption
            self.allocated_block_ids = flattened_block_ids
            self.group_block_ids = normalized_group_block_ids
            # reset the number of saved tokens
            self.num_saved_tokens = lmcache_cached_tokens
            num_computed_tokens = max(lmcache_cached_tokens, vllm_cached_tokens)

            # FIX: For preempted requests, restore token_ids from the full
            # token list to ensure chunk keys match what was used during
            # lookup. The lookup uses request.all_token_ids, so we need the
            # same tokens for retrieve.
            num_tokens_needed = max(
                num_computed_tokens + len(new_token_ids),
                lmcache_cached_tokens,
            )
            self.token_ids = all_token_ids[:num_tokens_needed]
        else:
            self.allocated_block_ids.extend(flattened_block_ids)
            if not self.group_block_ids:
                self.group_block_ids = normalized_group_block_ids
            elif normalized_group_block_ids:
                merged_group_block_ids: list[list[int]] = []
                max_groups = max(
                    len(self.group_block_ids),
                    len(normalized_group_block_ids),
                )
                for group_idx in range(max_groups):
                    existing = (
                        self.group_block_ids[group_idx]
                        if group_idx < len(self.group_block_ids)
                        else []
                    )
                    new_group = (
                        normalized_group_block_ids[group_idx]
                        if group_idx < len(normalized_group_block_ids)
                        else []
                    )
                    merged_group_block_ids.append(existing + new_group)
                self.group_block_ids = tuple(merged_group_block_ids)
            self.token_ids.extend(new_token_ids)

        # When a request is scheduled again, and the number of new tokens
        # is 1 (excluding chunked prefill), the request is in decode phase.
        # TODO: Need to further exclude the case of chunked prefill with 1 token.
        if len(new_token_ids) == 1:
            self.is_decode_phase = True


@dataclass
class ReqMeta:
    # Request id
    req_id: str
    # Request tokens
    token_ids: list[int]  # torch.Tensor
    # Slot mapping
    slot_mapping: torch.Tensor
    # Per-KV-group block ids and slot mappings.
    group_block_ids: tuple[list[int], ...] = tuple()
    group_slot_mappings: tuple[torch.Tensor, ...] = tuple()
    group_block_sizes: tuple[int, ...] = tuple()
    mamba_group_indices: tuple[int, ...] = tuple()

    # Whether is last prefill or not
    is_last_prefill: bool = False

    # Skip save or not
    save_spec: Optional[SaveSpec] = None
    # load_spec
    load_spec: Optional[LoadSpec] = None
    # disagg spec
    disagg_spec: Optional[DisaggSpec] = None
    # the configs of the request
    request_configs: Optional[dict] = None

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        lmcache_chunk_size: int = 256,
        load_spec: Optional[LoadSpec] = None,
        discard_partial_chunks: bool = True,
        save_decode_cache: bool = False,
        group_block_sizes: Optional[tuple[int, ...]] = None,
        mamba_group_indices: tuple[int, ...] = tuple(),
    ) -> Optional["ReqMeta"]:
        """Create the request metadata from a request tracker.

        Args:
            tracker (RequestTracker): the request tracker.
            block_size (int): the block size in vLLM.
            lmcache_chunk_size (int): the chunk size for LMCache.
            load_spec (Optional[LoadSpec]): the load spec for KV cache loading.
            discard_partial_chunks (bool): whether to discard partial chunks.
            save_decode_cache (bool): whether to save the cache in decode phase.

        Returns:
            the request metadata if we need to perform load/save
            operations, None otherwise.
        """
        input_token_ids = tracker.token_ids
        input_token_len = len(input_token_ids)

        is_last_prefill = False
        if input_token_len >= tracker.prompt_len:
            is_last_prefill = True

        # For save operation: do not save if the following condition is met
        # 1. has already been saved before (num_saved_tokens > 0)
        # 2. number of unsaved tokens is not reached the chunk boundary
        # 3. if save_decode_cache is False and it is in decode phase

        skip_leading_tokens = tracker.num_saved_tokens
        chunk_boundary = (
            cdiv(tracker.num_saved_tokens + 1, lmcache_chunk_size) * lmcache_chunk_size
        )

        # NOTE(vladnosiv): for disagg, you cannot skip saving, as saving is a transfer
        # Check if request_configs has lmcache.skip_save set to True
        request_skip = (tracker.request_configs or {}).get("lmcache.skip_save", False)

        skip_save = tracker.disagg_spec is None and (
            tracker.skip_save
            or (tracker.num_saved_tokens > 0 and input_token_len < chunk_boundary)
            or (tracker.is_decode_phase and not save_decode_cache)
            or request_skip
        )

        if skip_save and load_spec is None:
            return None

        # Calculate number of tokens to save based on discard_partial_chunks
        # setting

        # NOTE(vladnosiv): for the input_token_len chunk prefill,
        # we are required to discard partial chunks,
        # as new tokens will be added in the next iteration.
        if not is_last_prefill or discard_partial_chunks:
            num_tokens_to_save = (
                input_token_len // lmcache_chunk_size * lmcache_chunk_size
            )
        else:
            num_tokens_to_save = input_token_len

        # If we need to save, update the number of saved tokens
        if not skip_save:
            tracker.num_saved_tokens = num_tokens_to_save
        save_spec = SaveSpec(skip_leading_tokens, not skip_save)

        # Calculate the token ids and slot mappings for load and save
        token_ids = input_token_ids[:num_tokens_to_save]

        # If the request has multimodal hashes, apply them to the token ids
        if tracker.mm_hashes:
            # TODO: Optimize this
            token_ids = torch.tensor(token_ids)
            assert tracker.mm_positions is not None, (
                "tracker got mm_hashes but no mm_positions"
            )
            apply_mm_hashes_to_token_ids(
                token_ids, tracker.mm_hashes, tracker.mm_positions
            )
            token_ids = token_ids.tolist()

        num_blocks = len(tracker.allocated_block_ids)

        if len(token_ids) > num_blocks * block_size:
            logger.error(
                "The number of tokens is more than the number of blocks"
                " for request %s. "
                "Something might be wrong in scheduling logic!",
                tracker.req_id,
            )
            logger.error(
                "Num tokens: %d, num blocks: %d, block size: %d",
                len(token_ids),
                num_blocks,
                block_size,
            )

        slot_mapping = _build_slot_mapping_from_block_ids(
            tracker.allocated_block_ids,
            block_size,
            len(token_ids),
        )
        assert slot_mapping.dtype == torch.long  # TODO: this could be removed

        # For load operation: log if the request is scheduled to load
        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens (%d cached in vLLM) for request %s",
                load_spec.lmcache_cached_tokens,
                load_spec.vllm_cached_tokens,
                tracker.req_id,
            )

        normalized_group_block_sizes = group_block_sizes or tuple()
        group_slot_mappings: list[torch.Tensor] = []
        if tracker.group_block_ids and normalized_group_block_sizes:
            for idx, group_blocks in enumerate(tracker.group_block_ids):
                if idx >= len(normalized_group_block_sizes):
                    break
                group_block_size = normalized_group_block_sizes[idx]
                group_token_count = min(
                    len(token_ids),
                    len(group_blocks) * group_block_size,
                )
                group_slot_mappings.append(
                    _build_slot_mapping_from_block_ids(
                        group_blocks,
                        group_block_size,
                        group_token_count,
                    )
                )

        # Note: We keep load_spec even when can_load=False to pass metrics to worker
        return ReqMeta(
            req_id=tracker.req_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            group_block_ids=tracker.group_block_ids,
            group_slot_mappings=tuple(group_slot_mappings),
            group_block_sizes=normalized_group_block_sizes,
            mamba_group_indices=mamba_group_indices,
            is_last_prefill=is_last_prefill,
            save_spec=save_spec,
            load_spec=load_spec,
            disagg_spec=tracker.disagg_spec,
            request_configs=tracker.request_configs,
        )


@dataclass
class LMCacheConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)

    @_lmcache_nvtx_annotate
    def add_request(self, req_meta: ReqMeta) -> None:
        """Add a request to the metadata.

        Args:
            req_meta (ReqMeta): the request metadata.
        """
        self.requests.append(req_meta)


class LMCacheConnectorV1Impl:
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        parent: KVConnectorBase_V1,
    ):
        self._parent = parent
        self._vllm_config = vllm_config
        self._role = role
        self.device = vllm_config.device_config.device
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.worker_count = vllm_config.parallel_config.tensor_parallel_size

        # Load and configure LMCache config
        config = lmcache_get_or_create_config()
        assert isinstance(config, LMCacheEngineConfig), (
            "LMCache v1 configuration is should be passed for vLLM v1."
        )
        self._apply_extra_config(config, vllm_config)
        self.config = config

        # Initialize LMCacheManager to handle internal components
        self._manager = LMCacheManager(
            config=config,
            vllm_config=vllm_config,
            role=role.name.lower(),
            connector=self,
        )

        # Start services managed by LMCacheManager
        self._manager.start_services()

        # Initialize connector-specific state
        self._init_connector_state(role, vllm_config, config)

        # Setup metrics for monitoring data structures
        self._setup_metrics()

        logger.info(
            "LMCache initialized for role %s with version %s, "
            "vllm version %s, lmcache cache_engine metadata: %s",
            role,
            utils.get_version(),
            VLLM_VERSION,
            getattr(self.lmcache_engine, "metadata", None),
        )

    def _apply_extra_config(
        self, config: LMCacheEngineConfig, vllm_config: "VllmConfig"
    ) -> None:
        """Apply extra config from vLLM to LMCache config."""
        kv_connector_extra_config = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
        )
        if kv_connector_extra_config:
            for key, value in kv_connector_extra_config.items():
                if key.startswith("lmcache."):
                    config_key = key[8:]  # Remove "lmcache." prefix
                    if validate_and_set_config_value(config, config_key, value):
                        logger.info(
                            "Updated config %s from vLLM extra config",
                            config_key,
                        )

    def _init_connector_state(
        self,
        role: KVConnectorRole,
        vllm_config: "VllmConfig",
        config: LMCacheEngineConfig,
    ) -> None:
        """Initialize connector-specific state variables."""
        self.async_loading = config.enable_async_loading
        self.layerwise_retrievers: list[
            Generator[Optional[torch.Tensor], None, None]
        ] = []
        self._layerwise_save_storers: dict[
            str, Generator[Optional[torch.Tensor], None, None]
        ] = {}
        self._stats_monitor = LMCStatsMonitor.GetOrCreate()

        # Role-specific initialization
        if role == KVConnectorRole.SCHEDULER:
            self._unfinished_requests: dict[str, "Request"] = {}
        else:
            self.use_layerwise = config.use_layerwise
            self.enable_blending = config.enable_blending

            if self.enable_blending:
                assert self.lmcache_engine is not None
                assert self.lmcache_engine.gpu_connector is not None, (
                    "GPU connector must be available for blending"
                )
                self.blender = LMCBlenderBuilder.get_or_create(
                    ENGINE_NAME,
                    self.lmcache_engine,
                    self.lmcache_engine.gpu_connector,
                    config,
                )

        # Legacy compatibility check
        self._check_legacy_register_kv_caches()

        self.kv_caches: dict[str, torch.Tensor] = {}
        self._block_size = vllm_config.cache_config.block_size
        self.load_specs: dict[str, LoadSpec] = {}
        self.kv_cache_manager: Optional["KVCacheManager"] = None
        self._request_trackers: dict[str, RequestTracker] = {}
        self._lookup_aliases: dict[str, list[str]] = {}
        self._hybrid_saved_reqs: set[str] = set()

        self._discard_partial_chunks = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "discard_partial_chunks", False
            )
            or not config.save_unfull_chunk
        )

        self._lmcache_chunk_size = config.chunk_size

        self.skip_last_n_tokens = vllm_config.kv_transfer_config.get_from_extra_config(
            "skip_last_n_tokens", 0
        )

        self.num_layers = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.current_layer = 0

        self.force_skip_save = bool(os.environ.get("LMCACHE_FORCE_SKIP_SAVE", False))
        self._requests_priority: dict[str, int] = {}
        self._invalid_block_ids: set[int] = set()

        self.kv_cache_groups = (
            list(vllm_config.kv_cache_config.kv_cache_groups)
            if vllm_config.kv_cache_config is not None
            else []
        )
        self.group_block_sizes: tuple[int, ...] = tuple(
            group.kv_cache_spec.block_size for group in self.kv_cache_groups
        )
        self.group_layer_names: tuple[tuple[str, ...], ...] = tuple(
            tuple(group.layer_names) for group in self.kv_cache_groups
        )

        # Identify Mamba align groups from kv_cache_config
        self.mamba_layer_names: set[str] = set()
        self.mamba_group_indices: set[int] = set()
        self.mamba_group_alignment_tokens: dict[int, int] = {}
        if vllm_config.kv_cache_config is not None:
            from vllm.v1.kv_cache_interface import MambaSpec
            for group_idx, kv_cache_group in enumerate(self.kv_cache_groups):
                kv_cache_spec = kv_cache_group.kv_cache_spec
                if isinstance(kv_cache_spec, MambaSpec):
                    if kv_cache_spec.mamba_cache_mode != "align":
                        logger.warning(
                            "LMCache: Mamba layer '%s' mode '%s' not supported for remote KV, "
                            "these layers will be skipped",
                            kv_cache_group.layer_names,
                            kv_cache_spec.mamba_cache_mode
                        )
                    else:
                        alignment_tokens = self._get_mamba_alignment_tokens()
                        self.mamba_group_indices.add(group_idx)
                        self.mamba_group_alignment_tokens[group_idx] = (
                            alignment_tokens
                        )
                        self.mamba_layer_names.update(kv_cache_group.layer_names)
                        logger.info(
                            "LMCache: Identified Mamba align layers: %s "
                            "(alignment_tokens=%d)",
                            kv_cache_group.layer_names,
                            alignment_tokens,
                        )

        # Configuration for Mamba KV cache loading strategy
        # If True: only load the last block (minimize transfer, sacrifice prefix caching)
        # If False: load all remaining tokens (support full prefix caching)
        self.mamba_last_chunk: bool = getattr(config, 'Mamba_last_chunk', False)
        if self.mamba_layer_names:
            logger.info(
                "LMCache: Mamba last_chunk mode = %s (%s)",
                self.mamba_last_chunk,
                "minimize transfer" if self.mamba_last_chunk else "full prefix caching"
            )

    def _check_legacy_register_kv_caches(self) -> None:
        """Check for legacy connector without register_kv_caches implementation."""
        if self.lmcache_engine is None:
            return

        child_class = self._parent.__class__
        parent_class = KVConnectorBase_V1
        child_method = getattr(child_class, "register_kv_caches", None)
        parent_method = getattr(parent_class, "register_kv_caches", None)

        if child_method is None or parent_method is None:
            implements = False
        else:
            implements = child_method is not parent_method

        if not implements:
            logger.warning(
                "Please use the latest lmcache connector, otherwise some "
                "features may not work, such as DSA"
            )
            self._manager.post_init()

    # ==================== Property Accessors ====================

    @property
    def lmcache_engine(self) -> Optional[LMCacheEngine]:
        """Get the LMCache engine instance from manager."""
        return self._manager.lmcache_engine

    @property
    def lmcache_engine_metadata(self):
        """Get the LMCache engine metadata from manager."""
        return self._manager.lmcache_engine_metadata

    @property
    def lookup_client(self) -> Optional["LookupClientInterface"]:
        """Get the lookup client from manager."""
        return self._manager.lookup_client

    @property
    def lookup_server(self):
        """Get the lookup server from manager."""
        return self._manager.lookup_server

    def _get_mamba_alignment_tokens(self) -> int:
        """Return the alignment boundary used by vLLM Mamba align mode."""
        return self.config.get_extra_config_value(
            "mamba_alignment_tokens",
            self._block_size,
        )

    def _round_down_mamba_hit_tokens(self, token_count: int) -> int:
        """Clamp remote hits to the boundary Mamba align mode can reuse."""
        if not self.mamba_group_indices:
            return token_count
        alignment_tokens = self._get_mamba_alignment_tokens()
        if alignment_tokens <= 0:
            return token_count
        return token_count // alignment_tokens * alignment_tokens

    def _get_group_kvcaches(
        self,
        group_idx: int,
    ) -> list[torch.Tensor]:
        """Return the KV cache tensors belonging to a single vLLM KV group."""
        if group_idx >= len(self.group_layer_names):
            return []
        group_layer_names = self.group_layer_names[group_idx]
        return [
            self.kv_caches[layer_name]
            for layer_name in group_layer_names
            if layer_name in self.kv_caches
        ]

    def _get_group_lookup_id(self, req_id: str, group_idx: int) -> str:
        return f"{req_id}:kv_group:{group_idx}"

    def _register_lookup_aliases(self, req_id: str, aliases: list[str]) -> None:
        self._lookup_aliases[req_id] = aliases

    def _clear_lookup_aliases(self, req_id: str) -> None:
        alias_ids = self._lookup_aliases.pop(req_id, [])
        for alias_id in alias_ids:
            if self.lookup_client is not None:
                self.lookup_client.clear_lookup_status(alias_id)
            if self.lmcache_engine is not None:
                self.lmcache_engine.lookup_unpin(alias_id)

    def _get_group_request_configs(
        self,
        base_request_configs: Optional[dict],
        group_idx: int,
    ) -> dict:
        """Namespace cache keys by KV cache group to avoid cross-group aliasing."""
        request_configs = dict(base_request_configs or {})
        request_configs["lmcache.tag.kv_group"] = str(group_idx)
        return request_configs

    def _get_token_database(self):
        if self.lookup_client is not None and hasattr(
            self.lookup_client, "token_database"
        ):
            return self.lookup_client.token_database  # type: ignore[attr-defined]
        assert self.lmcache_engine is not None
        return self.lmcache_engine.token_database

    def _get_mamba_checkpoint_lengths(
        self,
        total_tokens: int,
        include_tail: bool = False,
    ) -> list[int]:
        """Return the logical prefix lengths where Mamba checkpoints may exist."""
        if total_tokens <= 0:
            return []

        checkpoint_lengths: set[int] = set()
        if self._lmcache_chunk_size > 0:
            checkpoint_lengths.update(
                range(self._lmcache_chunk_size, total_tokens + 1, self._lmcache_chunk_size)
            )

        alignment_tokens = self._get_mamba_alignment_tokens()
        if alignment_tokens > 0:
            checkpoint_lengths.update(
                range(alignment_tokens, total_tokens + 1, alignment_tokens)
            )

        if include_tail:
            checkpoint_lengths.add(total_tokens)

        return sorted(length for length in checkpoint_lengths if length <= total_tokens)

    def _build_mamba_checkpoint_hashes(
        self,
        token_ids: list[int],
        include_tail: bool = False,
        request_configs: Optional[dict] = None,
    ) -> tuple[list[int], list[int]]:
        """Build prefix hashes only at Mamba checkpoint frontiers."""
        checkpoint_lengths = self._get_mamba_checkpoint_lengths(
            len(token_ids),
            include_tail=include_tail,
        )
        if not checkpoint_lengths:
            return [], []
        token_database = self._get_token_database()

        prefix_hash = token_database.get_init_hash()
        prev_length = 0
        hashes: list[int] = []
        logical_lengths: list[int] = []
        for end in checkpoint_lengths:
            token_chunk = token_ids[prev_length:end]
            prefix_hash = token_database.hash_tokens(token_chunk, prefix_hash)
            hashes.append(prefix_hash)
            logical_lengths.append(end)
            prev_length = end
        return hashes, logical_lengths

    def _build_mamba_checkpoint_keys(
        self,
        token_ids: list[int],
        include_tail: bool = False,
        request_configs: Optional[dict] = None,
    ) -> tuple[list[Any], list[int]]:
        """Build sparse keys for Mamba checkpoint frontiers."""
        hashes, logical_lengths = self._build_mamba_checkpoint_hashes(
            token_ids,
            include_tail=include_tail,
            request_configs=request_configs,
        )
        if not hashes:
            return [], []
        token_database = self._get_token_database()
        keys = [
            token_database.make_key_by_hash(hash_val, request_configs)
            for hash_val in hashes
        ]
        return keys, logical_lengths

    def _get_current_mamba_checkpoint_length(
        self,
        total_tokens: int,
        include_tail: bool = False,
    ) -> Optional[int]:
        """Return the terminal checkpoint length materialized by the current save event."""
        checkpoint_lengths = self._get_mamba_checkpoint_lengths(
            total_tokens,
            include_tail=include_tail,
        )
        if not checkpoint_lengths or checkpoint_lengths[-1] != total_tokens:
            return None
        return total_tokens

    def _build_mamba_checkpoint_key_for_length(
        self,
        token_ids: list[int],
        checkpoint_length: int,
        request_configs: Optional[dict] = None,
        include_tail: bool = False,
    ) -> Optional[Any]:
        """Build the sparse key for an exact Mamba checkpoint length."""
        keys, logical_lengths = self._build_mamba_checkpoint_keys(
            token_ids[:checkpoint_length],
            include_tail=include_tail,
            request_configs=request_configs,
        )
        for key, logical_length in zip(keys, logical_lengths, strict=False):
            if logical_length == checkpoint_length:
                return key
        return None

    def _lookup_longest_mamba_checkpoint_hit(
        self,
        req_id: str,
        group_idx: int,
        token_ids: list[int],
        request_configs: Optional[dict],
        max_cache_hit_length: int,
        alias_ids: list[str],
    ) -> Optional[int]:
        """Probe Mamba checkpoints from long to short under a current hit bound."""
        assert self.lookup_client is not None

        bounded_tokens = token_ids[:max_cache_hit_length]
        group_request_configs = self._get_group_request_configs(
            request_configs,
            group_idx,
        )
        hashes, logical_lengths = self._build_mamba_checkpoint_hashes(
            bounded_tokens,
            include_tail=(max_cache_hit_length == len(token_ids)),
            request_configs=group_request_configs,
        )
        if not hashes:
            return 0

        group_lookup_id = self._get_group_lookup_id(req_id, group_idx)
        for hash_val, logical_length in reversed(
            list(zip(hashes, logical_lengths, strict=False))
        ):
            probe_lookup_id = f"{group_lookup_id}:probe:{logical_length}"
            alias_ids.append(probe_lookup_id)
            group_hit = self.lookup_client.lookup_cache(lookup_id=probe_lookup_id)
            if group_hit == -1:
                group_hit = self.lookup_client.lookup(
                    lookup_id=probe_lookup_id,
                    hashes=[hash_val],
                    offsets=[logical_length],
                    request_configs=group_request_configs,
                )
            if group_hit is None:
                return None
            if group_hit >= logical_length:
                return logical_length

        return 0

    def _lookup_hybrid_hit_tokens(
        self,
        req_id: str,
        token_ids: list[int],
        request_configs: Optional[dict],
    ) -> Optional[int]:
        """Lookup hybrid KV groups with a vLLM-style fixed-point reduction.

        This follows the same logic as kv_cache_coordinator.find_longest_cache_hit:
        1. First query all dense (full attention) groups to establish length A
        2. Use length A as max_cache_hit_length to query mamba groups
        3. If mamba reduces the length, adjust dense expectations (downward-closed)
        4. Iterate until convergence
        """
        assert self.lookup_client is not None
        alias_ids: list[str] = []
        dense_hits: dict[int, int] = {}
        dense_group_ids = [
            group_idx
            for group_idx in range(len(self.kv_cache_groups))
            if group_idx not in self.mamba_group_indices
        ]
        mamba_group_ids = sorted(self.mamba_group_indices)
        hit_length = len(token_ids)

        # Simple hybrid: 1 dense + 1 mamba, one iteration suffices
        is_simple_hybrid = len(dense_group_ids) == 1 and len(mamba_group_ids) == 1

        while True:
            curr_hit_length = hit_length

            # Step 1: Query all dense (full attention) groups first
            # Dense groups have downward-closed property: if length L is cached,
            # then all tokens < L are also cached
            for group_idx in dense_group_ids:
                lookup_id = self._get_group_lookup_id(req_id, group_idx)
                alias_ids.append(lookup_id)
                group_hit = dense_hits.get(group_idx)

                if group_hit is None:
                    # First time: query from remote
                    group_request_configs = self._get_group_request_configs(
                        request_configs,
                        group_idx,
                    )
                    group_hit = self.lookup_client.lookup_cache(lookup_id=lookup_id)
                    if group_hit == -1:
                        group_hit = self.lookup_client.lookup(
                            lookup_id=lookup_id,
                            token_ids=token_ids,
                            request_configs=group_request_configs,
                        )
                    if group_hit is None:
                        self._register_lookup_aliases(
                            req_id, list(dict.fromkeys(alias_ids))
                        )
                        return None
                    dense_hits[group_idx] = group_hit
                else:
                    # Reuse cached result: if curr_hit_length < previous hit_length,
                    # we can directly use curr_hit_length (downward-closed property)
                    group_hit = min(group_hit, curr_hit_length)

                curr_hit_length = min(curr_hit_length, group_hit)

            # Step 2: Query mamba groups with max_cache_hit_length from dense
            # Mamba align mode only caches at block boundaries, so we need
            # to find the longest checkpoint hit <= curr_hit_length
            for group_idx in mamba_group_ids:
                group_hit = self._lookup_longest_mamba_checkpoint_hit(
                    req_id=req_id,
                    group_idx=group_idx,
                    token_ids=token_ids,
                    request_configs=request_configs,
                    max_cache_hit_length=curr_hit_length,
                    alias_ids=alias_ids,
                )

                if group_hit is None:
                    self._register_lookup_aliases(
                        req_id, list(dict.fromkeys(alias_ids))
                    )
                    return None
                curr_hit_length = min(curr_hit_length, group_hit)

            # Step 3: Check convergence
            if curr_hit_length >= hit_length:
                # All groups accept the current length, converged
                break

            hit_length = curr_hit_length

            # For simple hybrid (1 dense + 1 mamba), one iteration suffices
            # because dense has downward-closed property
            if is_simple_hybrid:
                break

        self._register_lookup_aliases(req_id, list(dict.fromkeys(alias_ids)))
        return hit_length

    def _setup_metrics(self):
        """Setup metrics for monitoring data structures in the connector."""
        prometheus_logger = PrometheusLogger.GetInstanceOrNone()
        if prometheus_logger is None:
            logger.warning(
                "PrometheusLogger is not initialized, "
                "connector metrics will not be collected"
            )
            return

        # Set up metrics for scheduler-specific and general data structures
        metrics_map = {
            "_unfinished_requests": "scheduler_unfinished_requests_count",
            "load_specs": "connector_load_specs_count",
            "_request_trackers": "connector_request_trackers_count",
            "kv_caches": "connector_kv_caches_count",
            "layerwise_retrievers": "connector_layerwise_retrievers_count",
            "_invalid_block_ids": "connector_invalid_block_ids_count",
            "_requests_priority": "connector_requests_priority_count",
        }

        for attr_name, metric_name in metrics_map.items():
            if hasattr(self, attr_name):
                metric = getattr(prometheus_logger, metric_name)
                # Use a default argument in the lambda to capture
                # the current value of `attr_name`
                # to avoid issues with late binding in closures.
                metric.set_function(lambda name=attr_name: len(getattr(self, name)))

    def get_inference_info(self) -> dict:
        """Get inference information including vLLM config and related details.

        Returns:
            dict: Dictionary containing inference information
        """
        # Get vLLM config information
        vllm_config = self._vllm_config

        # Use vLLM config's string representation and add specific configs
        inference_info = {
            "vllm_version": VLLM_VERSION,
            "lmcache_version": utils.get_version(),
            "vllm_config": str(vllm_config),
            "model_config": {
                "model": getattr(vllm_config.model_config, "model", None),
                "dtype": str(getattr(vllm_config.model_config, "dtype", None)),
                "max_model_len": getattr(
                    vllm_config.model_config, "max_model_len", None
                ),
                "vocab_size": getattr(vllm_config.model_config, "vocab_size", None),
                "num_layers": getattr(
                    vllm_config.model_config, "get_num_layers", lambda _: None
                )(vllm_config.parallel_config),
                "num_attention_heads": getattr(
                    vllm_config.model_config, "get_num_attention_heads", lambda _: None
                )(vllm_config.parallel_config),
                "num_kv_heads": getattr(
                    vllm_config.model_config, "get_num_kv_heads", lambda _: None
                )(vllm_config.parallel_config),
                "head_size": getattr(
                    vllm_config.model_config, "get_head_size", lambda: None
                )(),
            },
            "cache_config": {
                "block_size": getattr(vllm_config.cache_config, "block_size", None),
                "cache_dtype": str(
                    getattr(vllm_config.cache_config, "cache_dtype", None)
                ),
                "gpu_memory_utilization": getattr(
                    vllm_config.cache_config, "gpu_memory_utilization", None
                ),
                "swap_space": getattr(vllm_config.cache_config, "swap_space", None),
                "enable_prefix_caching": getattr(
                    vllm_config.cache_config, "enable_prefix_caching", None
                ),
            },
        }

        return inference_info

    def get_inference_version(self) -> str:
        """Get vLLM version information.

        Returns:
            str: vLLM version string
        """
        return VLLM_VERSION

    def _build_kv_layer_groups(self):
        # Build KV layer groups structure if not already built
        if self.lmcache_engine is not None:
            assert len(self.kv_caches) > 0
            kv_layer_groups_manager = (
                self.lmcache_engine.metadata.kv_layer_groups_manager
            )
            kv_layer_groups_manager.build_kv_layer_groups(self.kv_caches)

    def _uses_hybrid_group_io(self) -> bool:
        """Whether this request should use group-aware hybrid IO paths."""
        return bool(self.mamba_group_indices)

    def _load_hybrid_request(self, request: ReqMeta) -> None:
        assert self.lmcache_engine is not None
        assert request.load_spec is not None

        tokens = request.token_ids
        vllm_cached_tokens = request.load_spec.vllm_cached_tokens
        lmcache_cached_tokens = request.load_spec.lmcache_cached_tokens

        for group_idx, group_slot_mapping_cpu in enumerate(request.group_slot_mappings):
            group_kvcaches = self._get_group_kvcaches(group_idx)
            if not group_kvcaches:
                continue

            group_cached_tokens = min(
                lmcache_cached_tokens,
                len(group_slot_mapping_cpu),
                len(tokens),
            )
            if group_cached_tokens <= 0:
                continue

            group_request_configs = self._get_group_request_configs(
                request.request_configs,
                group_idx,
            )
            group_slot_mapping = group_slot_mapping_cpu[:group_cached_tokens].to(
                self.device
            )
            group_lookup_id = self._get_group_lookup_id(request.req_id, group_idx)

            if group_idx in self.mamba_group_indices:
                group_block_size = (
                    request.group_block_sizes[group_idx]
                    if group_idx < len(request.group_block_sizes)
                    else self._block_size
                )
                if group_cached_tokens <= vllm_cached_tokens or group_cached_tokens < group_block_size:
                    continue

                key = self._build_mamba_checkpoint_key_for_length(
                    tokens,
                    group_cached_tokens,
                    include_tail=True,
                    request_configs=group_request_configs,
                )
                if key is None:
                    logger.error(
                        "Hybrid load request=%s group=%d has no checkpoint key for length %d",
                        request.req_id,
                        group_idx,
                        group_cached_tokens,
                    )
                    continue

                payload_start = group_cached_tokens - group_block_size
                payload_end = group_cached_tokens
                ret_mask = self.lmcache_engine.retrieve_by_keys(
                    tokens[:group_cached_tokens],
                    keys=[key],
                    starts=[payload_start],
                    ends=[payload_end],
                    lookup_id=group_lookup_id,
                    kvcaches=group_kvcaches,
                    slot_mapping=group_slot_mapping,
                    req_id=group_lookup_id,
                )
                logger.info(
                    "Hybrid load request=%s group=%d type=mamba hit=%d loaded=%d",
                    request.req_id,
                    group_idx,
                    group_cached_tokens,
                    int(ret_mask.sum().item()),
                )
            else:
                token_mask = torch.ones(group_cached_tokens, dtype=torch.bool)
                masked_token_count = (
                    vllm_cached_tokens
                    // self._lmcache_chunk_size
                    * self._lmcache_chunk_size
                )
                token_mask[: min(masked_token_count, group_cached_tokens)] = False
                ret_mask = self.lmcache_engine.retrieve(
                    tokens[:group_cached_tokens],
                    token_mask[:group_cached_tokens],
                    kvcaches=group_kvcaches,
                    slot_mapping=group_slot_mapping,
                    request_configs=group_request_configs,
                    req_id=group_lookup_id,
                )
                logger.info(
                    "Hybrid load request=%s group=%d type=full_attn hit=%d loaded=%d",
                    request.req_id,
                    group_idx,
                    group_cached_tokens,
                    int(ret_mask.sum().item()),
                )

    def _save_hybrid_request(self, request: ReqMeta) -> None:
        assert self.lmcache_engine is not None

        save_spec = request.save_spec
        if (save_spec is None or not save_spec.can_save) and self.kv_role != "kv_producer":
            return

        token_ids = request.token_ids
        if not token_ids:
            return

        if self.kv_role == "kv_producer":
            skip_leading_tokens = 0
        else:
            assert save_spec is not None
            skip_leading_tokens = save_spec.skip_leading_tokens
            if request.disagg_spec:
                skip_leading_tokens = min(
                    skip_leading_tokens,
                    request.disagg_spec.num_transferred_tokens,
                )

        for group_idx, group_slot_mapping_cpu in enumerate(request.group_slot_mappings):
            group_kvcaches = self._get_group_kvcaches(group_idx)
            if not group_kvcaches:
                continue

            group_token_count = min(len(token_ids), len(group_slot_mapping_cpu))
            if group_token_count <= 0:
                continue

            group_request_configs = self._get_group_request_configs(
                request.request_configs,
                group_idx,
            )
            group_slot_mapping = group_slot_mapping_cpu[:group_token_count].to(
                self.device
            )

            if group_idx in self.mamba_group_indices:
                checkpoint_length = self._get_current_mamba_checkpoint_length(
                    group_token_count,
                    include_tail=request.is_last_prefill,
                )
                if checkpoint_length is None or checkpoint_length <= skip_leading_tokens:
                    continue

                group_block_size = (
                    request.group_block_sizes[group_idx]
                    if group_idx < len(request.group_block_sizes)
                    else self._block_size
                )
                if checkpoint_length < group_block_size:
                    continue

                checkpoint_key = self._build_mamba_checkpoint_key_for_length(
                    token_ids,
                    checkpoint_length,
                    include_tail=request.is_last_prefill,
                    request_configs=group_request_configs,
                )
                if checkpoint_key is None:
                    continue

                sparse_start = checkpoint_length - group_block_size
                sparse_end = checkpoint_length
                self.lmcache_engine.store_by_keys(
                    token_ids[:checkpoint_length],
                    [checkpoint_key],
                    [sparse_start],
                    [sparse_end],
                    kvcaches=group_kvcaches,
                    slot_mapping=group_slot_mapping[:checkpoint_length],
                    request_configs=group_request_configs,
                    req_id=request.req_id,
                )
                logger.info(
                    "Hybrid save request=%s group=%d type=mamba checkpoint=%d",
                    request.req_id,
                    group_idx,
                    checkpoint_length,
                )
            else:
                group_skip_leading_tokens = min(skip_leading_tokens, group_token_count)
                group_skip_leading_tokens = (
                    group_skip_leading_tokens
                    // self._lmcache_chunk_size
                    * self._lmcache_chunk_size
                )
                if group_skip_leading_tokens == group_token_count:
                    continue

                store_mask = torch.ones(group_token_count, dtype=torch.bool)
                store_mask[:group_skip_leading_tokens] = False
                self.lmcache_engine.store(
                    token_ids[:group_token_count],
                    mask=store_mask,
                    kvcaches=group_kvcaches,
                    slot_mapping=group_slot_mapping,
                    offset=group_skip_leading_tokens,
                    transfer_spec=request.disagg_spec if group_idx == 0 else None,
                    request_configs=group_request_configs,
                    req_id=request.req_id,
                )
                logger.info(
                    "Hybrid save request=%s group=%d type=full_attn saved=%d",
                    request.req_id,
                    group_idx,
                    group_token_count - group_skip_leading_tokens,
                )

        if (
            save_spec is not None
            and get_pp_group().is_last_rank
            and self.kv_role != "kv_consumer"
        ):
            save_spec.skip_leading_tokens = len(token_ids)
            if request.disagg_spec:
                request.disagg_spec.num_transferred_tokens = len(token_ids)

    # TODO(chunxiaozheng): in the latest lmcache_connector, we use `register_kv_caches`
    #  to init self.kv_caches, we keep it in order to be compatible with old versions
    #  and will be removed in the future.
    @_lmcache_nvtx_annotate
    def _init_kv_caches_from_forward_context(self, forward_context: "ForwardContext"):
        for layer_name in forward_context.no_compile_layers:
            attn_layer = forward_context.no_compile_layers[layer_name]
            if not hasattr(attn_layer, "kv_cache"):
                logger.debug("The layer %s does not have kv_cache, skip it", layer_name)
                continue

            if layer_name not in self.kv_caches:
                self.kv_caches[layer_name] = attn_layer.kv_cache[
                    forward_context.virtual_engine
                ]

        self._build_kv_layer_groups()

    ####################
    # Worker side APIs
    ####################
    @_lmcache_nvtx_annotate
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        logger.info("Registering KV caches")
        # TODO(chunxiaozheng): `_init_kv_caches_from_forward_context` is
        #  not called, we should consider removing it.
        assert len(self.kv_caches) == 0 and len(kv_caches) > 0
        self.kv_caches = kv_caches
        self._build_kv_layer_groups()
        self._manager.post_init()

    @_lmcache_nvtx_annotate
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.
        """
        self.current_layer = 0

        if len(self.kv_caches) == 0:
            logger.warning(
                "Please update LMCacheConnector, "
                "use register_kv_caches to init kv_caches"
            )
            self._init_kv_caches_from_forward_context(forward_context)

        metadata = self._parent._get_connector_metadata()
        assert isinstance(metadata, LMCacheConnectorMetadata)

        assert len(self.kv_caches) > 0
        kvcaches = list(self.kv_caches.values())

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            logger.debug("In connector.start_load_kv, but the attn_metadata is None")
            return

        assert self.lmcache_engine is not None

        self.layerwise_retrievers = []

        for idx, request in enumerate(metadata.requests):
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            last_idx = idx

        for idx, request in enumerate(metadata.requests):
            # Update metrics for all requests that have a load_spec
            if request.load_spec is not None:
                self._stats_monitor.update_interval_vllm_hit_tokens(
                    request.load_spec.vllm_cached_tokens
                )
                self._stats_monitor.update_interval_prompt_tokens(
                    len(request.token_ids)
                )

            if request.load_spec is None or not request.load_spec.can_load:
                continue

            tokens = request.token_ids
            # TODO: have a pre-allocated buffer to hold the slot_mappings
            slot_mapping = request.slot_mapping.to(self.device)
            assert len(tokens) == len(slot_mapping)

            token_mask = torch.ones(len(tokens), dtype=torch.bool)
            masked_token_count = (
                request.load_spec.vllm_cached_tokens
                // self._lmcache_chunk_size
                * self._lmcache_chunk_size
            )
            token_mask[:masked_token_count] = False

            lmcache_cached_tokens = request.load_spec.lmcache_cached_tokens
            if self._uses_hybrid_group_io():
                self._load_hybrid_request(request)
                continue
            if self.use_layerwise:
                if idx == last_idx:
                    sync = True
                else:
                    sync = False
                # NOTE(Jiayi): Perform blending before layerwise prefix caching
                if self.enable_blending:
                    # TODO(Jiayi): Need to make prefix caching and blending compatible
                    self.blender.blend(
                        tokens[:lmcache_cached_tokens],
                        token_mask[:lmcache_cached_tokens],
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping[:lmcache_cached_tokens],
                    )
                else:
                    layerwise_retriever = self.lmcache_engine.retrieve_layer(
                        tokens[:lmcache_cached_tokens],
                        token_mask[:lmcache_cached_tokens],
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping[:lmcache_cached_tokens],
                        sync=sync,
                    )
                    # NOTE: retrieve for two layers at the first layer
                    next(layerwise_retriever)
                    next(layerwise_retriever)
                    self.layerwise_retrievers.append(("all", layerwise_retriever))
            else:
                ret_token_mask = self.lmcache_engine.retrieve(
                    tokens[:lmcache_cached_tokens],
                    token_mask[:lmcache_cached_tokens],
                    kvcaches=kvcaches,
                    slot_mapping=slot_mapping[:lmcache_cached_tokens],
                    request_configs=request.request_configs,
                    req_id=request.req_id,
                )

                # Check the result
                num_retrieved_tokens = ret_token_mask.sum().item()
                num_expected_tokens = (
                    lmcache_cached_tokens - request.load_spec.vllm_cached_tokens
                )
                if num_retrieved_tokens < num_expected_tokens:
                    logger.error(
                        "Request %s"
                        "The number of retrieved tokens is less than the "
                        "expected number of tokens! This should not happen!",
                        request.req_id,
                    )
                    logger.error(
                        "Num retrieved tokens: %d, num expected tokens: %d",
                        num_retrieved_tokens,
                        num_expected_tokens,
                    )
                    """
                    Report failed block IDs in case of partial failure.
                    """
                    missing_blocks = self.record_failed_blocks(
                        request.req_id,
                        token_mask[:lmcache_cached_tokens],
                        ret_token_mask,
                        slot_mapping[:lmcache_cached_tokens],
                    )
                    self._invalid_block_ids.update(missing_blocks)

    def record_failed_blocks(
        self,
        request_id: str,
        expected_mask: torch.Tensor,
        ret_mask: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> set[int]:
        """Record block IDs associated with failed load attempts.

        Args:
            request_id: request id from vLLM.
            expected_mask: Boolean tensor indicating which tokens were expected to
                be loaded from LMCache. True means the token should be loaded,
                False means the token is already cached in vLLM and does not need
                to be loaded from LMCache.
            ret_mask: Boolean tensor indicating which tokens were actually
                successfully retrieved from LMCache. True means the token was
                successfully loaded. For example, if 256 tokens are expected to be
                loaded, but only 192 tokens are successfully loaded, then the
                ret_mask will be a tensor of 256 items like [T, T, ..., F, F, ...]
                where the first 192 elements are True and the last 64 elements
                are False.
            slot_mapping: Tensor indicating slot IDs for each token. The block
                ID is computed by dividing the slot ID by the block size.

        Example:
            expected_mask = [F, T, T, T] meaning the 1st is in vLLM cache
            ret_mask = [F, T, F, F] meaning failure from loading the 3rd
            missing_mask = expected_mask & ~ret_mask = [F, F, T, T]
            missing_indices = [2, 3]
            then missing_blocks is calculated from slot_mapping and missing_indices

        Returns:
            set[int]: Set of block IDs that failed to load.
        """

        if expected_mask.numel() == 0:
            return set()

        expected_mask_cpu = expected_mask.to(device="cpu", dtype=torch.bool)
        ret_mask_cpu = ret_mask.to(device="cpu", dtype=torch.bool)

        if ret_mask_cpu.shape[0] != expected_mask_cpu.shape[0]:
            logger.debug("expected_mask_cpu.shape[0] != ret_mask_cpu.shape[0]")
            return set()

        missing_mask = expected_mask_cpu & ~ret_mask_cpu
        if not torch.any(missing_mask):
            return set()

        missing_indices = torch.nonzero(missing_mask, as_tuple=False).view(-1)
        if missing_indices.numel() == 0:
            return set()

        slot_mapping_cpu = slot_mapping.to(device="cpu", dtype=torch.long)
        if slot_mapping_cpu.shape[0] > missing_mask.shape[0]:
            slot_mapping_cpu = slot_mapping_cpu[: missing_mask.shape[0]]

        missing_blocks_tensor = torch.unique(
            slot_mapping_cpu[missing_indices] // self._block_size
        )
        missing_blocks = {int(block.item()) for block in missing_blocks_tensor}

        if not missing_blocks:
            return set()

        logger.warning(
            "Request %s failed to load %d tokens across %d blocks",
            request_id,
            missing_indices.numel(),
            len(missing_blocks),
        )
        return missing_blocks

    @_lmcache_nvtx_annotate
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        if self.layerwise_retrievers:
            logger.debug("Waiting for layer %s to be loaded", self.current_layer)

        # Wait for the layer to be loaded
        for layerwise_retriever_tuple in self.layerwise_retrievers:
            # Unpack the tuple: (layer_type, retriever)
            if isinstance(layerwise_retriever_tuple, tuple):
                layer_type, layerwise_retriever = layerwise_retriever_tuple
            else:
                # Backward compatibility: old format without tuple
                layerwise_retriever = layerwise_retriever_tuple
                layer_type = "all"

            ret_token_mask = next(layerwise_retriever)

            if self.current_layer == self.num_layers - 1:
                assert ret_token_mask is not None
                num_retrieved_tokens = ret_token_mask.sum().item()
                logger.info("Retrieved %s tokens from %s layers", num_retrieved_tokens, layer_type)

        if self.layerwise_retrievers:
            self.current_layer += 1

        return

    @_lmcache_nvtx_annotate
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        """Start saving the a layer of KV cache from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        assert self.lmcache_engine is not None

        if not self.use_layerwise:
            return

        if self.kv_role == "kv_consumer":
            # Don't do save if the role is kv_consumer
            return
        if self._parent._connector_metadata is None:
            logger.warning(
                "In connector.save_kv_layer, but the connector metadata is None"
            )
            return
        connector_metadata = self._parent._get_connector_metadata()
        assert isinstance(connector_metadata, LMCacheConnectorMetadata)

        if self._uses_hybrid_group_io():
            for request in connector_metadata.requests:
                token_len = len(request.token_ids)
                if token_len % self._get_mamba_alignment_tokens() != 0:
                    logger.error(
                        "Hybrid save request=%s has token length %d not divisible by mamba alignment tokens %d, the state is not aligned with full attention",
                        request.req_id,
                        token_len,
                        self._get_mamba_alignment_tokens(),
                    )
                    continue
                if request.req_id in self._hybrid_saved_reqs:
                    continue
                self._save_hybrid_request(request)
                self._hybrid_saved_reqs.add(request.req_id)
            return

        assert len(self.kv_caches) > 0

        kvcaches = list(self.kv_caches.values())
        is_first = True

        for request in connector_metadata.requests:
            save_spec = request.save_spec
            if (
                save_spec is None or not save_spec.can_save
            ) and self.kv_role != "kv_producer":
                continue

            layerwise_storer = self._layerwise_save_storers.get(request.req_id)
            if layerwise_storer is None:
                token_ids = request.token_ids
                assert isinstance(token_ids, list)

                slot_mapping = request.slot_mapping
                assert isinstance(slot_mapping, torch.Tensor)
                assert len(slot_mapping) == len(token_ids)

                # TODO: have a pre-allocated buffer to hold the slot_mappings
                slot_mapping = slot_mapping.to(self.device)

                if self.kv_role == "kv_producer":
                    skip_leading_tokens = 0
                else:
                    assert save_spec is not None
                    skip_leading_tokens = save_spec.skip_leading_tokens

                    if skip_leading_tokens == len(token_ids):
                        continue  # skip this request
                    # Align to lmcache chunk size
                    skip_leading_tokens = (
                        skip_leading_tokens
                        // self._lmcache_chunk_size
                        * self._lmcache_chunk_size
                    )

                store_mask = torch.ones(len(token_ids), dtype=torch.bool)
                store_mask[:skip_leading_tokens] = False

                logger.debug(
                    "Storing KV cache for %d out of %d tokens "
                    "(skip_leading_tokens=%d) for request %s",
                    len(token_ids) - skip_leading_tokens,
                    len(token_ids),
                    skip_leading_tokens,
                    request.req_id,
                )

                # TODO (Jiayi): need to make layerwise storing
                # compatible with disagg spec
                layerwise_storer = self.lmcache_engine.store_layer(
                    token_ids,
                    mask=store_mask,
                    kvcaches=kvcaches,
                    slot_mapping=slot_mapping,
                    offset=skip_leading_tokens,
                    sync=is_first,
                    req_id=request.req_id,
                )
                self._layerwise_save_storers[request.req_id] = layerwise_storer
                if is_first:
                    is_first = False

            next(layerwise_storer)

    @_lmcache_nvtx_annotate
    def wait_for_save(self):
        """Blocking until the KV cache is saved to the connector buffer."""

        connector_metadata = self._parent._get_connector_metadata()
        assert isinstance(connector_metadata, LMCacheConnectorMetadata)

        if self.kv_role == "kv_consumer":
            # Don't do save if the role is kv_consumer
            return

        if self._uses_hybrid_group_io():
            for request in connector_metadata.requests:
                self._clear_lookup_aliases(request.req_id)
                if self.lmcache_engine is not None:
                    self.lmcache_engine.lookup_unpin(request.req_id)
            self._hybrid_saved_reqs.clear()
            return

        if self.use_layerwise:
            for request in connector_metadata.requests:
                layerwise_storer = self._layerwise_save_storers.pop(
                    request.req_id, None
                )
                if layerwise_storer is not None:
                    next(layerwise_storer)
                # unpin the kv caches according to req_id
                self.lmcache_engine.lookup_unpin(request.req_id)
                self._clear_lookup_aliases(request.req_id)
            return

        assert len(self.kv_caches) > 0
        kvcaches = list(self.kv_caches.values())

        assert self.lmcache_engine is not None

        for request in connector_metadata.requests:
            # unpin the kv caches according to req_id
            self.lmcache_engine.lookup_unpin(request.req_id)
            self._clear_lookup_aliases(request.req_id)

            save_spec = request.save_spec
            if (
                save_spec is None or not save_spec.can_save
            ) and self.kv_role != "kv_producer":
                continue

            token_ids = request.token_ids

            slot_mapping = request.slot_mapping
            assert isinstance(slot_mapping, torch.Tensor)
            assert len(slot_mapping) == len(token_ids)

            # TODO: have a pre-allocated buffer to hold the slot_mappings
            slot_mapping = slot_mapping.to(self.device)

            skip_leading_tokens = save_spec.skip_leading_tokens
            # shared storage disaggregation will not have a disagg_spec passed in
            if self.kv_role == "kv_producer" and request.disagg_spec:
                skip_leading_tokens = min(
                    skip_leading_tokens, request.disagg_spec.num_transferred_tokens
                )

            if skip_leading_tokens == len(token_ids):
                continue  # skip this request
            # Align to lmcache chunk size
            skip_leading_tokens = (
                skip_leading_tokens
                // self._lmcache_chunk_size
                * self._lmcache_chunk_size
            )

            store_mask = torch.ones(len(token_ids), dtype=torch.bool)
            store_mask[:skip_leading_tokens] = False

            logger.debug(
                "Storing KV cache for %d out of %d tokens "
                "(skip_leading_tokens=%d) for request %s",
                len(token_ids) - skip_leading_tokens,
                len(token_ids),
                skip_leading_tokens,
                request.req_id,
            )

            is_last_prefill = request.is_last_prefill
            if is_last_prefill:
                if request.disagg_spec:
                    request.disagg_spec.is_last_prefill = True
            else:
                if not self.enable_blending:
                    token_len = len(token_ids)
                    aligned_token_len = (
                        token_len // self._lmcache_chunk_size * self._lmcache_chunk_size
                    )
                    token_ids = token_ids[:aligned_token_len]
                    store_mask = store_mask[:aligned_token_len]
                    slot_mapping = slot_mapping[:aligned_token_len]

            self.lmcache_engine.store(
                token_ids,
                mask=store_mask,
                kvcaches=kvcaches,
                slot_mapping=slot_mapping,
                offset=skip_leading_tokens,
                transfer_spec=request.disagg_spec,
                request_configs=request.request_configs,
                req_id=request.req_id,
            )

            # Update skip_leading_tokens only on last rank to ensure
            # each PP stage stores its own KV cache
            if get_pp_group().is_last_rank:
                # NOTE(Jiayi): We assume all tokens are saved
                save_spec.skip_leading_tokens = len(token_ids)
                if request.disagg_spec:
                    request.disagg_spec.num_transferred_tokens = len(token_ids)

    @_lmcache_nvtx_annotate
    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        return None, None

    def get_block_ids_with_load_errors(self) -> set[int]:
        invalid_blocks = self._invalid_block_ids.copy()
        self._invalid_block_ids.clear()
        return invalid_blocks

    @_lmcache_nvtx_annotate
    def shutdown(self):
        """Shutdown the connector by delegating to LMCacheManager."""
        logger.info("Starting LMCacheConnector shutdown...")
        self._manager.stop_services()

    ###################
    # Scheduler side APIs
    ####################

    @_lmcache_nvtx_annotate
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> Optional[int]:
        """
        Check for external KV cache hit.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        # Ignore DP attention mock requests
        if request.request_id.startswith("mock_req"):
            return 0
        # to handle preempted requests, we want `get_num_new_matched_tokens` to be
        # idempotent under the condition that `update_state_after_alloc` is NOT called
        # then the two side-effects that must be idempotent are:
        # 1. lookup_client caches a result
        #     uncached in `update_state_after_alloc` if this request can be scheduled
        # 2. cache engine will pin the KV caches for the request
        #     unpinned in `wait_for_save` if this request can be scheduled
        if self.kv_role == "kv_producer" and not hasattr(
            self.lookup_client, "supports_producer_reuse"
        ):
            return 0

        req_id = request.request_id

        # lookup_client is always initialized for scheduler role
        assert self.lookup_client is not None

        if (
            num_external_hit_tokens := self.lookup_client.lookup_cache(lookup_id=req_id)
        ) != -1:
            # -1 means no result cached
            # None or int means ongoing (async) or cached result
            logger.debug(
                f"Found {num_external_hit_tokens} hit tokens for request"
                f" {req_id} in the lookup cache."
            )
        else:
            logger.debug(f"Looking up cache for the first time for request {req_id}!")
            self._requests_priority[req_id] = getattr(request, "priority", 0)

            # token_ids = request.prompt_token_ids
            # all token ids covers the preemption case
            token_ids = request.all_token_ids

            # If the request has multimodal hashes, apply them to the token ids
            mm_hashes, mm_positions = extract_mm_features(request)
            if mm_hashes and mm_positions:
                # TODO(Jiayi): Optimize this
                token_ids = torch.tensor(request.prompt_token_ids)
                apply_mm_hashes_to_token_ids(token_ids, mm_hashes, mm_positions)
                token_ids = token_ids.tolist()

            request_configs = extract_request_configs(request.sampling_params)
            if self.skip_last_n_tokens > 0:
                token_ids = token_ids[: -self.skip_last_n_tokens]

            if self.mamba_group_indices:
                num_external_hit_tokens = self._lookup_hybrid_hit_tokens(
                    req_id=req_id,
                    token_ids=token_ids,
                    request_configs=request_configs,
                )
            else:
                num_external_hit_tokens = self.lookup_client.lookup(
                    token_ids,
                    lookup_id=req_id,
                    request_configs=request_configs,
                )

        if num_external_hit_tokens is None:
            logger.debug(
                "Reqid: %s, Total tokens %d, Inference Engine computed tokens: %d, "
                "LMCache hit tokens: None.",
                req_id,
                request.num_tokens,
                num_computed_tokens,
            )
            return None

        # When prompt length is divisible by the block size and all
        # blocks are cached, we need to recompute the last token.
        # This will be removed in the future if vLLM's scheduler provides
        # a better support for this case.
        need_to_allocate = num_external_hit_tokens - num_computed_tokens

        # In, full-prompt-hit case, we need to recompute the last token
        if num_external_hit_tokens == request.num_tokens:
            need_to_allocate -= 1

        # Check if hit tokens meet the minimum for retrieve
        # If below minimum, skip retrieve but still record hit tokens
        # for skip_leading_tokens to avoid re-storing existing chunks
        min_retrieve = self.config.min_retrieve_tokens
        below_min_retrieve = min_retrieve > 0 and need_to_allocate < min_retrieve

        if below_min_retrieve:
            logger.info(
                "Reqid: %s, Total tokens %d, Inference Engine computed tokens: %d, "
                "LMCache hit tokens: %d, but need to load: %d < min_retrieve %d, "
                "skip retrieve but record for save skip",
                req_id,
                request.num_tokens,
                num_computed_tokens,
                num_external_hit_tokens,
                max(need_to_allocate, 0),
                min_retrieve,
            )
        else:
            logger.info(
                "Reqid: %s, Total tokens %d, Inference Engine computed tokens: %d, "
                "LMCache hit tokens: %d, need to load: %d",
                req_id,
                request.num_tokens,
                num_computed_tokens,
                num_external_hit_tokens,
                max(need_to_allocate, 0),
            )

        self.load_specs[req_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            lmcache_cached_tokens=num_external_hit_tokens,
            can_load=False,
            mamba_alignment_tokens=(
                self._get_mamba_alignment_tokens()
                if self.mamba_group_indices
                else None
            ),
        )

        if below_min_retrieve or need_to_allocate <= 0:
            return 0

        # TODO: Align to vLLM block size. Should test whether it can be removed
        # need_to_allocate = need_to_allocate // self._block_size * \
        #        self._block_size

        return need_to_allocate

    @_lmcache_nvtx_annotate
    def update_state_after_alloc(self, request: "Request", num_external_tokens: int):
        """
        Update KVConnector state after temporary buffer alloc.

        For SharedStorageConnector, update _request_needs_load
        if the CacheManager this allocated blocks for us.
        """

        # Clear local status in lookup client when a new request is
        # successfully scheduled.
        assert self.lookup_client is not None
        self.lookup_client.clear_lookup_status(request.request_id)
        self._clear_lookup_aliases(request.request_id)

        kv_transfer_params = (
            request.kv_transfer_params
            if hasattr(request, "kv_transfer_params")
            else None
        )

        if kv_transfer_params is not None and "disagg_spec" in kv_transfer_params:
            req_disagg_spec = kv_transfer_params["disagg_spec"]

            receiver_id = req_disagg_spec["receiver_host"] + str(
                req_disagg_spec["receiver_init_port"]
            )

            disagg_spec = DisaggSpec(
                req_id=req_disagg_spec["req_id"],
                receiver_id=receiver_id,
                receiver_host=req_disagg_spec["receiver_host"],
                receiver_init_port=req_disagg_spec["receiver_init_port"],
                receiver_alloc_port=req_disagg_spec["receiver_alloc_port"],
            )

            tmp_disagg_tracker[request.request_id] = disagg_spec
        self._unfinished_requests[request.request_id] = request

        if request.request_id not in self.load_specs:
            # No KV tokens from external KV cache, return
            return

        if num_external_tokens == 0:
            # No need to load anything
            self.load_specs[request.request_id].can_load = False
            return

        recalc_last = (
            1
            if (
                self.load_specs[request.request_id].lmcache_cached_tokens
                == request.num_tokens
            )
            else 0
        )
        assert (
            num_external_tokens
            == self.load_specs[request.request_id].lmcache_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
            - recalc_last
        ), (
            f"Mismatch in tokens to load: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].lmcache_cached_tokens} "
            "(tokens in lmcache) - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens} "
            "(tokens in vllm) - "
            f"{recalc_last} "
            "(full lmcache hits subtracts last token to recalculate logits)"
            f" for request {request.request_id}"
        )

        self.load_specs[request.request_id].can_load = True

    @_lmcache_nvtx_annotate
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Attach the connector metadata to the request object.

        This function should NOT modify other fields in the scheduler_output
        except the `kv_connector_metadata` field.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """

        force_skip_save = self.kv_role == "kv_consumer" or self.force_skip_save

        meta = LMCacheConnectorMetadata()

        for finished_req_id in scheduler_output.finished_req_ids:
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)

        # We should load KV for:
        # 1. new requests
        # 2. preempted requests (once per recovery)
        # can_load will only be True if `update_state_after_alloc` has been called
        # which only happens when vLLM's KV manager has space to receive KV from LMCache
        for request in scheduler_output.scheduled_new_reqs:
            # Ignore DP attention mock requests
            if request.req_id.startswith("mock_req"):
                continue
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            lmcache_cached_tokens = 0
            if load_spec is not None:
                lmcache_cached_tokens = load_spec.lmcache_cached_tokens
            request_priority = self._requests_priority.pop(request.req_id, 0)

            skip_save = force_skip_save or (
                self.config.priority_limit is not None
                and request_priority > self.config.priority_limit
            )

            request_tracker = RequestTracker.from_new_request(
                self.config,
                request,
                num_tokens_to_compute,
                lmcache_cached_tokens,
                skip_save,
            )
            self._request_trackers[request.req_id] = request_tracker

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._lmcache_chunk_size,
                load_spec=load_spec,
                discard_partial_chunks=self._discard_partial_chunks,
                save_decode_cache=self.config.save_decode_cache,
                group_block_sizes=self.group_block_sizes,
                mamba_group_indices=tuple(sorted(self.mamba_group_indices)),
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        cached_reqs = scheduler_output.scheduled_cached_reqs

        # NOTE: For backward compatibility with vllm version < 0.9.2,
        # In the latest vllm version, the type of scheduled_cached_reqs has
        # changed from list to object `CachedRequestData`
        if isinstance(cached_reqs, list):
            for i, req in enumerate(cached_reqs):
                load_spec = self.load_specs.pop(req.req_id, None)
                lmcache_cached_tokens = 0
                vllm_cached_tokens = 0
                if load_spec is not None:
                    lmcache_cached_tokens = load_spec.lmcache_cached_tokens
                    vllm_cached_tokens = load_spec.vllm_cached_tokens
                request_tracker = self._request_trackers[req.req_id]

                # Pass all_token_ids for preempted requests to restore
                # token_ids correctly for chunk key computation
                all_token_ids = None
                if req.resumed_from_preemption:
                    vllm_request = self._unfinished_requests.get(req.req_id)
                    assert vllm_request is not None, (
                        f"Preempted request {req.req_id} not found "
                        "in _unfinished_requests"
                    )
                    all_token_ids = list(vllm_request.all_token_ids)

                request_tracker.update(
                    req.new_token_ids,
                    req.new_block_ids,
                    req.resumed_from_preemption,
                    lmcache_cached_tokens=lmcache_cached_tokens,
                    vllm_cached_tokens=vllm_cached_tokens,
                    all_token_ids=all_token_ids,
                )

                req_meta = ReqMeta.from_request_tracker(
                    request_tracker,
                    self._block_size,
                    self._lmcache_chunk_size,
                    load_spec=load_spec,
                    discard_partial_chunks=self._discard_partial_chunks,
                    save_decode_cache=self.config.save_decode_cache,
                    group_block_sizes=self.group_block_sizes,
                    mamba_group_indices=tuple(sorted(self.mamba_group_indices)),
                )
                if req_meta is not None:
                    meta.add_request(req_meta)
            return meta

        for i, req_id in enumerate(cached_reqs.req_ids):
            request_tracker = self._request_trackers[req_id]
            num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
            # TODO: this is a dangerous reference to the request object inside vllm
            if request := self._unfinished_requests.get(req_id):
                num_current_tokens = request.num_computed_tokens
                new_token_ids = request.all_token_ids[
                    num_current_tokens : num_current_tokens + num_new_tokens
                ]
            else:
                raise ValueError(
                    f"Request {req_id} is not in _unfinished_requests, "
                    f"but it is scheduled to be cached"
                )
            new_block_ids = cached_reqs.new_block_ids[i]

            load_spec = self.load_specs.pop(req_id, None)
            lmcache_cached_tokens = 0
            vllm_cached_tokens = 0
            if load_spec is not None:
                lmcache_cached_tokens = load_spec.lmcache_cached_tokens
                vllm_cached_tokens = load_spec.vllm_cached_tokens

            # Handle both old and new versions of CachedRequestData
            if hasattr(cached_reqs, "resumed_req_ids"):
                # New version with resumed_req_ids
                preempted = req_id in cached_reqs.resumed_req_ids
            elif hasattr(cached_reqs, "resumed_from_preemption"):
                # Old version with resumed_from_preemption
                preempted = cached_reqs.resumed_from_preemption[i]
            else:
                # This case should not be reached with supported vLLM versions.
                # Raising an error is safer than assuming not preempted.
                raise AttributeError(
                    f"Unable to determine preemption status for request {req_id}. "
                    f"This might be due to an unsupported vLLM version."
                )
            if preempted:
                assert load_spec is not None, (
                    f"Request {req_id} is preempted but was not given a load spec"
                )
                # num_computed_tokens should be reset to 0 during preemption
                # and then set to the number of already cached tokens (maxxing
                # prefix caching and lmcache)
                # this assumption is crucial for the update() call of RequestTracker
                assert request.num_computed_tokens == max(
                    lmcache_cached_tokens, load_spec.vllm_cached_tokens
                ), (
                    f"Preempted request {req_id} has "
                    f"num_computed_tokens {request.num_computed_tokens} "
                    "but max(lmcache_cached_tokens, vllm_cached_tokens) = "
                    f"{max(lmcache_cached_tokens, vllm_cached_tokens)}"
                )

            # When retrieve fail, vllm will call _handle_invalid_blocks to
            # reset request.num_computed_tokens, this will lead to
            # request_tracker.token_ids being not matched with vllm
            if num_current_tokens < len(request_tracker.token_ids):
                logger.warning(
                    "Request %s rolled back from %d to %d tokens; "
                    "truncating tracker state.",
                    req_id,
                    len(request_tracker.token_ids),
                    num_current_tokens,
                )
                num_token_slots = (
                    len(request_tracker.allocated_block_ids) * self._block_size
                )
                tokens_to_keep = num_current_tokens
                if num_token_slots < num_current_tokens:
                    logger.warning(
                        "Request %s tracker has %d token slots but %d tokens; "
                        "capping token_ids to slot capacity.",
                        req_id,
                        num_token_slots,
                        num_current_tokens,
                    )
                    tokens_to_keep = num_token_slots

                request_tracker.token_ids = list(request.all_token_ids[:tokens_to_keep])
                request_tracker.num_saved_tokens = min(
                    request_tracker.num_saved_tokens, tokens_to_keep
                )

            # Pass all_token_ids for preempted requests to restore
            # token_ids correctly for chunk key computation
            all_token_ids = list(request.all_token_ids) if preempted else None

            request_tracker.update(
                new_token_ids,
                new_block_ids,
                preempted=preempted,
                lmcache_cached_tokens=lmcache_cached_tokens,
                vllm_cached_tokens=vllm_cached_tokens,
                all_token_ids=all_token_ids,
            )

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._lmcache_chunk_size,
                load_spec=load_spec,
                discard_partial_chunks=self._discard_partial_chunks,
                save_decode_cache=self.config.save_decode_cache,
                group_block_sizes=self.group_block_sizes,
                mamba_group_indices=tuple(sorted(self.mamba_group_indices)),
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        return meta

    @_lmcache_nvtx_annotate
    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        # Layerwise save uses request-scoped generators. If request finishes
        # without entering wait_for_save (abort/error/evict path), make sure
        # we release the generator entry to avoid leaking state.
        if getattr(self, "use_layerwise", False) and hasattr(
            self, "_layerwise_save_storers"
        ):
            self._layerwise_save_storers.pop(request.request_id, None)
        self._hybrid_saved_reqs.discard(request.request_id)
        self._clear_lookup_aliases(request.request_id)

        # Cleanup if request was aborted
        if request.status == RequestStatus.FINISHED_ABORTED and self.async_loading:
            # Cancel any ongoing async lookup and prefetch tasks on workers
            lookup_id = request.request_id
            assert self.lookup_client is not None
            self.lookup_client.cancel_lookup(lookup_id)  # type: ignore[attr-defined]

        params = (
            request.kv_transfer_params
            if hasattr(request, "kv_transfer_params")
            else None
        )
        return_params = None

        # NOTE: Used to stream back the first token
        # for disagg prefill
        if params is not None and "ret_first_tok" in params:
            return_params = {
                "first_tok": request._output_token_ids[0],
            }

        return False, return_params

    def _build_slot_mapping_for_blocks(
        self,
        block_ids: list[int],
        block_size: int,
        aligned_token_len: int,
    ) -> torch.Tensor:
        """Build slot mapping tensor for given block IDs.

        Args:
            block_ids: List of block IDs to map
            block_size: Size of each block
            aligned_token_len: Total number of tokens to map

        Returns:
            Tensor mapping token positions to slots
        """
        return _build_slot_mapping_from_block_ids(
            block_ids,
            block_size,
            aligned_token_len,
        ).to(self.device)

    @_lmcache_nvtx_annotate
    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """
        Called when a request has finished for all kv cache groups,
        before its blocks are freed for each group.

        For Hybrid models with Mamba layers:
        - Full Attention groups: save all tokens
        - Mamba groups (mode='align'): save only up to the last aligned boundary
        - Mamba groups (other modes): skip saving to remote KV

        Args:
            request: The finished request
            block_ids: Block IDs for each KV cache group

        Returns:
            Tuple of (should_block_return, kv_transfer_params)
        """
        params = (
            request.kv_transfer_params
            if hasattr(request, "kv_transfer_params")
            else None
        )
        return_params = None

        # NOTE: Used to stream back the first token for disagg prefill
        if params is not None and "ret_first_tok" in params:
            return_params = {
                "first_tok": request._output_token_ids[0],
            }

        # Skip if no KV cache config
        if self._vllm_config.kv_cache_config is None:
            return False, return_params

        # Skip if no engine (scheduler role)
        if self.lmcache_engine is None:
            return False, return_params

        # Skip if consumer role
        if self.kv_role == "kv_consumer":
            return False, return_params

        from vllm.v1.kv_cache_interface import MambaSpec, FullAttentionSpec

        # Process each group independently
        kv_cache_config = self._vllm_config.kv_cache_config
        pending_puts = []
        base_request_configs = extract_request_configs(
            getattr(request, "sampling_params", None)
        )

        for group_idx, (group_block_ids, kv_cache_group) in enumerate(
            zip(block_ids, kv_cache_config.kv_cache_groups)
        ):
            group_spec = kv_cache_group.kv_cache_spec
            is_mamba = isinstance(group_spec, MambaSpec)
            is_full_attn = isinstance(group_spec, (FullAttentionSpec,))

            # Determine if we should save this group
            should_save = True
            if is_mamba:
                mamba_spec = group_spec
                if mamba_spec.mamba_cache_mode != "align":
                    # Skip Mamba layers that are not in align mode
                    logger.debug(
                        "request_finished_all_groups: Skipping Mamba group %d "
                        "(mode='%s') for request %s",
                        group_idx,
                        mamba_spec.mamba_cache_mode,
                        request.request_id,
                    )
                    should_save = False

            if not should_save:
                continue

            # Get token IDs for this request
            token_ids = request.token_ids
            if not token_ids:
                continue

            group_request_configs = self._get_group_request_configs(
                base_request_configs,
                group_idx,
            )

            # Get skip_leading_tokens from request's save_spec if available
            # This tracks how many tokens have already been saved in previous steps
            skip_leading_tokens = 0
            if hasattr(request, 'save_spec') and request.save_spec is not None:
                skip_leading_tokens = getattr(request.save_spec, 'skip_leading_tokens', 0)
                # Align to chunk size (same logic as in save_kv_layer)
                skip_leading_tokens = (
                    skip_leading_tokens // self._lmcache_chunk_size
                    * self._lmcache_chunk_size
                )

            # Calculate how many tokens to save
            block_size = group_spec.block_size
            num_blocks = len(group_block_ids)
            num_tokens_with_blocks = num_blocks * block_size

            # Clamp to actual token count
            num_tokens_with_blocks = min(num_tokens_with_blocks, len(token_ids))

            if num_tokens_with_blocks <= 0:
                continue

            # Get kv_caches for this group only
            group_kv_caches = [
                self.kv_caches[layer_name]
                for layer_name in kv_cache_group.layer_names
                if layer_name in self.kv_caches
            ]

            if not group_kv_caches:
                continue

            if is_mamba:
                checkpoint_length = self._get_current_mamba_checkpoint_length(
                    num_tokens_with_blocks,
                    include_tail=True,
                )
                if checkpoint_length is None or checkpoint_length <= skip_leading_tokens:
                    continue
                full_slot_mapping = self._build_slot_mapping_for_blocks(
                    group_block_ids,
                    block_size,
                    checkpoint_length,
                )
                checkpoint_key = self._build_mamba_checkpoint_key_for_length(
                    token_ids,
                    checkpoint_length,
                    include_tail=True,
                    request_configs=group_request_configs,
                )
                if checkpoint_key is None or checkpoint_length < block_size:
                    continue

                sparse_start = checkpoint_length - block_size
                sparse_end = checkpoint_length
                self.lmcache_engine.store_by_keys(
                    token_ids[:checkpoint_length],
                    [checkpoint_key],
                    [sparse_start],
                    [sparse_end],
                    kvcaches=group_kv_caches,
                    slot_mapping=full_slot_mapping,
                    request_configs=group_request_configs,
                    req_id=request.request_id,
                )
                pending_puts.append({
                    'group_idx': group_idx,
                    'is_mamba': True,
                    'num_tokens': sparse_end - sparse_start,
                    'start_idx': sparse_start,
                    'end_idx': sparse_end,
                })
                continue

            # Skip already saved tokens
            start_idx = min(skip_leading_tokens, num_tokens_with_blocks)
            end_idx = num_tokens_with_blocks
            num_tokens_to_save = end_idx - start_idx

            if num_tokens_to_save <= 0:
                logger.debug(
                    "request_finished_all_groups: All tokens already saved "
                    "(skip=%d, total=%d) for group %d, request %s",
                    skip_leading_tokens, num_tokens_with_blocks,
                    group_idx, request.request_id
                )
                continue

            # Get the tokens to save (unsaved portion only)
            tokens_to_save = token_ids[start_idx:end_idx]

            # Build slot mapping for this group (only for unsaved tokens)
            # Need to map from [start_idx:end_idx] to the corresponding blocks
            # For block-aligned saving, we need to find which blocks contain these tokens
            start_block_idx = start_idx // block_size
            end_block_idx = (end_idx + block_size - 1) // block_size
            relevant_block_ids = group_block_ids[start_block_idx:end_block_idx]

            group_slot_mapping = self._build_slot_mapping_for_blocks(
                block_ids=relevant_block_ids,
                block_size=block_size,
                aligned_token_len=num_tokens_to_save,
            )

            logger.info(
                "request_finished_all_groups: Saving group %d (%s), request=%s, "
                "tokens=%d-%d (total=%d, skip=%d), blocks=%d-%d",
                group_idx,
                "Mamba" if is_mamba else "FullAttn",
                request.request_id,
                start_idx, end_idx,
                num_tokens_with_blocks,
                skip_leading_tokens,
                start_block_idx, end_block_idx,
            )

            # Build store mask (only unsaved tokens are marked as True)
            store_mask = torch.ones(len(tokens_to_save), dtype=torch.bool, device=self.device)

            try:
                # Use LMCache's store_layer API for final save
                # This creates a layerwise storer for the remaining tokens
                layerwise_storer = self.lmcache_engine.store_layer(
                    tokens_to_save,
                    mask=store_mask,
                    kvcaches=group_kv_caches,
                    slot_mapping=group_slot_mapping,
                    offset=start_idx,  # Offset for proper token tracking
                    sync=True,  # Synchronous for final save
                    request_configs=group_request_configs,
                )

                # Execute all layers
                for _ in range(len(group_kv_caches)):
                    next(layerwise_storer)

                pending_puts.append({
                    'group_idx': group_idx,
                    'is_mamba': is_mamba,
                    'num_tokens': num_tokens_to_save,
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                })

            except Exception as e:
                logger.error(
                    "request_finished_all_groups: Failed to save group %d, "
                    "request %s: %s",
                    group_idx,
                    request.request_id,
                    e,
                )

        # Log results for all completed saves
        if pending_puts:
            for put_info in pending_puts:
                logger.info(
                    "request_finished_all_groups: Saved %d tokens (%d-%d) "
                    "for group %d (%s)",
                    put_info['num_tokens'],
                    put_info['start_idx'],
                    put_info['end_idx'],
                    put_info['group_idx'],
                    "Mamba" if put_info['is_mamba'] else "FullAttn",
                )

        return False, return_params

    @_lmcache_nvtx_annotate
    def get_kv_events(self) -> Iterable[CacheStoreEvent]:
        if self.lmcache_engine is not None:
            return self.lmcache_engine.get_kv_events()
        return []

"""Google Colab H100/A100 自动化炼丹与模型包门禁编排包（无 swb_core 顶层硬依赖）。"""

from __future__ import annotations

from svwb_ai.colab_pipeline.orchestrator import (
    DEFAULT_ACE_DECKS,
    MAX_BUNDLE_BYTES,
    build_colab_bundle,
    build_colab_job_config,
    build_directory_manifest,
    compute_file_sha256,
    extract_colab_output_bundle,
    safe_load_torch_weights,
    stage_and_promote_model_pack,
    validate_downloaded_model_pack,
    verify_manifest_files,
    verify_outbox_stage,
)

__all__ = [
    "DEFAULT_ACE_DECKS",
    "MAX_BUNDLE_BYTES",
    "build_colab_bundle",
    "build_colab_job_config",
    "build_directory_manifest",
    "compute_file_sha256",
    "extract_colab_output_bundle",
    "safe_load_torch_weights",
    "stage_and_promote_model_pack",
    "validate_downloaded_model_pack",
    "verify_manifest_files",
    "verify_outbox_stage",
]

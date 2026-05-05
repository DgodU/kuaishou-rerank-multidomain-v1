from pathlib import Path
from typing import Any, Dict

from src.utils.cache import build_cache_path, default_checkpoint_path, get_output_dir, load_json_metadata, save_json_metadata, make_cache_key


def build_dataset_signature(config: Dict[str, Any]) -> str:
    payload = {
        "root_dir": config["data"].get("root_dir"),
        "train_log": config["data"].get("train_log"),
        "user_features": config["data"].get("user_features"),
        "item_features_basic": config["data"].get("item_features_basic"),
        "item_features_stat": config["data"].get("item_features_stat"),
        "target": config["data"].get("target"),
        "max_train_rows": config.get("training", {}).get("max_train_rows"),
        "test_size": config.get("training", {}).get("test_size"),
        "time_col": config.get("features", {}).get("time_col", "time_ms"),
    }
    return make_cache_key("dataset", payload)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _safe_unlink(path: Path, allowed_root: Path, logger=None) -> bool:
    if not path.exists():
        return False
    if not _is_relative_to(path, allowed_root):
        if logger is not None:
            logger.info("[checkpoint] skip deleting outside output root: %s", path)
        return False
    path.unlink()
    if logger is not None:
        logger.info("[checkpoint] deleted: %s", path)
    return True


def prepare_checkpoint_chain(config: Dict[str, Any], logger=None) -> Dict[str, Any]:
    checkpoint_cfg = config.get("checkpoint", {})
    checkpoint_path = default_checkpoint_path(config)
    state = {
        "enabled": bool(checkpoint_cfg.get("enabled", False)),
        "checkpoint_path": checkpoint_path,
        "registry_path": None,
        "resolved_init_checkpoint": None,
        "dataset_signature": build_dataset_signature(config),
        "chain_group": checkpoint_cfg.get("chain_group"),
        "chain_stage": checkpoint_cfg.get("chain_stage"),
        "chain_order": list(checkpoint_cfg.get("chain_order", [])),
    }
    manual_init = config.get("model", {}).get("init_checkpoint")
    if manual_init:
        state["resolved_init_checkpoint"] = Path(manual_init)
    if not state["enabled"] or not state["chain_group"] or not state["chain_stage"] or not state["chain_order"]:
        return state
    registry_path = build_cache_path(config, "checkpoint_chain", state["chain_group"], ".json")
    state["registry_path"] = registry_path
    registry = load_json_metadata(registry_path) if registry_path.exists() else {}
    output_root = get_output_dir(config)
    if registry.get("dataset_signature") and registry.get("dataset_signature") != state["dataset_signature"]:
        if bool(checkpoint_cfg.get("cleanup_on_dataset_change", True)):
            for stored_path in registry.get("checkpoints", {}).values():
                _safe_unlink(Path(stored_path), output_root, logger=logger)
            registry = {}
            if logger is not None:
                logger.info("[checkpoint] dataset signature changed, cleared checkpoint chain: %s", state["chain_group"])
    stage_order = state["chain_order"]
    current_stage = state["chain_stage"]
    checkpoints = dict(registry.get("checkpoints", {}))
    if current_stage in stage_order and bool(checkpoint_cfg.get("cleanup_future_on_run", True)):
        current_idx = stage_order.index(current_stage)
        for future_stage in stage_order[current_idx + 1 :]:
            future_path = checkpoints.pop(future_stage, None)
            if future_path:
                _safe_unlink(Path(future_path), output_root, logger=logger)
    registry["chain_group"] = state["chain_group"]
    registry["dataset_signature"] = state["dataset_signature"]
    registry["checkpoints"] = checkpoints
    save_json_metadata(registry_path, registry)
    if state["resolved_init_checkpoint"] is None and current_stage in stage_order and bool(checkpoint_cfg.get("auto_init_from_previous", True)):
        current_idx = stage_order.index(current_stage)
        for previous_stage in reversed(stage_order[:current_idx]):
            previous_path = checkpoints.get(previous_stage)
            if previous_path and Path(previous_path).exists():
                state["resolved_init_checkpoint"] = Path(previous_path)
                break
    return state


def finalize_checkpoint_chain(state: Dict[str, Any], logger=None) -> None:
    registry_path = state.get("registry_path")
    if registry_path is None:
        return
    registry_path = Path(registry_path)
    registry = load_json_metadata(registry_path) if registry_path.exists() else {}
    checkpoints = dict(registry.get("checkpoints", {}))
    checkpoints[state["chain_stage"]] = str(Path(state["checkpoint_path"]).resolve())
    registry["chain_group"] = state.get("chain_group")
    registry["dataset_signature"] = state.get("dataset_signature")
    registry["checkpoints"] = checkpoints
    save_json_metadata(registry_path, registry)
    if logger is not None:
        logger.info("[checkpoint] updated chain registry: %s -> %s", state.get("chain_stage"), state.get("checkpoint_path"))

# -*- coding: utf-8 -*-
"""RT-DETR encoder/query extraction for Paper 2 causal interventions.

This is a Paper-2-local implementation of the tensor boundary used by the
decoder. Keeping the instrumentation beside the experiment avoids coupling
the reproducibility of one paper to another paper's package imports.
"""

from typing import Any, Dict, List, Tuple

import torch


def _get_core_model(model: torch.nn.Module) -> torch.nn.Module:
    current = model
    for _ in range(4):
        if hasattr(current, "backbone") and hasattr(current, "decoder"):
            return current
        if hasattr(current, "model"):
            current = current.model
        else:
            break
    raise TypeError(f"Expected a Hugging Face RT-DETR model, got {type(model).__name__}")


def extract_encoder_components(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
) -> Dict[str, Any]:
    """Extract the encoder memory and the selected decoder-query state."""
    core = _get_core_model(model)
    batch, _, height, width = pixel_values.shape
    pixel_mask = torch.ones((batch, height, width), device=pixel_values.device)

    # Use the actual tensor boundary passed by RT-DETR to its decoder. Rebuilding
    # the FPN/flatten path manually is tempting, but even small differences in
    # invalid-anchor tokens change deformable-attention outputs while leaving
    # encoder proposal logits unchanged. The pre-hook preserves the exact native
    # boundary used by the checkpoint and makes the parity check meaningful.
    captured: Dict[str, Any] = {}

    def capture_decoder_inputs(_module: torch.nn.Module, _args: tuple, kwargs: Dict[str, Any]) -> None:
        if captured:
            raise RuntimeError("RT-DETR decoder was invoked more than once during component extraction")
        for key in ("inputs_embeds", "encoder_hidden_states", "reference_points", "spatial_shapes", "spatial_shapes_list", "level_start_index"):
            value = kwargs.get(key)
            captured[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value

    captured_output_memory: Dict[str, torch.Tensor] = {}

    def capture_output_memory(_module: torch.nn.Module, _args: tuple, output: torch.Tensor) -> None:
        captured_output_memory["output_memory"] = output.detach().clone()

    hook = core.decoder.register_forward_pre_hook(capture_decoder_inputs, with_kwargs=True)
    memory_hook = core.enc_output.register_forward_hook(capture_output_memory)
    try:
        with torch.no_grad():
            native = core(pixel_values=pixel_values, pixel_mask=pixel_mask, return_dict=True)
    finally:
        hook.remove()
        memory_hook.remove()
    required = ("inputs_embeds", "encoder_hidden_states", "reference_points", "spatial_shapes", "spatial_shapes_list", "level_start_index")
    if any(key not in captured for key in required):
        raise RuntimeError("Failed to capture the native RT-DETR decoder boundary")
    if "output_memory" not in captured_output_memory:
        raise RuntimeError("Failed to capture native encoder proposal features")

    source_flatten = captured["encoder_hidden_states"]
    spatial_shapes = captured["spatial_shapes"]
    shapes = [tuple(map(int, shape)) for shape in captured["spatial_shapes_list"]]
    level_start_index = captured["level_start_index"]
    n_queries = min(int(core.config.num_queries), native.enc_outputs_class.shape[1])
    topk = torch.topk(native.enc_outputs_class.max(-1).values, n_queries, dim=1).indices
    if (
        not core.training
        and core.config.anchor_image_size is not None
        and getattr(core, "anchors", None) is not None
        and core.anchors.shape[1] == source_flatten.shape[1]
    ):
        anchors = core.anchors.to(device=source_flatten.device, dtype=source_flatten.dtype)
    else:
        anchors, _ = core.generate_anchors(tuple(shapes), device=source_flatten.device, dtype=source_flatten.dtype)

    return {
        "target": captured["inputs_embeds"],
        "source_flatten": source_flatten,
        "init_reference_points": captured["reference_points"],
        "output_memory": captured_output_memory["output_memory"],
        "enc_outputs_coord_logits": native.enc_outputs_coord_logits.detach().clone(),
        # The native call above already produced these exact full-detector
        # outputs. Reuse them for the clean/attack factorial corners instead
        # of launching duplicate decoder forwards.
        "native_logits": native.intermediate_logits[:, -1].detach().clone(),
        "native_pred_boxes": native.intermediate_reference_points[:, -1].detach().clone(),
        "topk_ind": topk.detach(),
        "enc_outputs_class": native.enc_outputs_class.detach(),
        "learn_initial_query": bool(core.config.learn_initial_query),
        "anchors": anchors.detach(),
        "spatial_shapes": spatial_shapes,
        "spatial_shapes_list": shapes,
        "level_start_index": level_start_index,
    }


def run_decoder_from_components(
    model: torch.nn.Module,
    query_state: Dict[str, Any],
    memory_state: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """Decode a query state against a memory state, rejecting incompatible maps."""
    for key in ("spatial_shapes", "spatial_shapes_list", "level_start_index"):
        query_value = query_state[key]
        memory_value = memory_state[key]
        same = (
            torch.equal(query_value, memory_value)
            if isinstance(query_value, torch.Tensor)
            else query_value == memory_value
        )
        if not same:
            raise ValueError(f"Cannot swap encoder/query states with different {key}")
    if query_state["source_flatten"].shape != memory_state["source_flatten"].shape:
        raise ValueError("Cannot swap encoder memories with different shapes")

    core = _get_core_model(model)
    with torch.no_grad():
        decoded = core.decoder(
            inputs_embeds=query_state["target"],
            encoder_hidden_states=memory_state["source_flatten"],
            encoder_attention_mask=None,
            reference_points=query_state["init_reference_points"],
            spatial_shapes=memory_state["spatial_shapes"],
            spatial_shapes_list=memory_state["spatial_shapes_list"],
            level_start_index=memory_state["level_start_index"],
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
    return {
        "logits": decoded.intermediate_logits[:, -1],
        "pred_boxes": decoded.intermediate_reference_points[:, -1],
    }

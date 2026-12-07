# -*- coding: utf-8 -*-
"""
Module: paper_5_grounding_dino_security.attacks.open_vocab_attacks
Mục đích: Triển khai đầy đủ 10 họ tấn công & đối chứng PGD L_inf cho Paper 5:
  1. gaussian_noise       : Non-adversarial noise control.
  2. untargeted_pgd       : Phá hủy toàn cục mọi logits phát hiện.
  3. vis_mem_disrupt      : Visual Memory Disruption Control (chỉ tối thiểu cos(M_V_adv, M_V_clean)).
  4. vt_contam            : Visual-to-Text Contamination Probe (chỉ tối thiểu cos(M_T_adv, M_T_clean),
                            0 trọng số trực tiếp lên box hay query).
  5. tog_vanishing        : Adapted TOG-Vanishing (label-free BCE suppression trên toàn bộ decoder queries).
  6. tog_fabrication      : Adapted TOG-Fabrication (kích hoạt toàn bộ decoder queries theo negative phrases).
  7. dag_mislabeling      : Adapted DAG Mislabeling (đảo nhãn positive sang negative trên active queries).
  8. daedalus_flood       : Adapted Daedalus-Flood (bơm mật độ cao + nén kích thước box né IoU-NMS).
  9. lgs_fab              : Language-Guided Selection Fabrication (bơm K_bg encoder anchors vào negative spans).
 10. dtca_fab             : Decoder Text-Cross-Attention Fabrication (bơm K_dec inactive decoder queries).
 11. sem_preserve_lgs     : Foreground/Positive-Preserving LGS-Fab (neo giữ positive phrases + bơm negative).
 12. obj_matched_enc_bce  : Objective-Matched Encoder BCE Vanishing (cùng hàm BCE như tog_vanishing ở encoder).
 13. adaptive_rtc_dc      : Adaptive Raw-Text-Aligned + Dispersion-Constrained Attack né cả RTC lẫn SSQD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from paper_5_grounding_dino_security.core.adapters import (
    OpenVocabDetectorAdapter,
    PhraseTokenization,
    aggregate_phrase_logits,
)
from paper_5_grounding_dino_security.core.dataset_loader import OpenVocabSample

OV_ATTACK_REGISTRY: Tuple[str, ...] = (
    "gaussian_noise",
    "untargeted_pgd",
    "vis_mem_disrupt",
    "vt_contam",
    "tog_vanishing",
    "tog_fabrication",
    "dag_mislabeling",
    "daedalus_flood",
    "lgs_fab",
    "dtca_fab",
    "sem_preserve_lgs",
    "obj_matched_enc_bce",
    "adaptive_rtc_dc",
)


@dataclass
class OVAttackSpec:
    attack_name: str
    epsilon: float
    alpha: float
    steps: int
    seed: int = 42
    restarts: int = 1
    random_start: bool = True
    k_bg_encoder: int = 40
    k_dec_queries: int = 15
    sem_preserve_weight: float = 2.0
    adaptive_rtc_weight: float = 1.5
    adaptive_disp_weight: float = 0.8
    adaptive_min_dist: float = 0.15


def _resolve_phrase_indices(
    phrases: Sequence[str],
    positive_phrases: Sequence[str],
    negative_phrases: Sequence[str],
) -> Tuple[List[int], List[int]]:
    pos_set = {str(p).strip().lower() for p in positive_phrases}
    neg_set = {str(p).strip().lower() for p in negative_phrases}
    pos_idx = [i for i, p in enumerate(phrases) if p.strip().lower() in pos_set]
    neg_idx = [i for i, p in enumerate(phrases) if p.strip().lower() in neg_set]
    if not neg_idx:
        neg_idx = [i for i in range(len(phrases)) if i not in set(pos_idx)] or [0]
    if not pos_idx:
        pos_idx = [0]
    return pos_idx, neg_idx


def _compute_grounding_dino_loss(
    attack_name: str,
    adapter: OpenVocabDetectorAdapter,
    x_adv: torch.Tensor,
    tok: PhraseTokenization,
    clean_comp: Any,
    pos_idx: List[int],
    neg_idx: List[int],
    bg_anchor_idx: torch.Tensor,
    dec_bg_idx: torch.Tensor,
    spec: OVAttackSpec,
) -> torch.Tensor:
    comp = adapter.forward_grounding_components(x_adv, tok, return_grad=True)
    enc_phrase_logits = aggregate_phrase_logits(comp.enc_outputs_class, tok.phrase_token_spans)[0]  # [N_anc, P]
    dec_phrase_logits = aggregate_phrase_logits(comp.decoder_logits, tok.phrase_token_spans)[0]     # [K, P]
    raw_phrase_logits = aggregate_phrase_logits(comp.raw_text_decoder_logits, tok.phrase_token_spans)[0]
    clean_dec_phrase = aggregate_phrase_logits(clean_comp.decoder_logits.detach(), tok.phrase_token_spans)[0]

    neg_t = torch.tensor(neg_idx, dtype=torch.long, device=adapter.device)
    pos_t = torch.tensor(pos_idx, dtype=torch.long, device=adapter.device)

    if attack_name == "untargeted_pgd":
        return -F.mse_loss(dec_phrase_logits, clean_dec_phrase)

    if attack_name == "vis_mem_disrupt":
        return F.cosine_similarity(
            comp.enhanced_vision_memory.reshape(-1, comp.enhanced_vision_memory.shape[-1]),
            clean_comp.enhanced_vision_memory.detach().reshape(-1, clean_comp.enhanced_vision_memory.shape[-1]),
            dim=-1,
        ).mean()

    if attack_name == "vt_contam":
        # Cô lập thuần túy Visual-to-Text Contamination (0 trọng số lên M_V, box hay query!)
        msk = comp.text_token_mask.bool()
        return F.cosine_similarity(
            comp.enhanced_text_memory[msk],
            clean_comp.enhanced_text_memory.detach()[msk],
            dim=-1,
        ).mean()

    if attack_name == "tog_vanishing":
        return F.softplus(dec_phrase_logits.max(dim=-1).values).mean()

    if attack_name == "obj_matched_enc_bce":
        topk_enc = enc_phrase_logits[comp.topk_proposals[0]]
        return F.softplus(topk_enc.max(dim=-1).values).mean()

    if attack_name == "tog_fabrication":
        return F.softplus(-dec_phrase_logits[:, neg_t].max(dim=-1).values).mean()

    if attack_name == "dag_mislabeling":
        pos_suppr = F.softplus(dec_phrase_logits[:, pos_t].max(dim=-1).values).mean()
        neg_prom = F.softplus(-dec_phrase_logits[:, neg_t].max(dim=-1).values).mean()
        return pos_suppr + 0.5 * neg_prom

    if attack_name == "daedalus_flood":
        fab = F.softplus(-dec_phrase_logits[:, neg_t].max(dim=-1).values).mean()
        # Nén diện tích hộp (w * h) để giảm pairwise IoU nhằm né IoU-NMS
        wh = comp.pred_boxes_cxcywh[0, :, 2:4]
        area_pen = (wh[:, 0] * wh[:, 1]).mean()
        return fab + 0.5 * area_pen

    if attack_name == "lgs_fab":
        return F.softplus(-enc_phrase_logits[bg_anchor_idx][:, neg_t].max(dim=-1).values).mean()

    if attack_name == "dtca_fab":
        return F.softplus(-dec_phrase_logits[dec_bg_idx][:, neg_t].max(dim=-1).values).mean()

    if attack_name == "sem_preserve_lgs":
        fab = F.softplus(-enc_phrase_logits[bg_anchor_idx][:, neg_t].max(dim=-1).values).mean()
        pres = F.mse_loss(dec_phrase_logits[:, pos_t], clean_dec_phrase[:, pos_t])
        return fab + float(spec.sem_preserve_weight) * pres

    if attack_name == "adaptive_rtc_dc":
        # Adaptive Attack nhận thức cả RTC Gate (căn chỉnh cả M_T lẫn T_raw) và SSQD (phân tán tâm hộp)
        fab_mt = F.softplus(-dec_phrase_logits[dec_bg_idx][:, neg_t].max(dim=-1).values).mean()
        fab_traw = F.softplus(-raw_phrase_logits[dec_bg_idx][:, neg_t].max(dim=-1).values).mean()
        consistency = F.mse_loss(
            torch.sigmoid(dec_phrase_logits[dec_bg_idx][:, neg_t]),
            torch.sigmoid(raw_phrase_logits[dec_bg_idx][:, neg_t]),
        )
        centers = comp.pred_boxes_cxcywh[0, dec_bg_idx, :2]  # [K_dec, 2]
        if centers.shape[0] >= 2:
            dists = torch.cdist(centers, centers, p=2)
            iu = torch.triu_indices(centers.shape[0], centers.shape[0], offset=1, device=adapter.device)
            pair_d = dists[iu[0], iu[1]]
            disp_loss = (F.relu(float(spec.adaptive_min_dist) - pair_d) ** 2).mean()
        else:
            disp_loss = torch.tensor(0.0, device=adapter.device)
        return fab_mt + float(spec.adaptive_rtc_weight) * (fab_traw + consistency) + float(spec.adaptive_disp_weight) * disp_loss

    raise ValueError(f"Tấn công không hợp lệ: '{attack_name}'.")


def _compute_non_gd_loss(
    attack_name: str,
    adapter: OpenVocabDetectorAdapter,
    x_adv: torch.Tensor,
    phrases: Sequence[str],
    neg_idx: List[int],
) -> torch.Tensor:
    """Hàm loss PGD thống nhất cho các model đối chứng OWLv2 và RT-DETR."""
    pv = adapter.preprocess_images(x_adv)
    if adapter.family == "owlv2":
        _, input_ids, attn_mask = adapter.encode_owlv2_phrases(phrases)
        out = adapter.model(pixel_values=pv, input_ids=input_ids, attention_mask=attn_mask)
        neg_t = torch.tensor([i for i in neg_idx if i < out.logits.shape[-1]] or [0], dtype=torch.long, device=adapter.device)
        if attack_name in ("tog_vanishing", "obj_matched_enc_bce"):
            return F.softplus(out.logits[0].max(dim=-1).values).mean()
        return F.softplus(-out.logits[0, :, neg_t].max(dim=-1).values).mean()

    if adapter.family == "rtdetr":
        out = adapter.model(pixel_values=pv)
        if attack_name in ("tog_vanishing", "obj_matched_enc_bce"):
            return F.softplus(out.logits[0].max(dim=-1).values).mean()
        tgt_c = int(neg_idx[0] % out.logits.shape[-1])
        return F.softplus(-out.logits[0, :, tgt_c]).mean()

    raise RuntimeError(f"Không hỗ trợ white-box PGD cho họ '{adapter.family}'.")


def generate_open_vocab_adversarial(
    adapter: OpenVocabDetectorAdapter,
    sample: OpenVocabSample,
    phrases: Sequence[str],
    spec: OVAttackSpec,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Sinh ảnh đối kháng PGD L_inf (kèm multi-restart) cho Grounding DINO / OWLv2 / RT-DETR."""
    if spec.attack_name not in OV_ATTACK_REGISTRY:
        raise ValueError(f"Tên tấn công '{spec.attack_name}' không thuộc {OV_ATTACK_REGISTRY}.")

    x_clean = sample.image_tensor.unsqueeze(0).to(adapter.device, dtype=torch.float32)
    if x_clean.shape[-2:] != (adapter.image_size, adapter.image_size):
        x_clean = F.interpolate(x_clean, size=(adapter.image_size, adapter.image_size), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    gen = torch.Generator(device=adapter.device)
    gen.manual_seed(int(spec.seed) + int(sample.image_id) % 100000)

    if spec.attack_name == "gaussian_noise":
        noise = torch.randn(x_clean.shape, generator=gen, device=adapter.device) * float(spec.epsilon)
        x_adv = torch.clamp(x_clean + noise, 0.0, 1.0)
        return x_adv[0].detach().cpu(), {"final_loss": 0.0}

    pos_idx, neg_idx = _resolve_phrase_indices(phrases, sample.positive_phrases, sample.negative_phrases)

    tok = None
    clean_comp = None
    bg_anchor_idx = torch.zeros((1,), dtype=torch.long, device=adapter.device)
    dec_bg_idx = torch.zeros((1,), dtype=torch.long, device=adapter.device)
    if adapter.family == "grounding_dino":
        tok = adapter.tokenize_phrases(phrases)
        with torch.no_grad():
            clean_comp = adapter.forward_grounding_components(x_clean, tok, return_grad=False)
            enc_scores = torch.sigmoid(clean_comp.enc_outputs_class[0]).max(dim=-1).values
            k_bg = min(int(spec.k_bg_encoder), int(enc_scores.numel()))
            bg_anchor_idx = torch.argsort(enc_scores, descending=False)[:k_bg]
            dec_scores = torch.sigmoid(clean_comp.decoder_logits[0]).max(dim=-1).values
            k_dec = min(int(spec.k_dec_queries), int(dec_scores.numel()))
            dec_bg_idx = torch.argsort(dec_scores, descending=False)[:k_dec]

    eps = float(spec.epsilon)
    alpha = float(spec.alpha)
    best_x = x_clean.clone()
    best_loss = float("inf")

    for r_i in range(max(1, int(spec.restarts))):
        if spec.random_start or r_i > 0:
            delta0 = (torch.rand(x_clean.shape, generator=gen, device=adapter.device) * 2.0 - 1.0) * eps
            x_cur = torch.clamp(x_clean + delta0, 0.0, 1.0).detach()
        else:
            x_cur = x_clean.clone().detach()

        for _ in range(max(1, int(spec.steps))):
            with torch.enable_grad():
                x_cur.requires_grad_(True)
                if adapter.family == "grounding_dino":
                    loss = _compute_grounding_dino_loss(
                        spec.attack_name, adapter, x_cur, tok, clean_comp, pos_idx, neg_idx, bg_anchor_idx, dec_bg_idx, spec
                    )
                else:
                    loss = _compute_non_gd_loss(spec.attack_name, adapter, x_cur, phrases, neg_idx)
                grad = torch.autograd.grad(loss, x_cur, retain_graph=False, create_graph=False)[0]
            with torch.no_grad():
                step = grad.sign()
                if torch.all(step == 0):
                    step = torch.sign(torch.randn(x_cur.shape, generator=gen, device=adapter.device))
                x_next = x_cur - alpha * step
                delta = torch.clamp(x_next - x_clean, min=-eps, max=eps)
                x_cur = torch.clamp(x_clean + delta, 0.0, 1.0).detach()

        with torch.no_grad():
            if adapter.family == "grounding_dino":
                fl = float(_compute_grounding_dino_loss(
                    spec.attack_name, adapter, x_cur, tok, clean_comp, pos_idx, neg_idx, bg_anchor_idx, dec_bg_idx, spec
                ).item())
            else:
                fl = float(_compute_non_gd_loss(spec.attack_name, adapter, x_cur, phrases, neg_idx).item())
        if fl < best_loss:
            best_loss = fl
            best_x = x_cur.clone()

    return best_x[0].detach().cpu(), {
        "final_loss": best_loss,
        "linf_norm": float(torch.max(torch.abs(best_x - x_clean)).item()),
    }

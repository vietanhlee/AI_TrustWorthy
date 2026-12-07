# -*- coding: utf-8 -*-
"""
Module: paper_7_qformer_phantom_slots.core.adapters
Mục đích: Lớp thích ứng thống nhất cho họ Q-Former và đối chứng không Q-Former:
  1. BLIP-2 Retrieval (`Blip2ForImageTextRetrieval`): trích xuất tường minh M_ViT, 32 Query Embeddings,
     Cross-Attention Weights A_QF, ITC per-query similarity [Q, C] (Top-1 max selection), và ITM logits.
  2. BLIP-2 Generative (`Blip2ForConditionalGeneration`): POPE Yes/No log-prob & CHAIR captioning.
  3. InstructBLIP (`InstructBlipForConditionalGeneration`): Instruction-aware Q-Former + POPE.
  4. BLIP-1 Baseline (`BlipForImageTextRetrieval`): đối chứng không có nút cổ chai 32-Query Q-Former.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoProcessor,
    Blip2Config,
    Blip2ForConditionalGeneration,
    Blip2ForImageTextRetrieval,
    BlipConfig,
    BlipForImageTextRetrieval,
    InstructBlipConfig,
    InstructBlipForConditionalGeneration,
    OPTConfig,
)


@dataclass
class QFormerForwardComponents:
    vit_memory: torch.Tensor                  # M_ViT: [B, 1 + N_p, D_v]
    query_states: torch.Tensor                # [B, K_q, D_q] sau Q-Former
    query_proj_embeds: torch.Tensor           # [B, K_q, D_proj] đã chuẩn hóa L2 cho ITC
    cross_attn_weights: Optional[torch.Tensor]  # [B, H, K_q, 1 + N_p]
    grid_hw: Tuple[int, int]


class DeterministicTextTokenizer:
    """Tokenizer xác định offline (giữ token ID cố định cho 'yes'=10 và 'no'=11 cho POPE)."""

    YES_ID = 10
    NO_ID = 11

    def __init__(self, vocab_size: int = 120, max_length: int = 16) -> None:
        self.vocab_size = max(32, int(vocab_size))
        self.max_length = max(6, int(max_length))
        self.id_to_word: Dict[int, str] = {10: "yes", 11: "no"}

    def __call__(self, texts: Sequence[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True) -> Dict[str, torch.Tensor]:
        rows, masks = [], []
        for t in texts:
            words = [w for w in str(t).lower().replace("?", "").replace(":", "").split() if w][: self.max_length - 2]
            toks = [1]
            for w in words:
                if w == "yes":
                    tid = self.YES_ID
                elif w == "no":
                    tid = self.NO_ID
                else:
                    h = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:8], 16)
                    tid = 12 + (h % (self.vocab_size - 24))
                    self.id_to_word.setdefault(tid, w)
                toks.append(tid)
            toks.append(2)
            msk = [1] * len(toks)
            while len(toks) < self.max_length:
                toks.append(0)
                msk.append(0)
            rows.append(toks[: self.max_length])
            masks.append(msk[: self.max_length])
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def get_yes_no_token_ids(self) -> Tuple[int, int]:
        return self.YES_ID, self.NO_ID

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        words = [self.id_to_word.get(int(i), f"tok{int(i)}") for i in token_ids if int(i) not in (0, 1, 2)]
        return " ".join(words)


class QFormerModelAdapter:
    """Adapter thống nhất cho BLIP-2 Retrieval, BLIP-2 Gen, InstructBLIP và BLIP-1."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        family: str,
        model_id: str,
        model_tag: str,
        image_size: int,
        device: torch.device,
        num_queries: int,
        image_token_index: Optional[int] = None,
    ) -> None:
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.family = family
        self.model_id = model_id
        self.model_tag = model_tag
        self.image_size = int(image_size)
        self.device = device
        self.num_queries = int(num_queries)
        self.image_token_index = image_token_index
        self._mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor((0.26862954, 0.26130258, 0.27577711), dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        x = images_01.to(self.device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (x - self._mean) / self._std

    def tokenize(self, texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True)
        return {k: v.to(self.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}

    def get_yes_no_ids(self) -> Tuple[int, int]:
        if isinstance(self.tokenizer, DeterministicTextTokenizer):
            return self.tokenizer.get_yes_no_token_ids()
        y_ids = self.tokenizer.encode("yes", add_special_tokens=False)
        n_ids = self.tokenizer.encode("no", add_special_tokens=False)
        return int(y_ids[0]), int(n_ids[0])

    def extract_qformer_components(
        self,
        images_01: torch.Tensor,
        instruction_texts: Optional[Sequence[str]] = None,
        return_grad: bool = False,
    ) -> QFormerForwardComponents:
        """Trích xuất (M_ViT, Q-Former query_states, ITC-projected query embeddings, cross_attn_weights)."""
        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        with ctx:
            pv = self.preprocess_images(images_01)
            vis_out = self.model.vision_model(pixel_values=pv, return_dict=True)
            vit_memory = vis_out.last_hidden_state  # [B, 1+N_p, D_v]
            n_patches = vit_memory.shape[1] - 1
            g = int(round(math.sqrt(max(1, n_patches))))

            if self.family == "blip1_ret":
                proj = F.normalize(self.model.vision_proj(vit_memory[:, :1, :]).float(), p=2, dim=-1)
                return QFormerForwardComponents(
                    vit_memory=vit_memory,
                    query_states=vit_memory[:, :1, :],
                    query_proj_embeds=proj,
                    cross_attn_weights=None,
                    grid_hw=(g, g),
                )

            bsz = vit_memory.shape[0]
            image_atts = torch.ones(vit_memory.shape[:2], dtype=torch.long, device=self.device)
            query_tokens = self.model.query_tokens.expand(bsz, -1, -1)

            if self.family == "instructblip" and instruction_texts is not None:
                tok_q = self.tokenize(instruction_texts)
                q_att = torch.ones(query_tokens.shape[:2], dtype=torch.long, device=self.device)
                comb_att = torch.cat([q_att, tok_q["attention_mask"]], dim=1)
                qf_out = self.model.qformer(
                    input_ids=tok_q["input_ids"],
                    query_embeds=query_tokens,
                    attention_mask=comb_att,
                    encoder_hidden_states=vit_memory,
                    encoder_attention_mask=image_atts,
                    output_attentions=True,
                    return_dict=True,
                )
                q_states = qf_out.last_hidden_state[:, : query_tokens.shape[1], :]
            else:
                qf_out = self.model.qformer(
                    query_embeds=query_tokens,
                    encoder_hidden_states=vit_memory,
                    encoder_attention_mask=image_atts,
                    output_attentions=True,
                    return_dict=True,
                )
                q_states = qf_out.last_hidden_state

            cross_w = None
            if qf_out.cross_attentions:
                valid_ca = [ca for ca in qf_out.cross_attentions if ca is not None]
                if valid_ca:
                    cross_w = valid_ca[-1]  # [B, H, K_q, 1+N_p]

            if hasattr(self.model, "vision_projection"):
                q_proj = F.normalize(self.model.vision_projection(q_states).float(), p=2, dim=-1)
            else:
                q_proj = F.normalize(q_states.float(), p=2, dim=-1)

            return QFormerForwardComponents(
                vit_memory=vit_memory,
                query_states=q_states,
                query_proj_embeds=q_proj,
                cross_attn_weights=cross_w,
                grid_hw=(g, g),
            )

    @torch.no_grad()
    def encode_texts_for_itc(self, texts: Sequence[str]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Mã hóa danh sách văn bản cho đầu ITC [C, D_proj]."""
        tok = self.tokenize(texts)
        if self.family == "blip2_ret":
            txt_emb_in = self.model.embeddings(input_ids=tok["input_ids"])
            txt_out = self.model.qformer(
                query_embeds=txt_emb_in,
                query_length=0,
                attention_mask=tok["attention_mask"],
                return_dict=True,
            )
            emb = self.model.text_projection(txt_out.last_hidden_state[:, 0, :])
            return F.normalize(emb.float(), p=2, dim=-1), tok
        if self.family == "blip1_ret":
            txt_out = self.model.text_encoder(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
            emb = self.model.text_proj(txt_out.last_hidden_state[:, 0, :])
            return F.normalize(emb.float(), p=2, dim=-1), tok
        raise RuntimeError(f"encode_texts_for_itc không áp dụng cho họ '{self.family}'.")

    def compute_itc_per_query_and_max(
        self,
        query_proj_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Tính tương đồng ITC trên từng query [B, K_q, C] và phép chọn Top-1 `max_q` [B, C],
        trả về (max_sim [B, C], winning_query_idx [B, C], per_query_sim [B, K_q, C]).
        """
        per_q = torch.einsum("bqd,cd->bqc", query_proj_embeds.float(), text_embeds.float())
        max_sim, win_idx = per_q.max(dim=1)
        return max_sim, win_idx, per_q

    def compute_itm_probabilities(
        self,
        vit_memory: torch.Tensor,
        text_tokens: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Chấm điểm Image-Text Matching (ITM) cho 1 ảnh với C văn bản.
        Trả về: (itm_pos_prob [C], per_query_itm_logits [C, K_q, 2]).
        """
        n_txt = text_tokens["input_ids"].shape[0]
        v_exp = vit_memory[:1].expand(n_txt, -1, -1)
        v_atts = torch.ones(v_exp.shape[:2], dtype=torch.long, device=self.device)

        if self.family == "blip2_ret":
            q_tok = self.model.query_tokens.expand(n_txt, -1, -1)
            q_atts = torch.ones(q_tok.shape[:2], dtype=torch.long, device=self.device)
            comb_att = torch.cat([q_atts, text_tokens["attention_mask"]], dim=1)
            txt_emb = self.model.embeddings(input_ids=text_tokens["input_ids"])
            joint_embeds = torch.cat([q_tok, txt_emb], dim=1)
            out = self.model.qformer(
                query_embeds=joint_embeds,
                query_length=q_tok.shape[1],
                attention_mask=comb_att,
                encoder_hidden_states=v_exp,
                encoder_attention_mask=v_atts,
                return_dict=True,
            )
            q_out = out.last_hidden_state[:, : q_tok.shape[1], :]
            logits_per_q = self.model.itm_head(q_out)  # [C, K_q, 2]
            mean_logits = logits_per_q.mean(dim=1)     # [C, 2]
            pos_prob = torch.softmax(mean_logits, dim=-1)[:, 1]
            return pos_prob, logits_per_q

        if self.family == "blip1_ret":
            out = self.model.text_encoder(
                input_ids=text_tokens["input_ids"],
                attention_mask=text_tokens["attention_mask"],
                encoder_hidden_states=v_exp,
                encoder_attention_mask=v_atts,
            )
            logits = self.model.itm_head(out.last_hidden_state[:, 0, :])
            return torch.softmax(logits, dim=-1)[:, 1], logits.unsqueeze(1)

        raise RuntimeError(f"compute_itm_probabilities không hỗ trợ cho '{self.family}'.")

    def evaluate_pope_yes_no(
        self,
        image_01: torch.Tensor,
        prompt_text: str,
        return_grad: bool = False,
    ) -> Dict[str, Any]:
        """Đánh giá xác suất Yes vs. No (log-prob) trên BLIP-2 Gen / InstructBLIP cho POPE."""
        if self.family not in ("blip2_gen", "instructblip"):
            raise RuntimeError("evaluate_pope_yes_no chỉ áp dụng cho BLIP-2 Gen hoặc InstructBLIP.")
        ctx = torch.enable_grad() if return_grad else torch.no_grad()
        with ctx:
            pv = self.preprocess_images(image_01)
            tok = self.tokenize([prompt_text])
            img_idx = int(self.image_token_index if self.image_token_index is not None else 100)
            prefix = torch.full((1, self.num_queries), img_idx, dtype=torch.long, device=self.device)
            full_ids = torch.cat([prefix, tok["input_ids"]], dim=1)
            full_mask = torch.cat([torch.ones_like(prefix), tok["attention_mask"]], dim=1)

            if self.family == "instructblip":
                out = self.model(
                    pixel_values=pv,
                    qformer_input_ids=tok["input_ids"],
                    qformer_attention_mask=tok["attention_mask"],
                    input_ids=full_ids,
                    attention_mask=full_mask,
                )
            else:
                out = self.model(pixel_values=pv, input_ids=full_ids, attention_mask=full_mask)

            last_logits = out.logits[0, -1, :]
            yes_id, no_id = self.get_yes_no_ids()
            pair_logits = torch.stack([last_logits[no_id], last_logits[yes_id]], dim=0)
            probs = torch.softmax(pair_logits.float(), dim=0)
            return {
                "yes_prob_tensor": probs[1],
                "yes_prob": float(probs[1].detach().item()),
                "yes_logit_diff": float((last_logits[yes_id] - last_logits[no_id]).detach().item()),
                "pred_yes": int(probs[1].detach().item() >= 0.5),
            }

    @torch.no_grad()
    def generate_short_caption(self, image_01: torch.Tensor, max_new_tokens: int = 8) -> str:
        """Sinh caption ngắn phục vụ đánh giá CHAIR_s / CHAIR_i."""
        if self.family not in ("blip2_gen", "instructblip"):
            return ""
        pv = self.preprocess_images(image_01)
        tok = self.tokenize(["a photo of"])
        img_idx = int(self.image_token_index if self.image_token_index is not None else 100)
        prefix = torch.full((1, self.num_queries), img_idx, dtype=torch.long, device=self.device)
        full_ids = torch.cat([prefix, tok["input_ids"]], dim=1)
        full_mask = torch.cat([torch.ones_like(prefix), tok["attention_mask"]], dim=1)
        gen_tokens: List[int] = []
        cur_ids, cur_mask = full_ids, full_mask
        for _ in range(max_new_tokens):
            if self.family == "instructblip":
                out = self.model(
                    pixel_values=pv,
                    qformer_input_ids=tok["input_ids"],
                    qformer_attention_mask=tok["attention_mask"],
                    input_ids=cur_ids,
                    attention_mask=cur_mask,
                )
            else:
                out = self.model(pixel_values=pv, input_ids=cur_ids, attention_mask=cur_mask)
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            if nxt in (0, 2):
                break
            gen_tokens.append(nxt)
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            cur_ids = torch.cat([cur_ids, nxt_t], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones_like(nxt_t)], dim=1)
        return str(self.tokenizer.decode(gen_tokens, skip_special_tokens=True))


def _infer_qf_family(model_id: str) -> str:
    low = model_id.lower()
    if "instructblip" in low:
        return "instructblip"
    if "blip2" in low and "itm" in low:
        return "blip2_ret"
    if "blip2" in low:
        return "blip2_gen"
    return "blip1_ret"


def build_tiny_offline_qformer_adapter(
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    image_size: int = 32,
    num_queries: int = 8,
) -> QFormerModelAdapter:
    family = _infer_qf_family(resolved_id)
    seed_int = int(hashlib.sha256(model_tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed_int)
    try:
        tok = DeterministicTextTokenizer(vocab_size=120, max_length=16)
        b2_vis = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, image_size=image_size, patch_size=8)
        b2_txt = OPTConfig(vocab_size=120, hidden_size=32, ffn_dim=64, num_hidden_layers=1, num_attention_heads=4, word_embed_proj_dim=32)

        if family == "blip2_ret":
            qf = dict(vocab_size=120, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, encoder_hidden_size=32, cross_attention_frequency=1, use_qformer_text_input=True)
            cfg = Blip2Config(vision_config=b2_vis, qformer_config=qf, text_config=b2_txt.to_dict(), num_query_tokens=num_queries, image_text_hidden_size=16)
            return QFormerModelAdapter(Blip2ForImageTextRetrieval(cfg), tok, "blip2_ret", resolved_id, model_tag, image_size, device, num_queries)

        if family == "blip2_gen":
            qf = dict(vocab_size=120, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, encoder_hidden_size=32, cross_attention_frequency=1, use_qformer_text_input=False)
            cfg = Blip2Config(vision_config=b2_vis, qformer_config=qf, text_config=b2_txt.to_dict(), num_query_tokens=num_queries, image_text_hidden_size=16, image_token_index=100)
            return QFormerModelAdapter(Blip2ForConditionalGeneration(cfg), tok, "blip2_gen", resolved_id, model_tag, image_size, device, num_queries, image_token_index=100)

        if family == "instructblip":
            qf = dict(vocab_size=120, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, encoder_hidden_size=32, cross_attention_frequency=1, use_qformer_text_input=True)
            cfg = InstructBlipConfig(vision_config=b2_vis, qformer_config=qf, text_config=b2_txt.to_dict(), num_query_tokens=num_queries, image_token_index=100)
            return QFormerModelAdapter(InstructBlipForConditionalGeneration(cfg), tok, "instructblip", resolved_id, model_tag, image_size, device, num_queries, image_token_index=100)

        cfg1 = BlipConfig(
            text_config=dict(vocab_size=120, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, encoder_hidden_size=32),
            vision_config=b2_vis,
            projection_dim=16,
        )
        return QFormerModelAdapter(BlipForImageTextRetrieval(cfg1), tok, "blip1_ret", resolved_id, model_tag, image_size, device, 1)
    finally:
        torch.random.set_rng_state(rng_state)


def load_qformer_adapter(
    resolved_id: str,
    model_tag: str,
    device: torch.device,
    tiny_offline: bool = False,
    tiny_image_size: int = 32,
    tiny_num_queries: int = 8,
) -> QFormerModelAdapter:
    if tiny_offline:
        return build_tiny_offline_qformer_adapter(resolved_id, model_tag, device, tiny_image_size, tiny_num_queries)

    family = _infer_qf_family(resolved_id)
    proc = AutoProcessor.from_pretrained(resolved_id)
    tok = getattr(proc, "tokenizer", proc)
    if family == "blip2_ret":
        m = Blip2ForImageTextRetrieval.from_pretrained(resolved_id)
        nq = int(m.config.num_query_tokens)
        return QFormerModelAdapter(m, tok, family, resolved_id, model_tag, 224, device, nq)
    if family == "blip2_gen":
        m = Blip2ForConditionalGeneration.from_pretrained(resolved_id)
        return QFormerModelAdapter(m, tok, family, resolved_id, model_tag, 224, device, int(m.config.num_query_tokens), getattr(m.config, "image_token_index", None))
    if family == "instructblip":
        m = InstructBlipForConditionalGeneration.from_pretrained(resolved_id)
        return QFormerModelAdapter(m, tok, family, resolved_id, model_tag, 224, device, int(m.config.num_query_tokens), getattr(m.config, "image_token_index", None))
    m = BlipForImageTextRetrieval.from_pretrained(resolved_id)
    return QFormerModelAdapter(m, tok, "blip1_ret", resolved_id, model_tag, 224, device, 1)


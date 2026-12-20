"""RecurrentVLM: Qwen3.5-4B whose 8 attention layers recur over frame groups through a recurrent KV cache.

A video is a sequence of frame groups, each closed by <|vision_end|>. In every attention layer, once a frame group ends,
its keys and values are recomputed from the layer's own output (after attention + MLP and their residuals) with the
layer's own input norm, K/V projections and rotary positions. Later groups attend to these recurrent keys and values,
so each attention layer passes a state forward once per frame group (paper Eq. 1-2, Alg. S1). No parameter is added;
the 24 Gated DeltaNet (GDN) layers are unchanged.
"""
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as M

BASE_MODEL = 'Qwen/Qwen3.5-4B'
# LoRA on every linear layer of the language model (attention, GDN and MLP projections); the vision encoder is frozen.
LORA_TARGETS = (r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|'
                r'in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)')


class _State:
    recurrent = True   # False = the baseline (plain Qwen3.5-4B attention)
    trunc = 8          # gradients flow through the recurrent KV cache of the last `trunc` frame groups
    segs = None        # [(start, end, closed)] of the current input, set by a pre-forward hook
    vision_end = None


STATE = _State()
_ORIG_FORWARD = M.Qwen3_5DecoderLayer.forward


def segments(ids, vision_end):
    """Cut a 1-D token sequence after every <|vision_end|>: one segment per frame group (with the text before it).
    The tail without <|vision_end|> (question / answer) is an open segment."""
    ends = ((ids == vision_end).nonzero().flatten() + 1).tolist()
    out, a = [], 0
    for e in ends:
        out.append((a, e, True))
        a = e
    if a < int(ids.numel()):
        out.append((a, int(ids.numel()), False))
    return out


def _rope_k(k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rd = cos.shape[-1]
    kr, kp = k[..., :rd], k[..., rd:]
    return torch.cat([kr * cos + M.rotate_half(kr) * sin, kp], -1)


def recurrent_kv(layer, z, cos, sin):
    """Eq. 1: keys and values of a finished frame group from the layer OUTPUT z, with the same norm and projections."""
    attn = layer.self_attn
    zn = layer.input_layernorm(z)
    B, m, _ = z.shape
    k = attn.k_norm(attn.k_proj(zn).view(B, m, -1, attn.head_dim)).transpose(1, 2)
    v = attn.v_proj(zn).view(B, m, -1, attn.head_dim).transpose(1, 2)
    return _rope_k(k, cos, sin), v


def _serial(layer, x, position_embeddings, cache, segs):
    """Whole sequence in one call (training, or prefill): the attention layer runs its segments in order; a query of
    segment t attends to the recurrent K/V of segments < t and to the standard K/V of its own segment (causal)."""
    attn = layer.self_attn
    B, n, _ = x.shape
    assert B == 1, 'one video per forward'
    hd = attn.head_dim
    xn = layer.input_layernorm(x)
    q, gate = torch.chunk(attn.q_proj(xn).view(B, n, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(B, n, -1)
    q = attn.q_norm(q).transpose(1, 2)
    k_in = attn.k_norm(attn.k_proj(xn).view(B, n, -1, hd)).transpose(1, 2)
    v_in = attn.v_proj(xn).view(B, n, -1, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k_in = M.apply_rotary_pos_emb(q, k_in, cos, sin)
    past_k = past_v = None
    if cache is not None:
        lc = cache.layers[attn.layer_idx]
        if getattr(lc, 'keys', None) is not None and lc.is_initialized and lc.keys.numel() > 0:
            past_k, past_v = lc.keys, lc.values
    outs, rk, rv = [], [], []
    for t, (a, b, closed) in enumerate(segs):
        # truncated backpropagation: only the recurrent K/V of the last STATE.trunc segments keep their gradient
        ks = ([past_k] if past_k is not None else []) + \
             [r.detach() if t - s > STATE.trunc else r for s, r in enumerate(rk)] + [k_in[:, :, a:b]]
        vs = ([past_v] if past_v is not None else []) + \
             [r.detach() if t - s > STATE.trunc else r for s, r in enumerate(rv)] + [v_in[:, :, a:b]]
        K, V = torch.cat(ks, 2), torch.cat(vs, 2)
        m = b - a
        P = K.shape[2] - m
        mask = torch.ones(m, P + m, dtype=torch.bool, device=x.device).tril(P)
        o = F.scaled_dot_product_attention(q[:, :, a:b], K, V, attn_mask=mask, scale=attn.scaling, enable_gqa=True)
        o = o.transpose(1, 2).reshape(B, m, -1) * torch.sigmoid(gate[:, a:b])
        h = x[:, a:b] + attn.o_proj(o)
        z = h + layer.mlp(layer.post_attention_layernorm(h))
        outs.append(z)
        if closed:
            kr, vr = recurrent_kv(layer, z, cos[:, a:b], sin[:, a:b])
        else:
            kr, vr = k_in[:, :, a:b], v_in[:, :, a:b]
        rk.append(kr)
        rv.append(vr)
    if cache is not None:
        cache.update(torch.cat(rk, 2), torch.cat(rv, 2), attn.layer_idx)
    return torch.cat(outs, 1)


def _decoder_forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                     past_key_values=None, **kwargs):
    segs = STATE.segs
    if (not STATE.recurrent or self.block_type != 'full_attention' or segs is None
            or not any(closed for _, _, closed in segs)):
        # GDN layers, the baseline, and inputs without a finished frame group (question, answer tokens)
        return _ORIG_FORWARD(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                             position_ids=position_ids, past_key_values=past_key_values, **kwargs)
    if past_key_values is not None and len(segs) == 1 and not torch.is_grad_enabled():
        # streaming inference, one frame group per call: run the layer as usual, then overwrite the cached K/V of
        # this group with its recurrent K/V (identical to _serial on the whole video)
        z = _ORIG_FORWARD(self, hidden_states, position_embeddings, attention_mask=attention_mask,
                          position_ids=position_ids, past_key_values=past_key_values, **kwargs)
        cos, sin = position_embeddings
        kr, vr = recurrent_kv(self, z, cos, sin)
        lc = past_key_values.layers[self.self_attn.layer_idx]
        m = hidden_states.shape[1]
        lc.keys[:, :, -m:] = kr
        lc.values[:, :, -m:] = vr
        return z
    return _serial(self, hidden_states, position_embeddings, past_key_values, segs)


def _segment_hook(module, args, kwargs):
    ids = kwargs.get('input_ids', args[0] if args else None)
    STATE.segs = segments(ids[0], STATE.vision_end) if ids is not None else None


def language_backbone(model):
    """Qwen3_5Model inside a Qwen3_5ForConditionalGeneration (optionally wrapped by PEFT)."""
    m = model
    for _ in range(8):
        if type(m).__name__ == 'Qwen3_5Model':
            return m
        m = m.model
    raise RuntimeError('Qwen3_5Model not found')


def install(model, recurrent=True, trunc=8):
    """Turn a Qwen3.5 model into RecurrentVLM (recurrent=True) or keep plain attention (recurrent=False, the baseline)."""
    STATE.recurrent, STATE.trunc = bool(recurrent), int(trunc)
    M.Qwen3_5DecoderLayer.forward = _decoder_forward
    inner = language_backbone(model)
    STATE.vision_end = inner.config.vision_end_token_id
    if not getattr(inner, '_rvlm_hook', False):
        inner.register_forward_pre_hook(_segment_hook, with_kwargs=True)
        inner._rvlm_hook = True
    return model


def load(checkpoint=None, recurrent=True, device='cuda', for_training=False, lora_rank=16):
    """-> (processor, model). checkpoint: a LoRA directory saved by train.py (None = no LoRA, i.e. zero-shot)."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model
    proc = AutoProcessor.from_pretrained(BASE_MODEL)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map=device,
                                                            attn_implementation='sdpa')
    if for_training:
        for p in model.parameters():
            p.requires_grad_(False)
        install(model, recurrent)
        model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS))
        return proc, model
    if checkpoint:
        model = PeftModel.from_pretrained(model, checkpoint).merge_and_unload()
    install(model, recurrent)
    model.eval()
    return proc, model

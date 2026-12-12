"""Generate golden fixtures from the ORIGINAL PyTorch minimind code (read-only reference).

Usage: python tools/gen_fixtures.py <path-to-minimind-checkout> <out-dir>
Run once; outputs are committed so Rust tests need no Python.
"""
import json, math, os, sys
import torch
from safetensors.torch import save_file

ref, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, ref)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, precompute_freqs_cis  # noqa

CASES = {
    # name: kwargs for MiniMindConfig (tiny so fixtures stay small)
    "dense": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  vocab_size=128, max_position_embeddings=256, use_moe=False),
    "moe_k1": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   vocab_size=128, max_position_embeddings=256, use_moe=True, num_experts=4, num_experts_per_tok=1),
    "moe_k2": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   vocab_size=128, max_position_embeddings=256, use_moe=True, num_experts=4, num_experts_per_tok=2),
    # max_position_embeddings > 2048 + inference_rope_scaling activates YaRN
    "dense_yarn": dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                       vocab_size=128, max_position_embeddings=4096, use_moe=False, inference_rope_scaling=True),
}

for name, kw in CASES.items():
    torch.manual_seed(1234)
    cfg = MiniMindConfig(**kw)
    model = MiniMindForCausalLM(cfg)
    # re-randomize every parameter with a visible scale so tests are discriminative
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
        model.lm_head.weight.copy_(model.model.embed_tokens.weight)  # tied
    model.train()  # train mode => MoE aux_loss is computed; dropout is 0.0 so still deterministic
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)

    sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()
          if "freqs_" not in k}
    save_file(sd, os.path.join(d, "weights.safetensors"))

    g = torch.Generator().manual_seed(7)
    ids = torch.randint(3, cfg.vocab_size, (2, 12), generator=g)
    labels = ids.clone(); labels[0, :4] = -100
    with torch.no_grad():
        o = model(ids, labels=labels)
        # incremental decode logits must equal full-forward logits (KV cache check)
        o1 = model(ids[:, :8], use_cache=True)
        o2 = model(ids[:, 8:], past_key_values=o1.past_key_values, use_cache=True)
        inc = torch.cat([o1.logits, o2.logits], dim=1)
        model.eval()
        gen = model.generate(ids[:, :5], max_new_tokens=10, do_sample=False, eos_token_id=None, use_cache=True)
        gen_nocache = model.generate(ids[:, :5], max_new_tokens=10, do_sample=False, eos_token_id=None, use_cache=False)
        assert torch.equal(gen, gen_nocache), "reference kv-cache mismatch?!"
    cos, sin = precompute_freqs_cis(cfg.head_dim, end=cfg.max_position_embeddings,
                                    rope_base=cfg.rope_theta, rope_scaling=cfg.rope_scaling)
    io = {
        "input_ids": ids.to(torch.int64), "labels": labels.to(torch.int64),
        "logits": o.logits.detach().contiguous(), "loss": o.loss.detach().reshape(1),
        "aux_loss": o.aux_loss.detach().reshape(1), "incremental_logits": inc.contiguous(),
        "greedy_ids": gen.to(torch.int64), "rope_cos": cos[:32].contiguous(), "rope_sin": sin[:32].contiguous(),
    }
    save_file(io, os.path.join(d, "io.safetensors"))
    meta = {k: getattr(cfg, k) for k in [
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "vocab_size", "max_position_embeddings", "rms_norm_eps", "rope_theta",
        "tie_word_embeddings", "use_moe", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
        "norm_topk_prob", "router_aux_loss_coef", "inference_rope_scaling"]}
    meta["rope_scaling"] = cfg.rope_scaling
    json.dump(meta, open(os.path.join(d, "config.json"), "w"), indent=2)
    print(name, "ok", {k: tuple(v.shape) for k, v in io.items()}, "aux", float(o.aux_loss), "loss", float(o.loss))

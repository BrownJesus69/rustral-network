"""Create a full-size (default 64M) ORIGINAL-code checkpoint (.pth) + reference logits, for an end-to-end
`rustral convert --from-pth` compatibility check. Usage: python tools/gen_pth_compat.py <minimind-checkout> <out-dir>"""
import json, os, sys, torch
ref, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, ref)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
cfg = MiniMindConfig()  # hidden 768, 8 layers, 8/4 heads, vocab 6400 -> ~64M params
m = MiniMindForCausalLM(cfg).eval()
torch.save({k: v.half() if v.dtype == torch.float32 else v for k, v in m.state_dict().items()}, os.path.join(out, "minimind.pth"))
m = m.float()
sd = {k: v.float() for k, v in torch.load(os.path.join(out, "minimind.pth")).items()}
m.load_state_dict(sd, strict=False)
ids = torch.randint(3, cfg.vocab_size, (1, 24))
with torch.no_grad():
    logits = m(ids).logits
json.dump({"ids": ids[0].tolist(), "logits_last": logits[0, -1].tolist(), "argmax": logits[0].argmax(-1).tolist(),
           "n_params": sum(p.numel() for p in m.parameters())}, open(os.path.join(out, "ref.json"), "w"))
json.dump({k: getattr(cfg, k) for k in ["hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","head_dim","intermediate_size","vocab_size","max_position_embeddings","rms_norm_eps","rope_theta","tie_word_embeddings","use_moe","num_experts","num_experts_per_tok","moe_intermediate_size","norm_topk_prob","router_aux_loss_coef","inference_rope_scaling"]} | {"rope_scaling": None},
          open(os.path.join(out, "config.json"), "w"), indent=2)
print("params", sum(p.numel() for p in m.parameters()))

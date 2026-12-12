"""Golden chat-template + tokenizer fixtures from the original tokenizer (transformers apply_chat_template)."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])  # dir containing tokenizer.json + tokenizer_config.json
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
cases = [
  dict(name="plain", messages=[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！有什么可以帮你？"}]),
  dict(name="system", messages=[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]),
  dict(name="multi_turn", messages=[{"role":"user","content":"1+1?"},{"role":"assistant","content":"2"},{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]),
  dict(name="reasoning", messages=[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello","reasoning_content":"The user greets me."}]),
  dict(name="inline_think", messages=[{"role":"user","content":"Hi"},{"role":"assistant","content":"<think>\nsay hi\n</think>\n\nHello"}]),
  dict(name="gen_prompt", messages=[{"role":"user","content":"Hi"}], add_generation_prompt=True),
  dict(name="gen_prompt_think", messages=[{"role":"user","content":"Hi"}], add_generation_prompt=True, open_thinking=True),
  dict(name="tools", messages=[{"role":"system","content":"Sys."},{"role":"user","content":"Weather in Paris?"},
       {"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},
       {"role":"tool","content":"{\"temp\": 20}"},{"role":"assistant","content":"It is 20C."}], tools=tools),
]
out = []
for c in cases:
    kw = {k: c[k] for k in ("tools", "open_thinking") if k in c}
    text = tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=c.get("add_generation_prompt", False), **kw)
    out.append({**c, "text": text, "ids": tok(text).input_ids})
texts = ["Hello, world!", "你好，世界", "def f(x):\n    return x*2", "<|im_start|>user\nhi<|im_end|>\n", "  leading and trailing  ", "😀 emoji test"]
enc = [{"text": t, "ids": tok(t, add_special_tokens=False).input_ids} for t in texts]
json.dump({"chat": out, "encode": enc, "special": {"bos": tok.bos_token_id, "eos": tok.eos_token_id, "pad": tok.pad_token_id, "vocab": len(tok)}},
          open("fixtures/tokenizer_cases.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print("ok", len(out), len(enc), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, len(tok))

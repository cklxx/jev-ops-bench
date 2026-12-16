import gc
import json
import math
import random
import time
import torch
import torch.nn.functional as F

assert "model" in globals() and "train_A" in globals() and "all_results" in globals(), "Run stage2 first!"

gc.collect()
torch.cuda.empty_cache()

# Ensure LoRA adapters are active and cleanly initialized at Round 0
model.enable_adapter_layers()
model.config.use_cache = False
if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
    try:
        model.base_model.model.config.use_cache = False
    except Exception:
        pass

with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.zero_()

trainable_params = [p for p in model.parameters() if p.requires_grad]
print(f"Round 0 SFT trainable tensors: {len(trainable_params)} | total elems: {sum(p.numel() for p in trainable_params):,}", flush=True)


def encode_sft_example(row: dict):
    prompt = build_insight_prompt(row["state"], few_shot=False)
    completion = build_sft_completion(row["true_insight_idx"], row["oracle_action_idx"]) + tokenizer.eos_token
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion, add_special_tokens=False)
    return p_ids + c_ids, len(p_ids)


def collate_sft_batch(encoded_batch):
    pad_id = tokenizer.pad_token_id
    max_len = max(len(ids) for ids, _ in encoded_batch)
    bs = len(encoded_batch)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    min_comp_start = max_len
    for i, (ids, p_len) in enumerate(encoded_batch):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, p_len:L] = torch.tensor(ids[p_len:], dtype=torch.long)
        if p_len < min_comp_start:
            min_comp_start = p_len
    start_pos = max(0, min_comp_start - 1)
    assert (labels[:, : start_pos + 1] == -100).all()
    return input_ids.to("cuda:0"), attn_mask.to("cuda:0"), labels.to("cuda:0"), start_pos


sft_encoded = [encode_sft_example(r) for r in train_A]
EPOCHS = 2
BS = 4
total_steps = (len(sft_encoded) // BS) * EPOCHS
optimizer = torch.optim.AdamW(trainable_params, lr=2.5e-4, weight_decay=0.01)

def get_cosine_lr(step, max_steps, base_lr=2.5e-4, min_lr=2.5e-5, warmup=4):
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, max_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

print(f"\n=== Round 0: Light LoRA SFT on Regime A (N={len(sft_encoded)}, epochs={EPOCHS}, bs={BS}, steps={total_steps}) ===", flush=True)
torch.cuda.reset_peak_memory_stats()
rng = random.Random(2026)
model.train()
t_start = time.perf_counter()
step_idx = 0
losses = []

for ep in range(EPOCHS):
    order = list(range(len(sft_encoded)))
    rng.shuffle(order)
    for b_start in range(0, len(order), BS):
        batch_idx = order[b_start : b_start + BS]
        if len(batch_idx) == 0:
            continue
        lr_now = get_cosine_lr(step_idx, total_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        input_ids, attn_mask, labels, start_pos = collate_sft_batch([sft_encoded[k] for k in batch_idx])
        seq_len = input_ids.shape[1]
        kept_k = seq_len - start_pos

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=kept_k)
        shift_logits = out.logits[:, :-1, :].float().contiguous()
        shift_labels = labels[:, start_pos + 1 :].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        assert torch.isfinite(loss), f"Non-finite SFT loss at step {step_idx}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        losses.append(float(loss.detach()))
        step_idx += 1
        if step_idx % 8 == 0 or step_idx == total_steps:
            elapsed = time.perf_counter() - t_start
            print(
                f"  ep={ep+1}/{EPOCHS} step={step_idx}/{total_steps} | loss={sum(losses[-8:])/len(losses[-8:]):.4f} "
                f"| lr={lr_now:.2e} | elapsed={elapsed:.1f}s",
                flush=True,
            )
        del input_ids, attn_mask, labels, out, shift_logits, shift_labels, loss

del optimizer
gc.collect()
torch.cuda.empty_cache()
print(f"Round 0 SFT finished in {time.perf_counter() - t_start:.1f}s | peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)

print("\n=== Evaluating Round 0 (LoRA SFT) ===")
t_ev = time.perf_counter()
m_r0_A, round0_preds_A = evaluate_model_policy(model, test_A, env_A, few_shot=False, batch_size=8)
m_r0_B, round0_preds_B = evaluate_model_policy(model, test_B, env_B, few_shot=False, batch_size=8)
all_results["runs"]["Round 0 (LoRA SFT)"] = {"A": m_r0_A, "B": m_r0_B}
all_results["round0_preds_B"] = round0_preds_B
r0_backup_dir = os.path.join(OUT_DIR, "round0_adapter")
model.save_pretrained(r0_backup_dir)
with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"Round 0 adapter saved to {r0_backup_dir}", flush=True)
print(f"Round 0 evaluated in {time.perf_counter() - t_ev:.1f}s", flush=True)
print("Round 0 (LoRA SFT) | Regime A:", m_r0_A, flush=True)
print("Round 0 (LoRA SFT) | Regime B:", m_r0_B, flush=True)

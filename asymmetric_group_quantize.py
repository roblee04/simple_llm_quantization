import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def asymmetric_group_quantize(tensor, bits=8, group_size=128):
    out_features, in_features = tensor.shape
    
    assert in_features % group_size == 0, f"in_features {in_features} must be divisible by group_size {group_size}"
    num_groups = in_features // group_size
    
    reshaped_tensor = tensor.view(out_features, num_groups, group_size)
    
    min_val = torch.min(reshaped_tensor, dim=2, keepdim=True)[0]
    max_val = torch.max(reshaped_tensor, dim=2, keepdim=True)[0]
    
    max_val = torch.maximum(max_val, min_val + 1e-7)
    
    q_max = (1 << bits) - 1  # 255 for 8 bits
    scale = (max_val - min_val) / q_max
    
    zero_point = torch.round(-min_val / scale)
    zero_point = torch.clamp(zero_point, 0, q_max)
    
    q_tensor = torch.round(reshaped_tensor / scale) + zero_point
    q_tensor = torch.clamp(q_tensor, 0, q_max).to(torch.uint8)
    
    return q_tensor, scale.to(tensor.dtype), zero_point.to(tensor.dtype)


class AsymmetricGroupQuantLinear(nn.Module):
    def __init__(self, in_features, out_features, W_int, scale, zero_point, group_size, bias=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        
        self.register_buffer('W_int', W_int)
        self.register_buffer('scale', scale)
        self.register_buffer('zero_point', zero_point)
        if bias is not None:
            self.register_buffer('bias', bias)
        else:
            self.bias = None
            
    def forward(self, x):
        W_float = (self.W_int.to(x.dtype) - self.zero_point) * self.scale
        
        W_float = W_float.view(self.out_features, self.in_features)
        
        return F.linear(x, W_float, self.bias)


def quantize_model(module, bits=8, group_size=128):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            target_device = child.weight.device
            
            eff_group_size = group_size if child.in_features % group_size == 0 else child.in_features
                
            q_weights, scales, zero_points = asymmetric_group_quantize(
                child.weight.data, 
                bits=bits, 
                group_size=eff_group_size
            )
            
            quant_layer = AsymmetricGroupQuantLinear(
                in_features=child.in_features,
                out_features=child.out_features,
                W_int=q_weights.to(target_device),
                scale=scales.to(target_device),
                zero_point=zero_points.to(target_device),
                group_size=eff_group_size,
                bias=child.bias.data.to(target_device) if child.bias is not None else None
            )
            
            setattr(module, name, quant_layer)
            del child
        else:
            quantize_model(child, bits=bits, group_size=group_size)


def calculate_perplexity(model, tokenizer, text, device="cuda:0"):
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(inputs.input_ids, labels=inputs.input_ids)
        loss = outputs.loss
        perplexity = torch.exp(loss)
    return perplexity.item()


if __name__ == "__main__":
    model_id = "mlabonne/Meta-Llama-3-8B"
    
    print(f"Loading base model {model_id} onto GPU 0...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cuda:0", 
        torch_dtype=torch.bfloat16
    )
    
    sample_text = "The architecture of a modern GPU is designed to handle massive parallel processing tasks efficiently."
    
    vram_before = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"\n--- BASE MODEL ---")
    print(f"VRAM usage: {vram_before:.2f} GB")
    ppl_base = calculate_perplexity(model, tokenizer, sample_text)
    print(f"Perplexity: {ppl_base:.4f}")

    
    quantize_model(model, bits=8, group_size=128)
 
    vram_after = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"\n--- QUANTIZED MODEL ---")
    print(f"VRAM usage: {vram_after:.2f} GB")
    ppl_quant = calculate_perplexity(model, tokenizer, sample_text)
    print(f"Perplexity: {ppl_quant:.4f}")
    
    print(f"-> Perplexity Degradation: +{(ppl_quant - ppl_base):.4f}")


    prompt = "The architecture of a modern GPU is designed to"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0") 
    
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=2)
        torch.cuda.synchronize()
    
    start_time = time.perf_counter()
    with torch.no_grad(): 
        outputs = model.generate(**inputs, max_new_tokens=40)
        torch.cuda.synchronize() 
    end_time = time.perf_counter()
    
    new_tokens = outputs.shape[1] - inputs.input_ids.shape[1]
    elapsed_time = end_time - start_time
    tps = new_tokens / elapsed_time

    print("\n--- Output ---")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print("----------------")
    print(f"Speed: {tps:.2f} tokens/second")

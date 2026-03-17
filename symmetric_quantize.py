import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def symmetric_quantize(tensor, bits=8, dim=0):
    q_max = (1 << (bits - 1)) - 1  # 127
    abs_max = torch.max(torch.abs(tensor), dim=dim, keepdim=True)[0]
    abs_max = torch.clamp(abs_max, min=1e-7)
    scale = abs_max / q_max
    quantized_tensor = torch.clamp(torch.round(tensor / scale), -q_max, q_max)
    return quantized_tensor.to(torch.int8), scale

class SymmetricQuantLinear(nn.Module):
    def __init__(self, in_features, out_features, W_int, scale, bias=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.register_buffer('W_int', W_int)
        self.register_buffer('scale', scale)
        if bias is not None:
            self.register_buffer('bias', bias)
        else:
            self.bias = None
            
    def forward(self, x):
        W_float = self.W_int.to(x.dtype) * self.scale
        return F.linear(x, W_float, self.bias)

def quantize_model(module, bits=8):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            target_device = child.weight.device
            
            q_weights, scales = symmetric_quantize(child.weight.data, bits=bits, dim=0)
            
            quant_layer = SymmetricQuantLinear(
                in_features=child.in_features,
                out_features=child.out_features,
                W_int=q_weights.to(target_device),
                scale=scales.to(target_device),
                bias=child.bias.data.to(target_device) if child.bias is not None else None
            )
            
            setattr(module, name, quant_layer)
            
            del child
        else:
            quantize_model(child, bits=bits)

def calculate_perplexity(model, tokenizer, text, device="cuda:0"):
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(inputs.input_ids, labels=inputs.input_ids)
        loss = outputs.loss
        perplexity = torch.exp(loss)
        
    return perplexity.item()


if __name__ == "__main__":
    model_id = "mlabonne/Meta-Llama-3-8B"
    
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
    print(f"Base Perplexity: {ppl_base:.4f}")


    print("\nQuantizing model to INT8")
    quantize_model(model, bits=6)

    vram_after = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"\n--- QUANTIZED MODEL ---")
    print(f"VRAM usage: {vram_after:.2f} GB")
    ppl_quant = calculate_perplexity(model, tokenizer, sample_text)
    print(f"Quantized Perplexity: {ppl_quant:.4f}")
    
    # Print the degradation
    ppl_diff = ppl_quant - ppl_base
    print(f"-> Perplexity Degradation: +{ppl_diff:.4f}")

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
    
    num_input_tokens = inputs.input_ids.shape[1]
    num_output_tokens = outputs.shape[1]
    new_tokens = num_output_tokens - num_input_tokens
    
    elapsed_time = end_time - start_time
    tps = new_tokens / elapsed_time

    print("\n--- Output ---")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print("----------------")
    print(f"Time taken:       {elapsed_time:.3f} seconds")
    print(f"Tokens generated: {new_tokens}")
    print(f"Speed:            {tps:.2f} tokens/second")

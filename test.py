import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 模型路径
base_model_path = "D:\\bwei\\zg5\\project2\\qwen3-8b-hf"
adapter_path = "saves/qwen3-8b/lora/sft"

# 1. 先加载tokenizer
print("加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2. 加载基础模型（使用更保守的设置）
print("加载基础模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",  # 指定到GPU
    trust_remote_code=True,
    use_safetensors=True,
    low_cpu_mem_usage=True
)

# 3. 加载LoRA适配器
print("加载LoRA适配器...")
model = PeftModel.from_pretrained(
    base_model,
    adapter_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    is_trainable=False  # 设置为推理模式
)

# 4. 合并LoRA权重（可选，可以提高推理速度）
print("合并LoRA权重...")
model = model.merge_and_unload()

# 5. 推理测试
print("\n开始推理测试...")
prompt = "什么是高血压？"

messages = [
    {"role": "system", "content": "你是一个专业的医疗助手。"},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt").to("cuda:0")

# 生成回复
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"\n问题: {prompt}")
print(f"回答: {response}")
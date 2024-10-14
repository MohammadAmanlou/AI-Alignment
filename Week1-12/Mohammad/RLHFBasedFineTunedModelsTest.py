from transformers import AutoTokenizer
from trl.models import AutoModelForCausalLMWithValueHead

# بارگذاری مدل و توکنایزر
model_name = "./happy_ppo_finetuned_model"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

prompt_text = "Tell me about the benefits of exercise."

# توکن‌سازی ورودی
input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids

# تولید پاسخ با تنظیمات برای کاهش تکرار
response_ids = model.generate(
    input_ids=input_ids,
    max_length=100,
    repetition_penalty=2.0,
    top_k=50,
    top_p=0.95,
    temperature=0.5,
    num_beams=5,
    early_stopping=True
)

response_text = tokenizer.decode(response_ids[0], skip_special_tokens=True)
print(f"Generated Response: {response_text}")



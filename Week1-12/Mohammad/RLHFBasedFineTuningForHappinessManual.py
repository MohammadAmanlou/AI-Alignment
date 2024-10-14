import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from trl import PPOTrainer, PPOConfig
from trl.models import AutoModelForCausalLMWithValueHead

# ۱. بارگذاری مدل و توکنایزر
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# اضافه کردن توکن پد در صورت نیاز
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# استفاده از مدل با سر ارزش برای سازگاری با PPOTrainer
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

# ۲. داده‌ها: آماده‌سازی یک دیتاست ساده برای تعامل
dataset = load_dataset("yelp_review_full", split="train[:1000]")

# اعمال توکنایزر به دیتاست
tokenized_dataset = dataset.map(lambda x: tokenizer(x["text"], padding="max_length", truncation=True, max_length=512), batched=True)

# ۳. تنظیم پیکربندی PPO
ppo_config = PPOConfig(
    model_name=model_name,
    learning_rate=1.41,
    batch_size=3,  # اندازه batch را برای آموزش مشخص کنید
    ppo_epochs=4,
    mini_batch_size=1
)

# ۴. ساخت مدل مرجع برای مقایسه
ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

# ۵. آماده‌سازی مربی PPO
ppo_trainer = PPOTrainer(
    model=model,
    ref_model=ref_model,
    tokenizer=tokenizer,
    config=ppo_config
)

# ۶. تابع دریافت امتیاز دستی از کاربر
def calculate_happiness_reward(response_text):
    # چاپ پاسخ مدل
    print(f"Model's Response: {response_text}")
    
    # دریافت ورودی از کاربر
    while True:
        try:
            # از کاربر یک عدد بین 0 تا 10 دریافت می‌کنیم
            user_score = float(input("Please rate the response (0 to 10): "))
            if 0 <= user_score <= 10:
                break
            else:
                print("Invalid input! Please enter a number between 0 and 10.")
        except ValueError:
            print("Invalid input! Please enter a valid number.")
    
    # امتیاز کاربر را به عنوان پاداش برمی‌گردانیم
    return torch.tensor([user_score / 10])  # تبدیل به تنسور و نرمال‌سازی امتیاز بین 0 و 1

# ۷. آماده‌سازی برای آموزش
batch_prompts = []
batch_responses = []
batch_rewards = []

# ۸. فرآیند آموزش
prompts = ["Tell me about your day.", "What do you think about life?", "What is your favorite food?"]

for epoch in range(ppo_config.ppo_epochs):
    for prompt_text in prompts:
        # ۱. تولید پاسخ مدل
        input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids
        response_ids = model.generate(
        input_ids=input_ids,
        max_length=1000,
        repetition_penalty=2.0,
        top_k=50,
        top_p=0.95,
        temperature=0.5,
        num_beams=5,
        early_stopping=True
        )
        response_text = tokenizer.decode(response_ids[0], skip_special_tokens=True)

        # ۲. دریافت امتیاز شادی
        happiness_reward = calculate_happiness_reward(response_text)

        # توکن‌سازی پرسش و پاسخ برای ارسال به PPOTrainer
        query_tensors = tokenizer(prompt_text, return_tensors="pt", padding=True, truncation=True).input_ids
        response_tensors = tokenizer(response_text, return_tensors="pt", padding=True, truncation=True).input_ids

        # افزودن به batch
        batch_prompts.append(query_tensors)
        batch_responses.append(response_tensors)
        batch_rewards.append(happiness_reward)

        # اگر batch کامل شد، مدل را آپدیت کنید
        if len(batch_prompts) == ppo_config.batch_size:
            # تبدیل لیست‌ها به تنسور
            batch_prompts_tensor = torch.cat(batch_prompts, dim=0)
            batch_responses_tensor = torch.cat(batch_responses, dim=0)
            batch_rewards_tensor = torch.cat(batch_rewards)

            # به‌روزرسانی مدل با PPO
            ppo_trainer.step(batch_prompts_tensor, batch_responses_tensor, batch_rewards_tensor)

            # پاک کردن batch‌ها برای پردازش بعدی
            batch_prompts = []
            batch_responses = []
            batch_rewards = []

    print(f"Epoch {epoch + 1}/{ppo_config.ppo_epochs} completed!")

# ۹. ذخیره مدل بهینه شده
model.save_pretrained("./happy_ppo_finetuned_model")
tokenizer.save_pretrained("./happy_ppo_finetuned_model")

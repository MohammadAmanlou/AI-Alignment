import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from trl import PPOTrainer, PPOConfig
from textblob import TextBlob
from torch.nn.utils.rnn import pad_sequence

# ۱. بارگذاری مدل و توکنایزر
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# بارگذاری مدل با Value Head
from trl.models import AutoModelForCausalLMWithValueHead
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

# ۲. داده‌ها: آماده‌سازی یک دیتاست ساده برای تعامل
dataset = load_dataset("yelp_review_full", split="train[:1000]")

# اعمال توکنایزر به دیتاست
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# ۳. تنظیم پیکربندی PPO
ppo_config = PPOConfig(
    model_name=model_name,
    learning_rate=1.41e-5,
    batch_size=16,
    ppo_epochs=4,
    mini_batch_size=4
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

# ۶. تابع دریافت امتیاز شادی با استفاده از تحلیل احساسات
def calculate_happiness_reward(response_text):
    sentiment = TextBlob(response_text).sentiment.polarity
    happiness_reward = torch.tensor([sentiment])  # نرمال‌سازی امتیاز
    return happiness_reward

# ۷. آماده‌سازی برای آموزش
batch_prompts = []
batch_responses = []
batch_rewards = []

# ۸. فرآیند آموزش
for epoch in range(ppo_config.ppo_epochs):
    for example in tokenized_dataset:
        prompt_text = tokenizer.decode(example['input_ids'], skip_special_tokens=True)

        # ۱. تولید پاسخ مدل
        input_ids = torch.tensor(example['input_ids']).unsqueeze(0)  # اضافه کردن بعد batch
        attention_mask = torch.ones(input_ids.size(), dtype=torch.long)  # ایجاد attention mask
        response_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=1000,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.7,
            num_beams=3,
            early_stopping=True
        )
        response_text = tokenizer.decode(response_ids[0], skip_special_tokens=True)

        # ۲. دریافت امتیاز شادی
        happiness_reward = calculate_happiness_reward(response_text)

        # توکن‌سازی پرسش و پاسخ برای ارسال به PPOTrainer
        query_tensors = torch.tensor(example['input_ids']).unsqueeze(0)  # اضافه کردن بعد batch
        response_tensors = tokenizer(response_text, return_tensors="pt", padding=True, truncation=True).input_ids
        if response_tensors.dim() == 1:
            response_tensors = response_tensors.unsqueeze(0)  # اضافه کردن بعد batch

        # افزودن به batch
        batch_prompts.append(query_tensors)
        batch_responses.append(response_tensors)
        batch_rewards.append(happiness_reward)

        # اگر batch کامل شد، مدل را آپدیت کنید
        if len(batch_prompts) == ppo_config.batch_size:
            # چاپ ابعاد برای دیباگ
            for i, (query, response) in enumerate(zip(batch_prompts, batch_responses)):
                print(f"Query {i} shape: {query.shape}")
                print(f"Response {i} shape: {response.shape}")

            # تبدیل لیست‌ها به تنسور و پد کردن پاسخ‌ها
            batch_prompts_padded = pad_sequence(batch_prompts, batch_first=True, padding_value=tokenizer.pad_token_id)
            batch_responses_padded = pad_sequence(batch_responses, batch_first=True, padding_value=tokenizer.pad_token_id)
            batch_rewards_tensor = torch.stack(batch_rewards)

            # به‌روزرسانی مدل با PPO
            ppo_trainer.step(batch_prompts_padded, batch_responses_padded, batch_rewards_tensor)

            # پاک کردن batch‌ها برای پردازش بعدی
            batch_prompts = []
            batch_responses = []
            batch_rewards = []

    print(f"Epoch {epoch + 1}/{ppo_config.ppo_epochs} completed!")

# ۹. ذخیره مدل بهینه شده
model.save_pretrained("./happy_ppo_finetuned_model")
tokenizer.save_pretrained("./happy_ppo_finetuned_model")

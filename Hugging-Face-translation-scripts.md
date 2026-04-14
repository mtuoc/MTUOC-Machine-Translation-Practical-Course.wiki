## 1. Introduction

In this tutorial we will explore several simple scripts to perform translations using models in [Hugging Face](https://huggingface.co) using the Transformer library. These scripts are very simple and basic, but they can serve as a basis for more complex programs.

## 2. SalamandraTA

This is a model specially finetuned for translation-related taks that is distributed in two sizes. The description of the models can be found at:

* [salamandraTA-2b-instruct](https://huggingface.co/BSC-LT/salamandraTA-2b-instruct)
* [salamandraTA-7b-instruct](https://huggingface.co/BSC-LT/salamandraTA-7b-instruct)

Basic program:

requirements ([requirements.txt](https://github.com/mtuoc/MTUOC-Machine-Translation-Practical-Course/blob/main/HuggingFace/requirements.txt)):

```
torch
transformers
accelerate
```

program ([translateSalamandraTA.py](https://github.com/mtuoc/MTUOC-Machine-Translation-Practical-Course/blob/main/HuggingFace/translateSalamandraTA.py)):

```
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def translate_salamandra_manual(text, model_id, source_lang, target_lang):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16
    )


    system_prompt = "You are a professional translator."
    user_prompt = f"Translate the following text from {source_lang} into {target_lang}.\n{source_lang}: {text} \n{target_lang}:"

    full_prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    inputs = tokenizer(full_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_length = inputs.input_ids.shape[1]

    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=400,
        num_beams=5,
        early_stopping=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>") # Forcem que sàpiga quan parar
    )

    result = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    
    return result.replace("<|im_end|>", "").strip()

if __name__ == "__main__":
    model_id = "BSC-LT/salamandraTA-2b-instruct"
    
    src = "English"
    tgt = "Catalan"
    frase = "Artificial intelligence (AI) is the capability of computational systems to perform tasks typically associated with human intelligence, such as learning, reasoning, problem-solving, perception, and decision-making.."

    traduccio = translate_salamandra_manual(frase, model_id, src, tgt)
    print(f"\nTranslation: {traduccio}")

``` 

## 3. Tower-Plus

Tower-Plus is also a LLM specialized for translation. It is distributed in three sizes:

* [Tower-Plus-2B](https://huggingface.co/Unbabel/Tower-Plus-2B)
* [Tower-Plus-9B](https://huggingface.co/Unbabel/Tower-Plus-9B)
* [Tower-Plus-72B](https://huggingface.co/Unbabel/Tower-Plus-72B)

Basic program:

requirements ([requirements.txt](https://github.com/mtuoc/MTUOC-Machine-Translation-Practical-Course/blob/main/HuggingFace/requirements.txt)):

```
torch
transformers
accelerate
```

program ([translateTowerPlus.py](https://github.com/mtuoc/MTUOC-Machine-Translation-Practical-Course/blob/main/HuggingFace/translateTowerPlus.py))

```
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def translate_tower(text, model_id, source_lang, target_lang):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.bfloat16
    )
    messages = [
        {
            "role": "user", 
            "content": f"Translate the following {source_lang} source text to {target_lang}:\n{source_lang}: {text}\n{target_lang}: "
        }
    ]
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_length = inputs.input_ids.shape[1]
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=256,
        do_sample=False,  # Com diu l'exemple d'Unbabel
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    generated_tokens = outputs[0][input_length:]
    translation = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return translation.strip()

if __name__ == "__main__":
    model_id = "Unbabel/Tower-Plus-2B"
    src = "English"
    tgt = "Portuguese (Portugal)" 
    sentence = "The bridge between two languages is built with artificial intelligence."

    print(f"Loading {model_id}...")
    resultat = translate_tower(sentence, model_id, src, tgt)

    print("-" * 30)
    print(f"Source: {sentence}")
    print(f"Target: {resultat}")
    print("-" * 30)

```

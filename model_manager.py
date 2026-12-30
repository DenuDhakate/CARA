import gc
import random
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

SMALL_MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'
MEDIUM_MODEL_NAME = 'Qwen/Qwen2.5-1.5B-Instruct'
small_model = small_tokenizer = None
medium_model = medium_tokenizer = None


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def load_small_model():
    global small_model, small_tokenizer, medium_model, medium_tokenizer
    if small_model is not None:
        return
    if medium_model is not None:
        medium_model = medium_tokenizer = None
        clear_gpu()
    print('Loading Small Model...')
    small_tokenizer = AutoTokenizer.from_pretrained(SMALL_MODEL_NAME)
    small_model = AutoModelForCausalLM.from_pretrained(
        SMALL_MODEL_NAME, torch_dtype=torch.float16, device_map='cuda')
    small_model.eval()
    print('Small Model Ready!')


def load_medium_model():
    global small_model, small_tokenizer, medium_model, medium_tokenizer
    if medium_model is not None:
        return
    if small_model is not None:
        small_model = small_tokenizer = None
        clear_gpu()
    print('Loading Medium Model...')
    medium_tokenizer = AutoTokenizer.from_pretrained(MEDIUM_MODEL_NAME)
    medium_model = AutoModelForCausalLM.from_pretrained(
        MEDIUM_MODEL_NAME, torch_dtype=torch.float16, device_map='cuda')
    medium_model.eval()
    print('Medium Model Ready!')


def generate_response(query, route, max_new_tokens=200, *, return_stats=False, seed=None):
    if route not in ('SMALL', 'MEDIUM'):
        raise ValueError('route must be SMALL or MEDIUM')
    synchronize()
    start = time.perf_counter()
    was_loaded = (small_model is not None if route == 'SMALL' else medium_model is not None)
    switched = (medium_model is not None if route == 'SMALL' else small_model is not None)
    if route == 'SMALL':
        load_small_model()
        model, tokenizer = small_model, small_tokenizer
    else:
        load_medium_model()
        model, tokenizer = medium_model, medium_tokenizer
    synchronize()
    load_seconds = time.perf_counter() - start if not was_loaded else 0.0
    if seed is not None:
        set_seed(seed)
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': query}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt').to(model.device)
    synchronize()
    inference_start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                temperature=0.7, do_sample=True)
    synchronize()
    seconds = time.perf_counter() - inference_start
    generated = output[0][inputs['input_ids'].shape[1]:]
    new_tokens = int(generated.numel())
    response = tokenizer.decode(generated, skip_special_tokens=True)
    if not return_stats:
        return response
    return {'response': response, 'route': route, 'seconds': seconds,
            'new_tokens': new_tokens, 'tokens_per_second': new_tokens / seconds if seconds else 0.0,
            'hit_cap': new_tokens >= max_new_tokens, 'load_seconds': load_seconds,
            'model_switched': switched, 'was_loaded': was_loaded,
            'total_seconds': time.perf_counter() - start, 'seed': seed}

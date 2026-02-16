import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_llm():
    """
    Load lightweight local LLM (Phi-2)
    """

    model_name = "microsoft/phi-2"

    print("Loading local LLM... (first time will download ~1.5GB)")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    low_cpu_mem_usage=True
)


    return tokenizer, model


"""Dataset formatting utilities compatible with the CoMoL commonsense setup."""

import os
from typing import Any, Dict

from datasets import load_dataset
from transformers import DataCollatorForSeq2Seq


PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}


def format_text(example: Dict[str, Any], data_name: str, prompt_only: bool = True) -> Dict[str, Any]:
    """Format one instruction example into the prompt style used by CoMoL."""
    if data_name == "humaneval":
        example["instruction"] = example["prompt"]
    elif data_name == "mbpp":
        instruction = example["text"]
        instruction = instruction + "\nExamples:\n" + "\n".join(example["test_list"])
        example["instruction"] = instruction

    if "input" in example and example["input"]:
        text = PROMPT_DICT["prompt_input"].format_map(example)
    else:
        text = PROMPT_DICT["prompt_no_input"].format_map(example)

    if not prompt_only:
        text += f"{example['output']}"

    example["data_name"] = data_name
    example["text"] = text
    return example


def tokenize_text(example, tokenizer, max_length):
    """Supervise the full sequence, including EOS, before batch padding."""
    out = tokenizer(example["text"], truncation=True, max_length=max_length, padding=False)
    ids = out["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None and ids and ids[-1] != eos and len(ids) < max_length:
        ids.append(eos)
        out["attention_mask"].append(1)
    out["labels"] = ids.copy()
    return out


def build_data_collator(tokenizer):
    # Pad labels separately so EOS remains supervised even when it shares the PAD ID.
    return DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8, return_tensors="pt")


def get_formatted_datasets(data_path: str, prompt_only: bool):
    """Load a HF/local dataset and add a formatted ``text`` column."""
    data_name = os.path.basename(data_path).lower()
    datasets = load_dataset(path=data_path)
    split_0 = list(datasets.keys())[0]
    print(f"Datasets: {datasets}")
    print(f"Example: {datasets[split_0][0]}")

    formatted_datasets = datasets.map(
        lambda example: format_text(example, data_name, prompt_only=prompt_only),
        batched=False,
        load_from_cache_file=False,
        keep_in_memory=True,
    )
    print(f"Formatted datasets: {formatted_datasets}")
    print(f"Formatted example: {formatted_datasets[split_0][0]}")
    print(f"Text example:\n{formatted_datasets[split_0]['text'][0]}")
    return formatted_datasets

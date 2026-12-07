"""The LLM tasks (OpenBookQA, ARC-Challenge) as each producer's code writes the prompts for Llama-2-7B.

IvonLoraPrompts uses ../ivon-lora's data.py, BlobPrompts ../bayesian-peft's S2SDataset_Classification; each imports
its producer's modules by name, so it runs only in that producer's venv (Python 3.10 at the oldest; keep this file
and cvp.data.base 3.10-safe). A prompt set holds the task's HF splits (data), tokenized; collate left-pads a list of
rows to {input_ids, attention_mask, labels}. TASKS names each LLM model's task and splits; Prompts is one split as a
Dataset of (row, label).

    p = IvonLoraPrompts("openbookqa")
    batch = p.collate([p.data["test"][i] for i in range(8)])
"""
from argparse import Namespace

from torch.utils.data import Dataset

from cvp.data.base import TaskData

BASE_MODEL   = "meta-llama/Llama-2-7b-hf"   # the base both posteriors trained on
IVON_MAX_LEN = 320                          # ivon-lora's finetune.py --max_length
BLOB_MAX_LEN = 300                          # BLoB's run/main.py --max-seq-len
TASKS = {   # model -> (task, test split, pool split): the HF splits of the captures and the held-out fits
    "obqa_llama2_lora_ivon": ("openbookqa", "validation", "test"),
    "arcc_llama2_lora_ivon": ("ARC-Challenge", "test", "validation"),
    "obqa_llama2_lora_blob": ("obqa", "validation", "test"),
    "arcc_llama2_lora_blob": ("ARC-Challenge", "validation", "test"),
}


class PromptTask(TaskData):
    """Tokenized prompts of one task: data {HF split: dataset}; a subclass sets data and collate."""

    def splits(self, seed: int) -> tuple:
        return self.data["train"], self.data["validation"], self.data["test"]

    def preprocess(self, batch: dict, train: bool) -> dict:
        return batch

    def label(self, row) -> int:
        return int(self.collate([row])["labels"][0])


class IvonLoraPrompts(PromptTask):
    """ivon-lora's prompts: Llama-2's tokenizer (left padding, pad = BOS), at most IVON_MAX_LEN tokens, padded to a
    multiple of 8. tokenizer is the one the answer readout needs."""

    def __init__(self, task: str, batch_size: int = 4, num_workers: int = 0):
        super().__init__(batch_size, num_workers)
        from transformers import AutoTokenizer, DataCollatorWithPadding

        from data import get_processed_datasets, get_raw_datasets  # ivon-lora's data.py
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.bos_token
        self.data = get_processed_datasets(get_raw_datasets(task), task, self.tokenizer, IVON_MAX_LEN)
        self._pad = DataCollatorWithPadding(self.tokenizer, pad_to_multiple_of=8)

    def collate(self, rows) -> dict:
        return self._pad(rows)


class BlobPrompts(PromptTask):
    """BLoB's prompts and collate (S2SDataset_Classification, at most BLOB_MAX_LEN tokens); target_ids are the
    answer tokens. cpu builds BLoB's Accelerator on the CPU."""

    def __init__(self, task: str, cpu: bool = False, batch_size: int = 4, num_workers: int = 0):
        super().__init__(batch_size, num_workers)
        from accelerate import Accelerator
        from dataset.S2SDataset_Classification import S2SDataset_Classification
        ds = S2SDataset_Classification(Accelerator(cpu=cpu), Namespace(model=BASE_MODEL, dataset=task,
            add_space=False, max_seq_len=BLOB_MAX_LEN))
        self.data, self.target_ids, self._clm = ds.dset.dset, ds.dset.target_ids, ds.dset.clm_collate_fn

    def collate(self, rows) -> dict:
        prompts, classes, _ = self._clm(rows)
        return {"input_ids": prompts["input_ids"], "attention_mask": prompts["attention_mask"], "labels": classes}


class Prompts(Dataset):
    """One HF split of a prompt set in row order: (row, label)."""

    def __init__(self, prompts: PromptTask, split: str):
        self.prompts, self.ds = prompts, prompts.data[split]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        row = self.ds[i]
        return row, self.prompts.label(row)

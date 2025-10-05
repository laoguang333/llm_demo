"""Train a causal language model with full-parameter fine-tuning."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import yaml
from torch.utils.data import Dataset, random_split
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration values for model training."""

    config_path: Path
    evaluate_only: bool = False


class CausalLMDataset(Dataset):
    """Tokenizes a text corpus into fixed-length causal language modeling examples."""

    def __init__(self, tokenizer: AutoTokenizer, file_path: Path, block_size: int) -> None:
        self.tokenizer = tokenizer
        self.file_path = file_path
        self.block_size = block_size
        self.examples = self._load_examples()

    def _load_examples(self) -> List[torch.Tensor]:
        text = self.file_path.read_text(encoding="utf-8")
        tokens = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=True,
        )["input_ids"][0]
        total_length = (tokens.size(0) // self.block_size) * self.block_size
        if total_length == 0:
            raise ValueError(
                "Corpus is too small for the configured block size. "
                "Consider reducing block_size or expanding the dataset."
            )
        tokens = tokens[:total_length]
        return list(torch.split(tokens, self.block_size))

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:  # pragma: no cover - trivial
        example = self.examples[index]
        return {"input_ids": example, "labels": example.clone()}


def load_yaml_config(path: Path) -> Dict[str, object]:
    """Load a YAML configuration file."""

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_datasets(
    tokenizer: AutoTokenizer,
    corpus_path: Path,
    block_size: int,
    validation_ratio: float,
) -> Dict[str, Optional[Dataset]]:
    """Create train/validation splits for the tokenized corpus."""

    dataset = CausalLMDataset(tokenizer, corpus_path, block_size)
    if validation_ratio <= 0:
        return {"train": dataset, "eval": None}

    validation_ratio = min(max(validation_ratio, 0.0), 0.5)
    eval_size = max(1, int(len(dataset) * validation_ratio))
    train_size = len(dataset) - eval_size
    train_dataset, eval_dataset = random_split(
        dataset,
        [train_size, eval_size],
        generator=torch.Generator().manual_seed(42),
    )
    return {"train": train_dataset, "eval": eval_dataset}


def prepare_tokenizer(tokenizer_cfg: Dict[str, object]) -> AutoTokenizer:
    """Instantiate and configure the tokenizer."""

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfg.get("name", "gpt2"),
        revision=tokenizer_cfg.get("revision"),
    )
    padding_side = tokenizer_cfg.get("padding_side")
    if isinstance(padding_side, str):
        tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prepare_model(model_cfg: Dict[str, object], tokenizer: AutoTokenizer) -> AutoModelForCausalLM:
    """Load the causal language model and align embeddings with the tokenizer."""

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.get("name", "gpt2"),
        revision=model_cfg.get("revision"),
    )
    model.resize_token_embeddings(len(tokenizer))
    return model


def configure_training_arguments(cfg: Dict[str, object]) -> TrainingArguments:
    """Create Hugging Face `TrainingArguments` from the configuration map."""

    output_dir = cfg.get("output_dir", "outputs/full_finetune")
    arguments = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=cfg.get("batch_size", 2),
        per_device_eval_batch_size=cfg.get("eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        num_train_epochs=cfg.get("epochs", 1),
        learning_rate=cfg.get("learning_rate", 5e-5),
        weight_decay=cfg.get("weight_decay", 0.0),
        warmup_steps=cfg.get("warmup_steps", 0),
        logging_steps=cfg.get("logging_steps", 10),
        save_total_limit=cfg.get("save_total_limit", 1),
        fp16=cfg.get("fp16", False),
        evaluation_strategy=cfg.get("evaluation_strategy", "no"),
        eval_steps=cfg.get("eval_steps"),
        save_steps=cfg.get("save_steps", 0),
        report_to=cfg.get("report_to", []),
        push_to_hub=cfg.get("push_to_hub", False),
    )
    seed = cfg.get("seed")
    if seed is not None:
        set_seed(int(seed))
    return arguments


def run_training(config: Dict[str, object], evaluate_only: bool = False) -> None:
    """Execute full-parameter training or evaluation."""

    model_cfg = config.get("model", {})
    tokenizer_cfg = config.get("tokenizer", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})

    tokenizer = prepare_tokenizer(tokenizer_cfg)

    block_size = int(training_cfg.get("block_size", 128))
    if block_size > tokenizer.model_max_length:
        LOGGER.warning(
            "Configured block_size=%s exceeds tokenizer.model_max_length=%s. Using the smaller value.",
            block_size,
            tokenizer.model_max_length,
        )
        block_size = min(block_size, tokenizer.model_max_length)

    datasets = build_datasets(
        tokenizer,
        Path(data_cfg.get("path", "data/sample_corpus.txt")),
        block_size,
        float(data_cfg.get("validation_ratio", 0.1)),
    )

    model = prepare_model(model_cfg, tokenizer)

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    training_args = configure_training_arguments(training_cfg)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["eval"],
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    if evaluate_only:
        LOGGER.info("Running evaluation only.")
        metrics = trainer.evaluate()
        LOGGER.info("Evaluation metrics: %s", metrics)
        return

    LOGGER.info("Starting training...")
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
    LOGGER.info("Training complete. Artifacts stored in %s", training_args.output_dir)


def parse_args(argv: Optional[Iterable[str]] = None) -> TrainingConfig:
    """Parse CLI arguments for the training script."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to the YAML configuration file.")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip training and only run evaluation using the provided checkpoint.",
    )
    args = parser.parse_args(argv)
    return TrainingConfig(config_path=args.config, evaluate_only=args.evaluate_only)


def main(argv: Optional[Iterable[str]] = None) -> None:
    """Entrypoint that orchestrates configuration loading and training."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    options = parse_args(argv)
    config = load_yaml_config(options.config_path)
    run_training(config, evaluate_only=options.evaluate_only)


if __name__ == "__main__":
    main()

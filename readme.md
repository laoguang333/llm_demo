# LLM Full-Parameter Training Demo

This repository provides a minimal, end-to-end example of training a causal language model with **all parameters updated** (no adapters or LoRA) using Hugging Face's `transformers` library. The goal is to demonstrate the moving pieces required to reproduce a small-scale experiment that you can extend to larger datasets and models.

## Project Structure

- `AGENTS.md` – Architecture and contribution guidelines for agents or automated tooling.
- `configs/` – YAML configuration files that describe training hyperparameters and data locations.
- `data/` – Sample corpora for quick experiments.
- `scripts/` – Python entry points for dataset preparation and model training.
- `readme.md` – This documentation.

## Quickstart

1. **Install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Inspect the configuration**
   The default configuration lives in [`configs/full_finetune.yaml`](configs/full_finetune.yaml). Adjust the dataset path, batch size, or learning rate as needed.

3. **Run full-parameter training**
   ```bash
   python -m scripts.train configs/full_finetune.yaml
   ```

   The command loads GPT-2 weights, tokenizes the corpus, and fine-tunes every parameter on the dataset. Checkpoints and logs are written to the `outputs/` directory specified in the configuration.

4. **Resume or evaluate**
   To resume training from the last checkpoint, update `output_dir` in the config to point to the checkpoint folder and rerun the training command. Evaluation-only runs can be triggered by adding `--evaluate-only` to the command line.

## Dataset

The included [`data/sample_corpus.txt`](data/sample_corpus.txt) file contains a small, multi-domain corpus constructed from permissive sources. Replace it with your own dataset for serious experiments. The trainer performs an 90/10 split by default; change `data.validation_ratio` in the config to control the split.

## Notes

- The demo is designed to run on modest hardware, but GPU acceleration is strongly recommended.
- To keep the example lightweight, the provided corpus is tiny. For meaningful results, use a larger dataset and consider gradient accumulation.
- This project intentionally avoids parameter-efficient fine-tuning techniques so that you can observe the full cost of training every model weight.

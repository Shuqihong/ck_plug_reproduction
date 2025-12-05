# CK-PLUG Reproduction

Reproduction of "Parameters vs. Context: Fine-Grained Control of Knowledge Reliance in Language Models" with additional baselines.

## Structure
- `baselines/` - Implementation of methods
  - `ck_plug.py` - CK-PLUG reproduction
  - `prompt_baseline.py` - Prompt-based control strategies
  - `cad_baseline.py` - Context-Aware Decoding (Shi et al.)
  - `confidence_filtering.py` - Confidence-based passage filtering
- `experiments/` - Experiment scripts
- `results/` - Experiment results (.json)

## Requirements
```
pip install -r requirements.txt
```

## Original Repository
CK-PLUG: https://github.com/byronBBL/CK-PLUG

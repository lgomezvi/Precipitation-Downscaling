"""preds/{model}_{split}.npy -> metrics/{model}_{split}.json (CLAUDE.md section 4). Owner: T1.

Reads only preds/*.npy; never imports a model module.
Usage: PYTHONPATH=src python -m aml.eval --model unet --split val
"""


def evaluate(model: str, split: str) -> dict:
    """Compute the metrics JSON schema dict for one model and split, on all and wet hours."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()

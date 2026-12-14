# Phi-4 fine-tuning code

This initial upload contains the Phi-4 dataset build, verification, QLoRA
training, and evaluation scripts. It does not contain training or evaluation
datasets, source documents, model weights, adapters, Chroma indexes, or run
outputs.

The `scripts/` directory holds the training and earlier dataset-build code.
The latest Step 8 dataset-quality code is kept separately in
`transfer/phi4_dataset_quality_20261203/scripts/`; its builder differs from
the earlier `scripts/build_phi4_targeted_retrain.py`.

The Step 8 runner requires the original transfer package, including its
`package_manifest.json`, candidate JSONL files, and held-out evaluation file.
Those inputs must be supplied separately before running it. The dataset
builders and corpus-backed evaluator also require the exact `scripts/common.py`
from the Linux training bundle. That active version was unavailable in the
local workspace at upload time and is not included here. Do not use an older
inspection copy in its place without verifying its hash against the Linux run.

The existing Linux environment and pinned local Phi-4 model remain the runtime
dependencies; this source upload does not install or modify either one.

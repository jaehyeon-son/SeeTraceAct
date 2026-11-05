# SeeTraceAct

Official implementation of *SeeTraceAct: Visibility-Aware Latent Planning from Cross-Embodiment Demonstration Videos* (CoRL 2026).

🌐 [Project page](https://jaehyeon-son.github.io/seetraceact/) | 📄 [Paper](https://arxiv.org/abs/2606.02745) | 🤗 [Dataset](https://huggingface.co/datasets/Sondroid/RoboCasa-DC)

## Table of Contents

1. [Installation](#installation)
   - [GR00T N1.5](#1-gr00t-n15)
   - [V-JEPA 2](#2-v-jepa-2)
   - [RoboCasa v0.2](#3-robocasa-v02)
2. [Dataset (RoboCasa-DC)](#dataset-robocasa-dc)
3. [Preprocessing](#preprocessing)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Citation](#citation)
7. [License](#license)

## Installation

Two conda environments are required:

- `gr00t` — used for preprocessing and **training**.
- `robocasa` — used for **evaluation** in the RoboCasa simulator.

### 1. GR00T N1.5

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T
conda create -n gr00t python=3.10
conda activate gr00t
pip install --upgrade setuptools
cd Isaac-GR00T
git checkout 4af2b62
pip install -e .[base]
pip install --no-build-isolation flash-attn==2.7.1.post4
pip install einops_exts pyzmq msgpack
cd ..
```

### 2. V-JEPA 2

```bash
git clone https://github.com/facebookresearch/vjepa2.git
cd vjepa2
git checkout c2963a4
mkdir -p checkpoints
wget https://dl.fbaipublicfiles.com/vjepa2/vitg.pt -P checkpoints
cd ..
```

### 3. RoboCasa v0.2

```bash
conda create -c conda-forge -n robocasa python=3.10
conda activate robocasa

git clone https://github.com/ARISE-Initiative/robosuite
cd robosuite
git checkout v1.5.1
pip install -e .
pip install "mink==0.0.13"
cd ..

git clone https://github.com/robocasa/robocasa
cd robocasa
git checkout 756598a
pip install -e .
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
cd ..

pip install pyzmq msgpack
```

## Dataset (RoboCasa-DC)

The benchmark data is released on [Hugging Face](https://huggingface.co/datasets/Sondroid/RoboCasa-DC) (~5 GB). Download it into `datasets/RoboCasa-DC` at the repository root; every script below looks for it there.

```bash
pip install -U huggingface_hub
hf download Sondroid/RoboCasa-DC --repo-type dataset --local-dir datasets/RoboCasa-DC
```

The download contains:

```
datasets/RoboCasa-DC/
├── panda_train/<Task>/   # Panda-arm trajectories (policy training data); trace/ holds the end-effector traces
├── gr1_train/<Task>/     # GR-1 demonstration videos paired with panda_train by episode index
├── gr1_eval/<Task>/      # GR-1 demonstration videos for the 50 evaluation seeds of each task
└── eval_envs/<Task>/<seed>/   # Panda evaluation scenes restored by eval.py
```

See the dataset card for the file formats and the pairing rule.

## Preprocessing

SeeTraceAct keeps the V-JEPA 2 encoder frozen, so its features for each demonstration video are computed once and reused during training and evaluation. Features are written next to the videos they come from (`videos/chunk-000/observation.images.<camera>_preprocessed/`). Run in the `gr00t` environment, once for the training demos and once for the evaluation demos:

```bash
conda activate gr00t
cd src/robocasa
python preprocess_video_features.py                                                           # gr1_train (default)
python preprocess_video_features.py --video-dataset-path ../../datasets/RoboCasa-DC/gr1_eval  # gr1_eval
```

The training and evaluation scripts read these features by default. They can also encode the videos online (`--no-video-use-preprocessed`), and `--tune-video-encoder` unfreezes the encoder during training.

## Training

Run training in the `gr00t` environment. The entry point is `src/robocasa/train.py`; by default it trains on `datasets/RoboCasa-DC/panda_train` with demonstration videos from `gr1_train`, holding out the five tasks of the category-balanced split. See `python train.py --help` for all options.

```bash
conda activate gr00t
cd src/robocasa
python train.py --help
```

Training scripts with the final hyperparameters are coming soon.

## Evaluation

Evaluation uses a client-server setup so that the policy (`gr00t` environment) and the RoboCasa simulator (`robocasa` environment) can run with separate dependencies:

1. Start the policy server with `src/robocasa/inference_server.py` in the `gr00t` environment. It serves the demonstration videos from `datasets/RoboCasa-DC/gr1_eval`.
2. Run `src/robocasa/eval.py` in the `robocasa` environment, pointing it at the server. It restores the evaluation scenes from `datasets/RoboCasa-DC/eval_envs`; seed `N` of a task is paired with `gr1_eval` episode `N`.

See `python inference_server.py --help` and `python eval.py --help` for all options. Evaluation scripts are coming soon.

## Citation

```bibtex
@inproceedings{son2026seetraceact,
  title     = {SeeTraceAct: Visibility-Aware Latent Planning from Cross-Embodiment Demonstration Videos},
  author    = {Son, Jaehyeon and Kim, Junhyun and Kam, Kyle and Coholich, Jeremiah and Kim, Seok Joon and Kim, Jinhoo and Kim, Chris Dongjoo and Cho, Jaemin and Fox, Dieter and Kira, Zsolt},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026}
}
```

## License

This repository is released under the [Apache License 2.0](LICENSE). Parts of the code are derived from [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (Apache 2.0); the original copyright notices are retained in those files.

<div align="center">

# 🍋 When Life Gives You BC, Make Q-functions:🍹 <br>Extracting Q-values from Behavior Cloning <br>for On-Robot Reinforcement Learning

### [**Paper**](https://q2rl.rai-inst.com/static/pdf/q2rl.pdf) | [**Website**](https://q2rl.rai-inst.com/)

[Lakshita Dodeja](https://lakshitadodeja.github.io/website/)<sup>1,2</sup>,
[Ondrej Biza](https://ondrejbiza.com/)<sup>1</sup>,
[Shivam Vats](https://shivamvats.com/)<sup>2</sup>,
[Stephen Hart](https://www.linkedin.com/in/stephen-hart-3711666/)<sup>1</sup>, 
[Stefanie Tellex](https://h2r.cs.brown.edu/people/)<sup>2</sup>,
[Robin Walters](https://www.robinwalters.com/)<sup>3</sup>,
[Karl Schmeckpeper](https://sites.google.com/view/karlschmeckpeper)<sup>1</sup>, 
[Thomas Weng](https://thomasweng.com/)<sup>1</sup>

<sup>1</sup>Robotics and AI Institute, <sup>2</sup>Brown University, <sup>3</sup>Northeastern University


![Q2RL](Q2RL.jpg)

</div>

## Flow Matching BC branch

Current Lift experiments use v15 data, robosuite 1.5.1 and MuJoCo 3.2.3. Full-data and 20%-data models are separate training runs (seed 1; 2000 epochs x 100 gradient updates).

| Dataset | Early checkpoint | Final checkpoint | Downloads |
|---|---|---|---|
| 100%: 200 demos | Epoch 8: 54% (27/50); independent 54/100 | Epoch 2000: 100% (50/50); no independent final evaluation | [Full-data models](pretrained_models/lift_flow_v15_full_seed1/README.md) |
| 20%: 40 demos | Epoch 8: 58% (29/50); independent evaluation pending | Epoch 2000: 100% (50/50); no independent final evaluation | [20%-data models](pretrained_models/lift_flow_v15_20pct_seed1/README.md) |

- [Current v15 results and learning curves](docs/results/lift_flow_v15/README.md)
- [Flow implementation and experiment documentation](FLOW_POLICY.md)
- [Historical v1.4.1 results](docs/results/lift_flow_seed1_2000/README.md)

The model directories provide verified Release downloaders. Keep the Release assets available. Use the matching environment in each model's manifest; the historical setup_oscar.sh profile uses older simulator versions.

## Q2RL with action chunks

The [state trainer](main/q2rl/q2rl_state_chunks.py) supports Lift and Can with
a frozen Flow Matching behavior policy (BC) and a trainable Gaussian or Flow
actor. At each decision, Q-gating compares the RL proposal's minimum critic
estimate with the BC value. It executes up to five actions from one proposal
and stops early on success or timeout. The TD backup discounts by the actual
number of steps executed and uses an RL proposal for the next chunk.

### Environment and checkpoints

Run from the repository root. Use a separate Python 3.10 environment for
robosuite 1.5.1 and MuJoCo 3.2.3. The original installation profile below
targets older simulator versions.

```bash
python3.10 -m venv .venv-chunks
source .venv-chunks/bin/activate
python -m pip install 'setuptools<82' wheel
python -m pip install -r scripts/flow/requirements-state-v15.txt -e ./robomimic
export PYTHONPATH="$PWD/robomimic:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export USE_FLAX=0 MUJOCO_GL=disable
python -m unittest discover -s tests -v
```

The JAX packages above support CPU checks. For GPU training, install a
compatible CUDA build of JAX 0.4.33 and PyTorch 2.9.0 and verify that both
frameworks see the GPU. Can runs the frozen BC policy in a separate process.

| Task | Frozen BC | Configuration |
|---|---|---|
| Lift | Full-data epoch 8 | [Lift v15](pretrained_models/lift_flow_v15_full_seed1/config.json) |
| Can | Epoch 28 | [Can v15](experiments/configs/flow/can_low_dim_v15.json) |

Use the [Lift downloader](pretrained_models/lift_flow_v15_full_seed1/README.md)
with `--checkpoint early`. Provide a matching local Can checkpoint for Can.
Each command below starts one independent run and requires a fresh output directory.

### Training and evaluation

The [launcher](scripts/flow/train_state_chunks.sh) takes the task, RL actor,
BC checkpoint path, output directory, training seed and an optional Flow Q
coefficient. The examples use seed 0. Use seeds 10 and 20 for repeats and
choose distinct output paths.

```bash
lift=pretrained_models/lift_flow_v15_full_seed1/model_epoch_8.pth
can=/path/to/can/model_epoch_28.pth
bash scripts/flow/train_state_chunks.sh lift gaussian "$lift" results/lift-gaussian-s0 0
bash scripts/flow/train_state_chunks.sh lift flow "$lift" results/lift-flow-q07-s0 0 0.7
bash scripts/flow/train_state_chunks.sh lift flow "$lift" results/lift-flow-q014-s0 0 0.14
bash scripts/flow/train_state_chunks.sh lift flow "$lift" results/lift-flow-q007-s0 0 0.07
bash scripts/flow/train_state_chunks.sh can flow "$can" results/can-flow-q007-s0 0 0.07
```

The default schedule collects 100 BC episodes, runs 20,000 warmup updates
and trains for 500,000 environment steps with batch size 256 and UTD 4.
The Gaussian actor uses its mode for gating. The Flow actor samples one
chunk using Gaussian noise and ten Euler steps.

| Actor | Online actor objective | Q coefficient |
|---|---|---|
| Gaussian | `-(1 - b) * mean(Q) + b * NLL` | Derived from BC weight |
| Flow | `-w * mean(Q) + b * FM` | Set with `--flow_q_weight` |

Here `b = --bc_weight` is 0.3 in the launcher. Omitting `w` defaults to
`1 - b`. Setting it to zero removes the actor's Q gradient while retaining
critic updates and gating. During warmup the Flow actor matches collected
actions. Online it matches frozen BC proposals, with squared velocity errors
summed over 35 coordinates and averaged over the batch. The Q gradient
passes through the Euler sampler.

Each run writes `progress.jsonl` and checkpoints under `agent/`. Checkpoints
are scheduled every 50,000 steps. Every 20,000 steps, 20 gated episodes use
the evaluation seed `100000 + training seed`. Use `scheduled_steps` to align
curves and `online_steps` for actual counts. The metric `bc_actions` measures
the fraction of executed environment steps contributed by BC. Loss metrics
sample the latest training update. See the [compatibility notes](docs/ROBOMIMIC_COMPATIBILITY.md)
for shorter checks and implementation details.

## Installation

We provide installation instructions with conda and uv.

### Install with conda
1. **Setup Conda Environment:**
    ```bash
    conda create -n q2rl python=3.10 -y
    conda activate q2rl
    ```
2. **Install other requirements and JAX:**
    ```bash
    pip install -r requirements.txt
    ```

3. **Install D4RL and Adroit Envs:**

    We use the D4RL and Adroit Envs versions from [WSRL](https://github.com/zhouzypaul/wsrl) repo. Copying instructions from WSRL:
    
    This fork incorporates the antmaze-ultra environments and fixes the kitchen environment rewards to be consistent between the offline dataset and the environment.
    ```
    git clone git@github.com:zhouzypaul/D4RL.git
    cd D4RL
    pip install -e .
    ```

    To use Mujoco, you would also need to install mujoco manually to `~/.mujoco/` (for more instructions on download see [here](https://github.com/openai/mujoco-py?tab=readme-ov-file#install-mujoco)), and use the following environment variables
    ```bash
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
    ```
  
    To use the adroit envs, you would need
    ```
    git clone --recursive https://github.com/nakamotoo/mj_envs.git
    cd mj_envs
    git submodule update --remote
    pip install -e .
    ```

    Download the adroit dataset from [here](https://drive.google.com/file/d/1yUdJnGgYit94X_AvV6JJP5Y3Lx2JF30Y/view) and unzip the files into `data/adroit_data/offpolicy_hand_data`.
    If you would like to put the adroit datasets into another directory, use the environment variable `DATA_DIR_PREFIX` (checkout the code [here](https://github.com/zhouzypaul/wsrl/blob/4b5665987079934a926c10a09bd81bc3c48ea9fa/wsrl/envs/adroit_binary_dataset.py#L7) for more details).
    ```bash
    export DATA_DIR_PREFIX=/path/to/your/data
    ```
4. **Install Robomimic:**
    
    We extract log probabilities and entropy of GMM files in `robomimic/robomimic/algo/bc.py` included in this repo. 
    ```
    cd robomimic 
    pip install -e .
    ```   
    
    Install `numpy` and `mujocopy` with these versions if other repos change their versions
    ```
    pip install mujoco==3.1.6 numpy==1.26.1
    ```
5. Activate the conda environment before running any scripts.

### Install with uv
1. Install [`uv`](https://docs.astral.sh/uv/)
2. Clone this repository with `git clone --recursive`, or git clone followed by `git submodule update --init --recursive`.
3. Install Mujoco with `./scripts/install_mujoco.sh`
    a. Ensure that your system has the requisite Mesa development headers installed; on Ubuntu, run `sudo apt install libosmesa6-dev`
    b. Note that you will need to export the environment variables printed by `install_mujoco.sh` to your `.bashrc` or `.zshrc`, or manually export them in your shell before running any scripts
4. Install dependencies with `uv sync`.
5. To use the adroit envs, you would need
    ```
    git clone --recursive https://github.com/nakamotoo/mj_envs.git
    cd mj_envs
    git submodule update --remote
    uv pip install -e .
    ```

    Download the adroit dataset from [here](https://drive.google.com/file/d/1yUdJnGgYit94X_AvV6JJP5Y3Lx2JF30Y/view) and unzip the files into `data/adroit_data/`.
    If you would like to put the adroit datasets into another directory, use the environment variable `DATA_DIR_PREFIX` (check out the code [here](https://github.com/zhouzypaul/wsrl/blob/4b5665987079934a926c10a09bd81bc3c48ea9fa/wsrl/envs/adroit_binary_dataset.py#L7) for more details).
    ```bash
    export DATA_DIR_PREFIX=/path/to/your/data
    ```
6. Either run scripts with `uv run` or execute `source .venv/bin/activate` to enter the virtual environment before running any scripts.

## Running Experiments

All BC policies and datasets are uploaded to huggingface [here](https://hf.co/collections/theaiinstitute/q2rl). 
Run `bash scripts/download.sh`. The script will install the Hugging Face CLI automatically if `hf` is not already installed.

Log in to wandb before running experiments: `wandb login`

We follow a similar structure to [WSRL](https://github.com/zhouzypaul/wsrl). 

All experiment scripts for `q2rl` and baselines are in the `experiments/` directory.
You can modify the paths in the example scripts based on your setup. 

Also export the repo to the python path `export PYTHONPATH=/path/to/q2rl:$PYTHONPATH`. 
The example scripts do this for you.

To kill a running experiment, find the wandb group name from `logs/`, then run `pkill -f "[wandb-group-name]"`.

Experiment progress is logged to wandb (viewable on your wandb dashboard) and locally under `logs/`.

### Docker

The Docker image handles system-level dependencies (CUDA, MuJoCo, Mesa, etc.) while the project source code is mounted from the host at runtime. The project's own packages are installed inside the container by the entrypoint rather than baked into the image. This lets you edit code on the host and immediately use it in the container, and avoids conflicts between the host and container virtual environments (the container's venv lives at `/opt/venv`, separate from any host `.venv`).

1. Build the Docker image:
    ```bash
    docker build --build-arg PRIME_DEPS=1 -t q2rl .
    ```
    `PRIME_DEPS=1` installs the locked third-party dependencies into the image's venv, so containers start with them already present and the runtime `uv sync` only has to add the project itself. Leave it off (the default) for a smaller image if you would rather pay that install once per container instead.
2. Run the container with GPU access, mounting your checkout:
    ```bash
    docker run --runtime=nvidia -v $(pwd):/workspace -it q2rl
    ```
    Python dependencies and mj_envs are installed automatically on first entry. Subsequent entries into the same container skip the install.
3. To run an experiment directly, pass your [wandb API key](https://wandb.ai/authorize) via the environment:
    ```bash
     export WANDB_API_KEY=<your-key>
    docker run --runtime=nvidia -v $(pwd):/workspace -e WANDB_API_KEY=$WANDB_API_KEY -it q2rl bash experiments/scripts/d4rl/pen/launch_q2rl.sh
    ```
    The entrypoint handles dependency installation and venv activation before running the command.

## Changelog

- 2026-05-07: Initial public release.
- 2026-07-01: Bugfix `backend/data/` folder.


## Citation 
If you like our work please cite us: 
```
@inproceedings{dodeja2026q2rl,
  title     = {When Life Gives You BC, Make Q-functions:
               Extracting Q-values from Behavior Cloning
               for On-Robot Reinforcement Learning},
  author    = {Dodeja, Lakshita and Biza, Ondrej and Vats, Shivam and
               Hart, Stephen and Tellex, Stefanie and Walters, Robin and
               Schmeckpeper, Karl and Weng, Thomas},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2026},
}
```

## Credits
This repo is built upon the [WSRL](https://github.com/zhouzypaul/wsrl) and [SERL](https://github.com/rail-berkeley/serl) repositories. 

--------

This repository is released as-is to accompany a paper submission.
If you find any bugs, corrections, or issues that should be resolved for anyone looking to reproduce the results in this repository, please file an issue, and we will look at it as soon as we can.
For other improvements, including new features, we recommend creating your own fork of the repository.

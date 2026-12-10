# MARS: Multi-Mechanism Adaptive Reward-Shaped Safety for Crowd Navigation

Simulation evaluation and visualization code with an example policy for MARS crowd navigation.

## Timeline

- **12/2026:** Test & visualization code release.

## TODO

- [ ] Release training scripts.

## Setup

From the repository root on Linux x86-64, with Conda, GCC/G++, and a compatible NVIDIA driver:

```bash
conda create -n mars-nav python=3.8 pip=24.2 -y
conda activate mars-nav
python -m pip install setuptools==65.5.0 wheel==0.44.0
python -m pip install torch==1.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
CC=gcc CXX=g++ python -m pip install --no-deps --no-build-isolation ./Python-RVO2
```

Evaluation requires two external resources: the DtACI implementation and the GST predictor. From the MARS repository root, clone GenSafe-Nav into a sibling directory and check out the pinned revision:

```bash
git clone https://github.com/tasl-lab/GenSafeNav.git ../GenSafeNav
git -C ../GenSafeNav checkout --detach 01baf926a5c77c1a4ab28635658eb014ef4f1767
python tools/prepare_resources.py ../GenSafeNav
```

## Run

Run the test:

```bash
python test.py
```

To visualize the simulation:

```bash
python visualize.py
```

A reference evaluation log is provided at `trained_models/Ours/test/results.txt`. To evaluate a different robot policy, pass `--model-dir trained_models/ORCA`, `--model-dir trained_models/SF`, or `--model-dir trained_models/GensafeNav` to `python test.py`. For GenSafe-Nav, first run `python tools/prepare_resources.py ../GenSafeNav --with-gensafenav`. Use `--human-policy` to select the pedestrian policy.

## Simulation Demo

The following animations show examples of the robot policies.

| MARS | GenSafeNav |
| :---: | :---: |
| ![MARS simulation](docs/media/demo-seed1536-case211-mars.gif) | ![GenSafeNav simulation](docs/media/demo-seed1536-case211-gensafenav.gif) |
| **ORCA** | **Social Force** |
| ![ORCA simulation](docs/media/demo-seed1536-case211-orca.gif) | ![Social Force simulation](docs/media/demo-seed1536-case211-sf.gif) |

## Disclaimer

Results can vary across software environments. When comparing policies, keep the evaluation scenes and settings fixed.

## Acknowledgements and licenses

We thank the researchers and developers behind [CrowdNav](https://github.com/vita-epfl/CrowdNav),
[CrowdNav++](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph),
[GenSafe-Nav](https://github.com/tasl-lab/GenSafeNav),
[Gumbel Social Transformer](https://github.com/tedhuang96/gst), [DtACI](https://github.com/isgibbs/DtACI),
and [OmniSafe](https://github.com/PKU-Alignment/omnisafe) for their amazing work.

We also acknowledge [OpenAI Baselines](https://github.com/openai/baselines) and
[Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2).
Please cite the original papers when using these methods or implementations.
See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and
`LICENSES/` for component terms.

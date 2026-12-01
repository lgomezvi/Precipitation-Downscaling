# Precipitation-Downscaling

DATA303 AML team project: generative downscaling of ERA5 rainfall (0.25 deg) to 0.1 deg over South Korea, with PARDIG as target.

**Read [stage.md](stage.md) first (current status), then [CLAUDE.md](CLAUDE.md) (the contract).** CLAUDE.md is the single source of truth; AGENTS.md is a symlink to it.

## Quick start (Colab)

```python
from google.colab import drive, auth
drive.mount("/content/drive")
auth.authenticate_user()  # PARDIG only
!git clone https://github.com/lgomezvi/Precipitation-Downscaling || (cd Precipitation-Downscaling && git pull)
%cd Precipitation-Downscaling
!pip install -q -r requirements.txt
!PYTHONPATH=src python -m aml.unet --config configs/unet.yaml
```

## Local tests (CPU, synthetic data)

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest tests/
```

# Precipitation-Downscaling

DATA303 AML team project: generative downscaling of ERA5 rainfall (0.25 deg) to 0.1 deg over South Korea, with PARDIG as target.

Models compare Bilinear ERA5, deterministic U-Net (and terrain ablation), Conditional GAN, Direct DDPM, CorrDiff-style Residual DDPM, a 20-member Mixed Ensemble, and a 4 km RRBF-KMA Radar experiment. See [notebooks/final.ipynb](notebooks/final.ipynb) for the self-contained Colab submission.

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
<!-- done -->

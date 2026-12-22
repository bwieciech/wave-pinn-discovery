# Can a neural network discover the wave equation?

This JAX experiment uses meta-learning to identify which derivatives belong in
the loss function of a physics-informed neural network (PINN). It tests whether
early observations are enough to distinguish waves from diffusion.

## Run the notebook

From the project root, create a Python 3.12 environment and register it with Jupyter.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name wave-pinn-discovery \
    --display-name "Python (wave-pinn-discovery)"
```

Open [wave_discovery.ipynb](wave_discovery.ipynb) in Jupyter, select
**Python (wave-pinn-discovery)**, and choose **Run All**. In **One unseen wave**,
adjust the wave parameters, click **Fit wave**, and press **Play** to compare
the true wave with the PINN forecast.

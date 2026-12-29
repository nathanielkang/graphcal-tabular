"""Minimal example of the correction on synthetic data."""
import numpy as np
import torch

from resishrink import fit_mlp, resishrink_correct


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, size=(900, 6))
    y = np.sin(3 * x[:, 0]) + 0.5 * x[:, 1] ** 2 + rng.normal(0, 0.05, size=900)
    xf, xt, xe = x[:500], x[500:600], x[600:]
    yf, yt, ye = y[:500], y[500:600], y[600:]

    model = fit_mlp(xf, yf, xt, yt, seed=0)
    corrected, info = resishrink_correct(model, xf, yf, xe)
    print(f"neighbors k = {info['k']}, trust level alpha = {info['alpha']:.3f}")
    print("feature weights g =", np.round(info["g"], 2))
    print(f"MAE before correction: {np.mean(np.abs(model.predict(xe) - ye)):.4f}")
    print(f"MAE after correction:  {np.mean(np.abs(corrected - ye)):.4f}")


if __name__ == "__main__":
    main()

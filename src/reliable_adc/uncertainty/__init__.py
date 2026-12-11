"""Post-hoc uncertainty on saved model outputs: calibration, selective prediction, conformal sets.

Everything here works on NumPy arrays of logits or probabilities, so it runs on CPU
over the logits that training already saved, with no model or GPU needed.
"""

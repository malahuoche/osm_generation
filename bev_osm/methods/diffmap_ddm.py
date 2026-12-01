"""DDM constant-drift transitions, independently implemented from the paper.

Reference: Huang et al., arXiv:2306.13720v3, Eqs. (8), (11), (12).
With h_t = c = -z_0, H_t = -t*z_0:
    z_t = (1-t)*z_0 + sqrt(t)*epsilon.
The network's ``clean`` argument predicts z_0, NOT the drift c=-z_0.

This module implements DDM mathematics; it is not verified official DiffMap
sampler code. All random samples are explicit inputs, so callers control RNG.
DiffMap arXiv2405.02008v1 specifies DDIM; v2 cites DDM but comments out the old
formula in its public root.tex (lines348-361), without adding an explicit DDM
transition. Constant drift is the cited DDM paper's reference setting, not a
recovered DiffMap author hyperparameter. Do not silently mix the two versions.
Times are scalars or a vector of one value per batch element, never spatial
maps. Unknown-domain masking, latent normalization and network losses belong
to the caller and are deliberately absent from these transition equations.
"""
import torch


def _same_state(reference, **states):
    if not isinstance(reference, torch.Tensor) or not reference.is_floating_point():
        raise TypeError('The reference state must be a floating point tensor')
    if reference.ndim < 2 or reference.shape[0] == 0:
        raise ValueError('Expected a nonempty batched state with at least 2 dimensions')
    if not torch.isfinite(reference).all():
        raise ValueError('State values must be finite')
    for name, value in states.items():
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise TypeError(f'{name} must be a floating point tensor')
        if value.shape != reference.shape:
            raise ValueError(f'{name} shape must exactly match the state')
        if value.device != reference.device or value.dtype != reference.dtype:
            raise ValueError(f'{name} must have the state device and dtype')
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} values must be finite')


def _time(value, reference, name):
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if result.ndim == 0:
        result = result.expand(reference.shape[0])
    elif result.ndim != 1 or len(result) != reference.shape[0]:
        raise ValueError(f'{name} must be scalar or length batch_size')
    if not torch.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return result.reshape(reference.shape[0], *([1] * (reference.ndim - 1)))


def q(clean, t, epsilon):
    """Sample Eq. (8) for h=-clean; t in [0,1], epsilon ~ N(0,I)."""
    _same_state(clean, epsilon=epsilon)
    time = _time(t, clean, 't')
    if ((time < 0) | (time > 1)).any():
        raise ValueError('Forward time t must lie in [0,1]')
    return (1 - time) * clean + time.sqrt() * epsilon


def reverse_moments(z, clean, epsilon, t, s):
    """Mean and broadcastable variance of the step from t to t-s (Eq. 12).

    A pair of learned predictions need not satisfy the forward equation exactly;
    both predictions still enter this transition. Do not replace epsilon with
    the algebraically implied residual without documenting a changed sampler.
    """
    _same_state(z, clean=clean, epsilon=epsilon)
    time, step = _time(t, z, 't'), _time(s, z, 's')
    if ((time <= 0) | (time > 1)).any():
        raise ValueError('Reverse time t must lie in (0,1]')
    if ((step < 0) | (step > time)).any():
        raise ValueError('Reverse step size s must satisfy 0 <= s <= t')
    mean = z + step * clean - step / time.sqrt() * epsilon
    variance = step * (time - step) / time
    return mean, variance


def reverse(z, clean, epsilon, t, s, noise):
    """DDM reverse sample; noise is a fresh independent N(0,I) innovation.

    At s=t the innovation variance is exactly zero. The final result equals
    clean only if z and the two predictions obey the forward identity; the
    implementation does not forcibly replace the last state with clean.
    """
    _same_state(z, noise=noise)
    mean, variance = reverse_moments(z, clean, epsilon, t, s)
    return mean + variance.sqrt() * noise


q_sample = q
reverse_step = reverse

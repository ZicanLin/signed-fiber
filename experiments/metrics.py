import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def quality(reference: np.ndarray, target: np.ndarray) -> tuple[float, float, float, int, bool]:
    """PSNR, SSIM, mean and largest channel error, and exact RGB equality."""
    difference = np.abs(reference.astype(np.int16) - target.astype(np.int16))
    return (
        float(peak_signal_noise_ratio(reference, target, data_range=255)),
        float(structural_similarity(reference, target, channel_axis=2, data_range=255)),
        float(difference.mean()),
        int(difference.max()),
        bool(np.array_equal(reference, target)),
    )

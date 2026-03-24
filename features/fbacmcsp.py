import numpy as np
from mne.filter import filter_data
from features.acmcsp import ACMCSPFeatureExtractor


class FBACMCSP:
    """
    Filter-Bank Adaptive Multi-Class Common Spatial Pattern (FB-ACMCSP).

    Decomposes EEG into multiple overlapping frequency sub-bands, then
    applies ACMCSP independently on each band. Features from all bands
    are concatenated before classification.

    Filter bank covers the mu and beta rhythms (8-30 Hz) with 9
    overlapping bands of 4 Hz bandwidth and 2 Hz step.

    Parameters
    ----------
    sfreq : float
        Sampling frequency of EEG signals (default: 250 Hz).
    n_components : int
        Number of CSP components per band (default: 6).
    alpha : float
        ACMCSP adaptation parameter (default: 0.5).
    """

    def __init__(self, sfreq=250, n_components=6, alpha=0.5):
        self.sfreq = sfreq
        self.n_components = n_components
        self.alpha = alpha

        # 9 overlapping sub-bands covering 8-30 Hz
        self.bands = [
            (8,  12),
            (10, 14),
            (12, 16),
            (14, 18),
            (16, 20),
            (18, 22),
            (20, 24),
            (22, 26),
            (24, 30)
        ]

        self.models = [
            ACMCSPFeatureExtractor(
                n_components=self.n_components,
                alpha=self.alpha
            )
            for _ in self.bands
        ]

    def _filter_trials(self, X, l_freq, h_freq):
        """
        Apply band-pass filter to all trials.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)
        l_freq, h_freq : float
            Band-pass cutoff frequencies in Hz.

        Returns
        -------
        X_band : np.ndarray, same shape as X
        """
        return np.array([
            filter_data(
                trial,
                sfreq=self.sfreq,
                l_freq=l_freq,
                h_freq=h_freq,
                verbose=False
            )
            for trial in X
        ])

    def fit_population(self, X_population):
        """
        Pass population covariance to all band-level ACMCSP models.

        Must be called BEFORE fit_transform() in LOSO evaluation.
        Each band-specific model receives the same population data
        (filtered per band) to compute its population covariance.

        Parameters
        ----------
        X_population : np.ndarray, shape (n_trials_total, n_channels, n_times)
            Raw (unfiltered) EEG from all training subjects concatenated.
        """
        for (l, h), model in zip(self.bands, self.models):
            X_pop_band = self._filter_trials(X_population, l, h)
            model.fit_population(X_pop_band)

    def fit_transform(self, X, y):
        """
        Fit all band-level ACMCSP models and extract concatenated features.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)
        y : np.ndarray, shape (n_trials,)

        Returns
        -------
        features : np.ndarray, shape (n_trials, n_bands * n_components)
        """
        features = []
        for (l, h), model in zip(self.bands, self.models):
            X_band = self._filter_trials(X, l, h)
            F = model.fit_transform(X_band, y)
            features.append(F)
        return np.concatenate(features, axis=1)

    def transform(self, X):
        """
        Apply fitted band-level ACMCSP models to extract features.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)

        Returns
        -------
        features : np.ndarray, shape (n_trials, n_bands * n_components)
        """
        features = []
        for (l, h), model in zip(self.bands, self.models):
            X_band = self._filter_trials(X, l, h)
            F = model.transform(X_band)
            features.append(F)
        return np.concatenate(features, axis=1)
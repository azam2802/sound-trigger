import librosa
import numpy as np
from scipy import signal


class AudioDetector:
    def __init__(self, reference_file, threshold=0.7):
        self.reference_file = reference_file
        self.threshold = threshold
        self.ref_y, self.sr = librosa.load(reference_file, sr=None)

        self.ref_y = self._high_pass_filter(self.ref_y, self.sr)
        self.ref_y = librosa.util.normalize(self.ref_y)

        self.duration = librosa.get_duration(y=self.ref_y, sr=self.sr)
        self.ref_features = self._extract_features(self.ref_y, self.sr)

        print(f"Reference loaded: {self.duration:.2f} seconds")

    def _high_pass_filter(self, y, sr, cutoff=1500):
        sos = signal.butter(10, cutoff, "hp", fs=sr, output="sos")
        filtered = signal.sosfilt(sos, y)
        return filtered

    def _extract_features(self, y, sr):
        n_mfcc = 13
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (
            np.std(mfcc, axis=1, keepdims=True) + 1e-9
        )
        return mfcc

    def compare(self, input_y, input_sr):
        if np.max(np.abs(input_y)) < 0.01:
            return 0.0

        if len(input_y) < len(self.ref_y) * 0.9:
            return 0.0

        if input_sr != self.sr:
            input_y = librosa.resample(input_y, orig_sr=input_sr, target_sr=self.sr)

        input_y = self._high_pass_filter(input_y, self.sr)
        input_y = librosa.util.normalize(input_y)

        target_len = len(self.ref_y)
        if len(input_y) != target_len:
            input_y = librosa.util.fix_length(input_y, size=target_len)

        input_features = self._extract_features(input_y, self.sr)

        D, wp = librosa.sequence.dtw(
            self.ref_features, input_features, metric="correlation"
        )

        dist = D[-1, -1] / len(wp)
        similarity = max(0, 1 - dist)

        return similarity

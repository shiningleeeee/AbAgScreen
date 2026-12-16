"""Frozen-feature few-shot probes for AbAgScreen Stage 1 (`paired_igbert_esm2_v3`, 9,216-d).

Lightweight pure NumPy/SciPy/scikit-learn implementations (no PyTorch required at load time) so
exported `.pkl` probes load cleanly in both GPU and CPU environments via `predict_v3.py --custom_probe_pkl`.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Exact 4,608-d CDR-weighted slice inside the 9,216-d `paired_igbert_esm2_v3` feature vector:
#   [0:1280]    esm_vh_mean     [1280:2560] esm_vl_mean
#   [2560:3840] esm_vh_cdr      [3840:5120] esm_vl_cdr
#   [5120:6144] igb_vh_mean     [6144:7168] igb_vl_mean
#   [7168:8192] igb_vh_cdr      [8192:9216] igb_vl_cdr
CDR_SLICE_V3 = np.r_[2560:5120, 7168:9216]
EXPECTED_V3_DIM = 9216


class SoftStandardScaler(BaseEstimator, TransformerMixin):
    """Variance-floored feature standardization: `(x - mu) / sqrt(var + tau * median(var))`.

    Prevents near-constant framework dimensions from blowing up under `1/std` when `d >> N`.
    """

    def __init__(self, tau: float = 0.25):
        self.tau = float(tau)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        self.mu_ = X.mean(axis=0, keepdims=True)
        var = X.var(axis=0, keepdims=True)
        med_v = float(np.median(var)) + 1e-8
        self.scale_ = np.sqrt(var + self.tau * med_v).astype(np.float32)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mu_) / self.scale_


class SafeLSEProto(BaseEstimator, ClassifierMixin):
    """Centered smooth multi-epitope cosine prototype with safe leave-one-out calibration.

    Computes `temp * logsumexp(cos(x, X_pos) / temp)` (optionally subtracting
    `neg_weight * temp * logsumexp(cos(x, X_neg) / temp)`) in train-centered L2-normalized space.
    Handles disjoint multi-epitope clusters without collapsing positives into a single global mean,
    and falls back safely when `n_pos < 2` or `n_neg < 2`.
    """

    def __init__(self, temp: float = 0.10, neg_weight: float = 0.0):
        self.temp = float(temp)
        self.neg_weight = float(neg_weight)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)
        self.mu_ = X.mean(axis=0, keepdims=True)
        Xc = X - self.mu_
        Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
        self.pos_ = Xn[y == 1]
        self.neg_ = Xn[y == 0]
        n_pos, n_neg = len(self.pos_), len(self.neg_)

        if n_pos >= 2 and (self.neg_weight <= 0.0 or n_neg >= 2):
            sp_tr = (Xn @ self.pos_.T).astype(np.float64)
            for k, pi in enumerate(np.where(y == 1)[0]):
                sp_tr[pi, k] = -np.inf
            lp = self.temp * (logsumexp(sp_tr / self.temp, axis=1) - np.log(n_pos - 1))
            if self.neg_weight > 0.0:
                sn_tr = (Xn @ self.neg_.T).astype(np.float64)
                for k, ni in enumerate(np.where(y == 0)[0]):
                    sn_tr[ni, k] = -np.inf
                ln = self.temp * (logsumexp(sn_tr / self.temp, axis=1) - np.log(n_neg - 1))
                raw_tr = lp - self.neg_weight * ln
            else:
                raw_tr = lp
            finite = raw_tr[np.isfinite(raw_tr)]
            self.tr_mu_ = float(np.mean(finite)) if len(finite) else 0.0
            self.tr_sd_ = float(np.std(finite)) + 1e-6 if len(finite) else 0.15
        else:
            self.tr_mu_ = 0.0
            self.tr_sd_ = 0.15
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)
        Xc = X - self.mu_
        Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
        if len(self.pos_) == 0:
            return np.zeros(len(X), dtype=np.float64)
        sp = (Xn @ self.pos_.T).astype(np.float64)
        lp = self.temp * (logsumexp(sp / self.temp, axis=1) - np.log(len(self.pos_)))
        if self.neg_weight > 0.0 and len(self.neg_) > 0:
            sn = (Xn @ self.neg_.T).astype(np.float64)
            ln = self.temp * (logsumexp(sn / self.temp, axis=1) - np.log(len(self.neg_)))
            raw = lp - self.neg_weight * ln
        else:
            raw = lp
        return (raw - self.tr_mu_) / self.tr_sd_

    def predict_proba(self, X):
        z = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-np.clip(z * 1.5, -30.0, 30.0)))
        return np.column_stack([1.0 - p, p])


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


class AdaptiveDualProtoProbe(BaseEstimator, ClassifierMixin):
    """Sample-size-adaptive dual-view linear + multi-epitope prototype probe on raw 9,216-d v3 features.

    Combines two complementary arms via smooth Bayesian sample-size shrinkage `w_disc = n_pos / (n_pos + k0)`
    in log-odds (logit) space (zero inner-CV winner-take-all variance):
      - Discriminative arm (`w_disc`): `0.45 * SoftLR(Full-9216) + 0.55 * SoftLR(CDR-4608)`
      - Generative multi-epitope arm (`1 - w_disc`): `0.65 * SafeLSEProto(CDR-4608, neg=0.0)`
        `+ 0.35 * SafeLSEProto(CDR-4608, neg=0.7)`
    """

    def __init__(
        self,
        k0: float = 20.0,
        C: float = 0.005,
        tau: float = 0.25,
        temp: float = 0.10,
        contrast_neg_weight: float = 0.7,
        random_state: int = 42,
    ):
        self.k0 = float(k0)
        self.C = float(C)
        self.tau = float(tau)
        self.temp = float(temp)
        self.contrast_neg_weight = float(contrast_neg_weight)
        self.random_state = int(random_state)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != EXPECTED_V3_DIM:
            raise ValueError(
                f"AdaptiveDualProtoProbe expects raw {EXPECTED_V3_DIM}-d paired_igbert_esm2_v3 features, "
                f"got shape {X.shape}."
            )
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)
        n_pos = int((y == 1).sum())
        self.n_pos_ = n_pos
        self.w_disc_ = float(n_pos) / float(n_pos + self.k0)
        w_gen = 1.0 - self.w_disc_

        X_cdr = X[:, CDR_SLICE_V3]

        self.full_lr_ = make_pipeline(
            SoftStandardScaler(tau=self.tau),
            LogisticRegression(
                C=self.C, class_weight="balanced", max_iter=1000, tol=1e-3, random_state=self.random_state
            ),
        ).fit(X, y)
        self.cdr_lr_ = make_pipeline(
            SoftStandardScaler(tau=self.tau),
            LogisticRegression(
                C=self.C, class_weight="balanced", max_iter=1000, tol=1e-3, random_state=self.random_state
            ),
        ).fit(X_cdr, y)
        self.pos_proto_ = SafeLSEProto(temp=self.temp, neg_weight=0.0).fit(X_cdr, y)
        self.con_proto_ = SafeLSEProto(temp=self.temp, neg_weight=self.contrast_neg_weight).fit(X_cdr, y)

        self.weights_ = (
            self.w_disc_ * 0.45,
            self.w_disc_ * 0.55,
            w_gen * 0.65,
            w_gen * 0.35,
        )
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != EXPECTED_V3_DIM:
            raise ValueError(
                f"AdaptiveDualProtoProbe expects {EXPECTED_V3_DIM}-d features, got {X.shape[1]}."
            )
        X_cdr = X[:, CDR_SLICE_V3]
        probs = (
            self.full_lr_.predict_proba(X)[:, 1],
            self.cdr_lr_.predict_proba(X_cdr)[:, 1],
            self.pos_proto_.predict_proba(X_cdr)[:, 1],
            self.con_proto_.predict_proba(X_cdr)[:, 1],
        )
        tot = np.zeros(len(X), dtype=np.float64)
        for w, p in zip(self.weights_, probs):
            tot += float(w) * _safe_logit(p)
        out = 1.0 / (1.0 + np.exp(-np.clip(tot, -30.0, 30.0)))
        return np.column_stack([1.0 - out, out])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

"""The BayeSN SN Ia SED model as an sncosmo Source.

Vendored from ``bayesncosmo`` (``BAYESNSource`` only), by Stephen Thorp, under the MIT License:

    MIT License

    Copyright (c) 2024 Stephen Thorp

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Changes from the original: the unused ``bayesn``/``matplotlib`` imports and the
``NumPyroBAYESNSource`` class are dropped, PyYAML replaces ruamel.yaml, and the model YAML's
global parameters are exposed as ``global_params``. The SED computation is unchanged.
"""

import os

import numpy as np
import sncosmo
import yaml
from astropy.config import get_cache_dir
from scipy.linalg import solve_banded, solve_triangular
from scipy.stats import norm
from sncosmo import Source
from sncosmo.utils import download_file

_PUBLIC_MODELS = ("M20", "T21", "W22", "W22x")
# Scalar entries of a BayeSN YAML, besides the spline knots and matrices.
_GLOBAL_KEYS = ("M0", "SIGMA0", "RV", "TAUA", "MUR", "SIGMAR")


class BAYESNSource(Source):
    """
    The BayeSN Type Ia supernova spectral time series model.

    Standalone sncosmo implementation.

    The free parameters of the model are ``amplitude`` and ``theta``.
    The ``amplitude`` is a multiplicative scaling of the SED. Setting
    ``amplitude = 10**(-0.4*mu)`` where ``mu`` is a distance modulus
    will reproduce the BayeSN model.

    The valid ranges are the model's knots: ``minwave``/``maxwave`` are the first/last
    ``L_KNOTS`` and ``minphase``/``maxphase`` the first/last ``TAU_KNOTS``.

    Parameters
    ----------
    model_name : str
        Name/path of a YAML file defining a model.
        For the default options, it will attempt to download
        a YAML file from github.com/bayesn/bayesn-model-files.
        Options: ``'M20'``, ``'T21'``, ``'W22'``, ``'W22x'``.
        Default: ``'T21'``.
    use_epsilon : bool, optional
        If ``True``, includes a random realization from BayeSN's
        residual scatter model upon initialization. Default: ``False``.
    fit_epsilon : bool, optional
        If ``True``, includes epsilon as fittable named
        parameters (``'e_1_1', 'e_2_1', ...``). Default: ``False``.
    """

    def __init__(self, model_name="T21", use_epsilon=False, fit_epsilon=False, name=None, version=None):
        self.name = name
        self.version = version

        self._param_names = ["amplitude", "theta"]
        self.param_names_latex = ["10^{-0.4(\\mu + \\delta M}", "\\theta_1"]

        # use/cache version of public models
        if model_name in _PUBLIC_MODELS:
            model_path = os.path.join(get_cache_dir(), "sncosmo", "models", "bayesn")
            if not os.path.exists(model_path):
                os.makedirs(model_path)
            model_path = os.path.join(model_path, model_name + ".YAML")
            # attempt to download the model file
            if not os.path.exists(model_path):
                url = (
                    "https://github.com/bayesn/bayesn-model-files/"
                    + "raw/refs/heads/main/"
                    + "BAYESN.{}/BAYESN.YAML".format(model_name)
                )
                download_file(url, model_path)
        # otherwise try to find the model locally
        else:
            if os.path.exists(model_name):
                model_path = model_name
            else:
                raise ValueError(str(model_name) + " not recognised as a valid BayeSN model name or path!")

        # load the YAML
        with open(model_path, "r") as f:
            _model_dict = yaml.safe_load(f)
        self._phase = np.array(_model_dict["TAU_KNOTS"])
        self._wave = np.array(_model_dict["L_KNOTS"])
        self._L_Sigma = np.array(_model_dict["L_SIGMA_EPSILON"])
        self._W0 = np.array(_model_dict["W0"])
        self._W1 = np.array(_model_dict["W1"])
        self._M0 = _model_dict["M0"]
        self._S0 = sncosmo.Model(source="hsiao")
        self.global_params = {k: float(_model_dict[k]) for k in _GLOBAL_KEYS if k in _model_dict}

        if fit_epsilon is True:
            self._param_names += [
                "e_{}_{}".format(i + 1, j) for i in range(len(self._wave) - 2) for j in range(len(self._phase))
            ]
            self.param_names_latex += [
                "\\epsilon_{{{},{}}}".format(i + 1, j)
                for i in range(len(self._wave) - 2)
                for j in range(len(self._phase))
            ]
            # default parameters
            self._parameters = np.array([1.0, 0.0] + [0.0] * len(self._L_Sigma))
            self._epsilon_free = True
        else:
            # default parameters
            self._parameters = np.array([1.0, 0.0])
            self._epsilon_free = False

        # set epsilon
        if use_epsilon:
            self._epsilon_nz = self._sample_epsilon(flat=True)
        else:
            self._epsilon_nz = np.zeros(len(self._L_Sigma))

        # construct K^{-1}D matrices for getting spline 2nd derivatives
        self._invKD_phase = self._construct_invKD(self._phase)
        self._invKD_wave = self._construct_invKD(self._wave)

    # resdiual scatter vector (non-zero elements of epsilon)
    @property
    def _epsilon_nz(self):
        if self._epsilon_free:
            return self._parameters[2:]
        else:
            return self._e

    @_epsilon_nz.setter
    def _epsilon_nz(self, e):
        if self._epsilon_free:
            self._parameters[2:] = e
        else:
            self._e = e

    # resdiual scatter matrix (including zero-elements)
    @property
    def _epsilon(self):
        if np.all(self._epsilon_nz == 0.0):
            return 0.0
        else:
            e = np.zeros(self._W0.shape)
            e[1:-1] = self._epsilon_nz.reshape(e[1:-1].shape, order="F")
            return e

    @_epsilon.setter
    def _epsilon(self, e):
        self._epsilon_nz = e[1:-1].flatten(order="F")

    def _construct_invKD(self, x):
        """
        Constructs a matrix from spline knot locations to enable
        computation of second derivatives.

        Parameters
        ----------
        x : numpy.array
            Spline knot locations.

        Returns
        -------
        invKD : numpy.array
            Matrix for computing 2nd derivatives.
        """
        N = len(x)
        K = np.zeros((3, N - 2))
        D = np.zeros((N - 2, N))
        for i in range(N - 2):
            K[1, i] = (x[i + 2] - x[i]) / 3.0
            if i < N - 3:
                K[0, i + 1] = K[2, i] = (x[i + 2] - x[i + 1]) / 6.0
            D[i, i] = 1.0 / (x[i + 1] - x[i])
            D[i, i + 1] = -1.0 / (x[i + 1] - x[i]) - 1.0 / (x[i + 2] - x[i + 1])
            D[i, i + 2] = 1.0 / (x[i + 2] - x[i + 1])
        invKD = np.zeros((N, N))
        invKD[1:-1] = solve_banded((1, 1), K, D, overwrite_ab=True, overwrite_b=True)
        return invKD

    def _construct_J(self, x, x_knots, invKD):
        """
        Constructs a matrix that interpolates a set of spline knots.

        Parameters
        ----------
        x : numpy.array
            Desired interpolation points.
        x_knots : numpy.array
            Spline knot locations.
        invKD : numpy.array
            K^{-1}D matrix.

        Returns
        -------
        J : numpy.array
            Spline coefficient matrix.
        """
        x = np.atleast_1d(x)
        p = np.arange(len(x))  # indices
        q = np.zeros(len(x), dtype=int)  # knot indices
        d = np.zeros(len(x))
        l = x < x_knots[0]  # mask for left-side extrapolation  # noqa: E741
        r = x >= x_knots[-1]  # mask for right-side extrapolation
        m = (~l) * (~r)  # mask for interpolation
        q[r] = -2
        q[m] = np.searchsorted(x_knots, x[m], side="right") - 1
        h = x_knots[q + 1] - x_knots[q]
        a = (x_knots[q + 1] - x) / h
        b = 1.0 - a
        c = h * h / 6.0
        d[m] = (b[m] ** 3 - b[m]) * c[m]
        c[m] = (a[m] ** 3 - a[m]) * c[m]
        c[l] = -b[l] * c[l]
        c[r] = -a[r] * c[r]
        J = c[:, None] * invKD[q] + d[:, None] * invKD[q + 1]
        J[p, q] = J[p, q] + a
        J[p, q + 1] = J[p, q + 1] + b
        return J

    def _flux(self, phase, wave):
        """
        Model flux.

        Parameters
        ----------
        phase : float or numpy.array
            Rest-frame phase in days.
        wave : float or numpy.array
            Rest-frame wavelength in Å.

        Returns
        -------
        flux : numpy.array
            SED evaluated at ``phase`` and ``wave``.
        """
        J_wave = self._construct_J(wave, self._wave, self._invKD_wave)
        J_phase = self._construct_J(phase, self._phase, self._invKD_phase)
        W = self._W0 + self._parameters[1] * self._W1 + self._epsilon
        W = (J_wave @ W @ J_phase.T).T

        S = self._S0._flux(phase, wave) * 10 ** (-0.4 * W)

        scale = self._parameters[0] * 10 ** (-0.4 * self._M0)
        return S * scale

    def _ln_prior_theta(self):
        """
        Returns the prior probability of the current ``'theta'``.

        Returns
        -------
        lnp : float
            Natural logarithm of prior probability.
        """
        return -0.5 * np.log(2.0 * np.pi) - 0.5 * (self._parameters[1]) ** 2

    def _ln_prior_epsilon(self):
        """
        Returns the prior probability of the current epsilon.

        Returns
        -------
        lnp : float
            Natural logarithm of prior probability.
        """
        twopin = len(self._L_Sigma) * np.log(2.0 * np.pi)
        logdet = 2.0 * np.sum(np.log(np.diagonal(self._L_Sigma)))
        invLe = solve_triangular(self._L_Sigma, self._epsilon_nz, lower=True)
        return -0.5 * (twopin + logdet + np.dot(invLe, invLe))

    def _ptform_theta(self, u):
        """
        Transforms a uniform random variable to theta.
        For use with nested samplers.

        Parameters
        ----------
        u : float or numpy.array
            Uniform random variable.

        Returns
        -------
        theta : float or numpy.array
            Transform of ``u``.
        """
        return norm.ppf(u)

    def _ptform_epsilon(self, u, flat=False):
        """
        Transform uniform random variables to epsilon.
        For use with nested samplers.

        Parameters
        ----------
        u : numpy.array
            Uniform random vector of length ``len(self._L_Sigma)``.
        flat : bool, optional
            If ``True``, returns a flattened vector containing only the
            non-zero elements of epsilon. If ``False``, returns the full
            epsilon matrix. Default: ``False``.

        Returns
        -------
        epsilon : numpy.array
            Transform of ``u``.
        """
        nu = norm.ppf(u)
        if flat is True:
            return self._L_Sigma @ nu
        else:
            epsilon = np.zeros(self._W0.shape)
            epsilon[1:-1] = (self._L_Sigma @ nu).reshape(epsilon[1:-1].shape, order="F")
            return epsilon

    def _sample_epsilon(self, flat=False):
        """
        Samples a residual scatter realisation.

        Parameters
        ----------
        flat : bool, optional
            If ``True``, returns a flattened vector containing only the
            non-zero elements of epsilon. If ``False``, returns the full
            epsilon matrix. Default: ``False``.

        Returns
        -------
        epsilon : numpy.array
            Residual scatter realisation.
        """
        nu = np.random.normal(0, 1, len(self._L_Sigma))
        if flat is True:
            return self._L_Sigma @ nu
        else:
            epsilon = np.zeros(self._W0.shape)
            epsilon[1:-1] = (self._L_Sigma @ nu).reshape(epsilon[1:-1].shape, order="F")
            return epsilon

    def _update_epsilon(self):
        """
        Updates the stored residual scatter realisation.
        """
        self._epsilon_nz = self._sample_epsilon(flat=True)

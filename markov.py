"""
Core functions for the Markov chain model.

Convention used throughout: P is row-stochastic, P[i, j] = P(tomorrow = j | today = i).
A probability distribution is a row vector pi, and one step forward is pi @ P.
"""

import numpy as np

STATES_3 = ["Down", "Flat", "Up"]
STATES_5 = ["Strong Down", "Down", "Flat", "Up", "Strong Up"]


def daily_returns(prices):
    """Simple daily return r_t = p_t / p_{t-1} - 1. First day is dropped."""
    prices = np.asarray(prices, dtype=float)
    return prices[1:] / prices[:-1] - 1


def to_states(returns, thresholds):
    """
    Map each return to a state index using sorted cut points.
    thresholds=[-0.005, 0.005]               -> 0 Down, 1 Flat, 2 Up
    thresholds=[-0.02, -0.005, 0.005, 0.02]  -> 5 states
    A return exactly on a cut point goes to the upper state,
    so with 3 states: Down r < -0.5%, Flat -0.5% <= r < 0.5%, Up r >= 0.5%.
    """
    return np.searchsorted(thresholds, returns, side="right")


def count_transitions(states, n_states):
    C = np.zeros((n_states, n_states), dtype=int)
    for a, b in zip(states[:-1], states[1:]):
        C[a, b] += 1
    return C


def transition_matrix(states, n_states):
    C = count_transitions(states, n_states)
    row_sums = C.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        raise ValueError("a state never appears in the training data, P is undefined")
    return C / row_sums, C


def diagonalize(P):
    """
    Return eigenvalues (as a 1-D array), Q and Q^-1 such that P = Q D Q^-1.
    Columns of Q are right eigenvectors. Eigenvalues are sorted by modulus,
    so eigvals[0] is the dominant one (should be 1 for a stochastic matrix).
    """
    eigvals, Q = np.linalg.eig(P)
    order = np.argsort(-np.abs(eigvals))
    eigvals, Q = eigvals[order], Q[:, order]

    # P is only diagonalizable if the eigenvectors are independent
    if np.linalg.matrix_rank(Q) < P.shape[0]:
        raise np.linalg.LinAlgError("P is not diagonalizable")

    return eigvals, Q, np.linalg.inv(Q)


def matrix_power_diag(eigvals, Q, Q_inv, n):
    """P^n = Q D^n Q^-1. The result is real up to rounding, so the imaginary part is dropped."""
    Pn = Q @ np.diag(eigvals ** n) @ Q_inv
    if np.max(np.abs(Pn.imag)) > 1e-10:
        raise ValueError("P^n has a non-negligible imaginary part")
    return Pn.real


def steady_state(P):
    """
    Stationary distribution pi with pi P = pi, i.e. the eigenvector of P^T
    for eigenvalue 1, scaled so its entries add up to 1.
    """
    eigvals, vecs = np.linalg.eig(P.T)
    k = np.argmin(np.abs(eigvals - 1))
    pi = np.real(vecs[:, k])
    return pi / pi.sum()


def steps_to_converge(eigvals, tol=1e-3):
    """
    Number of steps until |lambda_2|^n drops below tol.
    This is roughly how long the chain 'remembers' today's state.
    """
    lam2 = np.abs(eigvals[1])
    if lam2 == 0:
        return 1
    return int(np.ceil(np.log(tol) / np.log(lam2)))


def predict(prob_rows, tie_order):
    """
    Most likely state for each row of probabilities.
    Ties (equal up to rounding) go to the state that comes first in tie_order,
    which the experiment sets to the training states sorted by frequency.
    Without this, np.argmax would always pick the lowest index on a tie.
    """
    prob_rows = np.atleast_2d(prob_rows)
    best = prob_rows.max(axis=1, keepdims=True)
    is_max = np.isclose(prob_rows, best, rtol=0, atol=1e-12)
    rank = np.empty(len(tie_order), dtype=int)
    rank[list(tie_order)] = np.arange(len(tie_order))
    masked = np.where(is_max, rank, len(tie_order))
    return np.argmin(masked, axis=1)

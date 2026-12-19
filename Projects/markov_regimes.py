#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
markov_regimes.py  --  Regimes de mercado (Bull / Bear) com Cadeia de Markov + HMM
===================================================================================

Pipeline
--------
 Parte 1  Cadeia de Markov simples (estado OBSERVÁVEL: bull/bear por tendência)
          - matriz de transição P estimada por contagem
          - teste da propriedade de Markov (ordem 1 vs ordem 2, razão de verossimilhança)
          - Chapman-Kolmogorov: P^k  -> distribuição do estado daqui a k dias
          - distribuição estacionária e duração esperada de cada regime
 Parte 2  Hidden Markov Model (estado LATENTE) com emissões gaussianas
          - cada estado tem sua própria curva normal de retornos N(mu_k, sigma_k^2)
          - Baum-Welch (EM) implementado em numpy (sem hmmlearn), forward/backward, Viterbi
          - probabilidade FILTRADA (sem olhar o futuro) -> previsão do estado do dia seguinte
 Parte 3  Camada de volatilidade e dimensionamento
          - GARCH(1,1) (MLE via scipy)
          - Kelly fracionado usando a média/variância previstas (mistura do HMM e/ou GARCH)
          - Backtest walk-forward (refit periódico, sem look-ahead)
          - (Heston: ponto de extensão, veja o fim do arquivo)
 Parte 4  Desempenho histórico de cada ativo em cada regime

Uso
---
  pip install numpy pandas scipy matplotlib yfinance
  python markov_regimes.py                         # baixa dados via yfinance
  python markov_regimes.py --synthetic --plot      # dados simulados (offline) + gráficos
  python markov_regimes.py --market ^BVSP --assets ^BVSP ^GSPC GLD TLT BTC-USD --start 2012-01-01

Aviso: material educacional. Não é recomendação de investimento. O backtest ignora custos,
impostos e slippage; Kelly é muito sensível a erros na estimativa da média.
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2, norm

warnings.filterwarnings("ignore", category=RuntimeWarning)

TRADING_DAYS = 252
BEAR, BULL = 0, 1
STATE_NAMES = {BEAR: "Bear", BULL: "Bull"}


# =====================================================================================
# Dados
# =====================================================================================
def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame | None:
    """Baixa preços ajustados via yfinance. Retorna None se algo falhar."""
    try:
        import yfinance as yf

        df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame(tickers[0])
        df = df[tickers].dropna(how="all").ffill(limit=3).dropna()
        if df.empty:
            raise ValueError("DataFrame vazio")
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"[aviso] não consegui baixar dados ({exc}).")
        return None


def synthetic_prices(n: int = 3500, seed: int = 7) -> pd.DataFrame:
    """Simula um mercado com 2 regimes ocultos e 4 ativos com comportamento diferente em cada um."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.94, 0.06],   # Bear -> Bear/Bull
                  [0.015, 0.985]])  # Bull -> Bear/Bull
    state = np.zeros(n, dtype=int)
    state[0] = BULL
    for t in range(1, n):
        state[t] = rng.choice(2, p=A[state[t - 1]])

    # (mu diário, sigma diário, correlação com o fator de mercado) por regime
    spec = {
        "MERCADO": {BEAR: (-0.0010, 0.022, 1.0), BULL: (0.0007, 0.007, 1.0)},
        "OURO":    {BEAR: (0.0006, 0.010, -0.2), BULL: (0.0002, 0.008, 0.1)},
        "TITULOS": {BEAR: (0.0004, 0.005, -0.4), BULL: (0.0001, 0.004, 0.0)},
        "CRIPTO":  {BEAR: (-0.0030, 0.050, 0.6), BULL: (0.0020, 0.030, 0.5)},
    }
    z = rng.standard_normal(n)  # fator comum
    data = {}
    for name, s in spec.items():
        mu = np.array([s[k][0] for k in state])
        sg = np.array([s[k][1] for k in state])
        rho = np.array([s[k][2] for k in state])
        eps = rng.standard_normal(n)
        data[name] = mu + sg * (rho * z + np.sqrt(1 - rho ** 2) * eps)
    rets = pd.DataFrame(data, index=pd.bdate_range("2012-01-02", periods=n))
    return 100 * np.exp(rets.cumsum())


# =====================================================================================
# PARTE 1 -- Cadeia de Markov simples (estados observáveis)
# =====================================================================================
def label_regimes_trend(returns: pd.Series, window: int = 63) -> pd.Series:
    """Regra observável: Bull se o retorno acumulado dos últimos `window` pregões > 0, senão Bear.
    Atenção: janelas sobrepostas tornam os rótulos MUITO persistentes (viés a favor de P_ii alto)."""
    trend = returns.rolling(window).sum()
    states = (trend > 0).astype(int)  # 1 = BULL, 0 = BEAR
    return states[trend.notna()]


def estimate_transition_matrix(states: np.ndarray, n_states: int = 2, laplace: float = 0.0) -> np.ndarray:
    """P[i, j] = P(X_{t+1}=j | X_t=i), por máxima verossimilhança (contagem)."""
    s = np.asarray(states, dtype=int)
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (s[:-1], s[1:]), 1)
    counts += laplace
    return counts / counts.sum(axis=1, keepdims=True)


def markov_property_test(states: np.ndarray, n_states: int = 2) -> tuple[float, float]:
    """Testa H0: P(X_{t+1} | X_t, X_{t-1}) = P(X_{t+1} | X_t)  (propriedade de Markov de 1ª ordem).
    Estatística G = 2 * sum n_ijk * ln( p(k|i,j) / p(k|j) ) ~ chi2 com S*(S-1)^2 gl."""
    s = np.asarray(states, dtype=int)
    n3 = np.zeros((n_states,) * 3)
    np.add.at(n3, (s[:-2], s[1:-1], s[2:]), 1)
    n_ij = n3.sum(axis=2, keepdims=True)
    n_jk = n3.sum(axis=0, keepdims=True)
    n_j = n3.sum(axis=(0, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p2 = n3 / n_ij
        p1 = n_jk / n_j
        terms = np.where(n3 > 0, n3 * np.log(p2 / p1), 0.0)
    g = 2.0 * terms.sum()
    df = n_states * (n_states - 1) ** 2
    return float(g), float(chi2.sf(g, df))


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """pi tal que pi P = pi (autovetor à esquerda associado ao autovalor 1)."""
    vals, vecs = np.linalg.eig(P.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    return v / v.sum()


def expected_duration(P: np.ndarray) -> np.ndarray:
    """Duração esperada (dias) de cada regime: 1 / (1 - P_ii)  (tempo de permanência é geométrico)."""
    return 1.0 / (1.0 - np.diag(P))


def k_step_forecast(P: np.ndarray, current_state: int, k: int) -> np.ndarray:
    """Chapman-Kolmogorov: distribuição do estado em t+k dado o estado atual = e_i P^k."""
    return np.linalg.matrix_power(P, k)[current_state]


def run_markov_chain(returns: pd.Series, window: int) -> tuple[np.ndarray, pd.Series]:
    print("\n" + "=" * 78)
    print("PARTE 1 -- CADEIA DE MARKOV SIMPLES (Bull/Bear observável)")
    print("=" * 78)
    states = label_regimes_trend(returns, window)
    s = states.values
    P = estimate_transition_matrix(s)
    print(f"Regra: Bull se retorno acumulado dos últimos {window} pregões > 0.  N = {len(s)} dias")
    print("\nMatriz de transição P  (linha = hoje, coluna = amanhã)")
    print(pd.DataFrame(P, index=["Bear", "Bull"], columns=["Bear", "Bull"]).round(4).to_string())

    g, pval = markov_property_test(s)
    verdict = "NÃO rejeita" if pval > 0.05 else "REJEITA"
    print(f"\nTeste da propriedade de Markov (ordem 1 vs 2): G = {g:.2f}, p-valor = {pval:.4f} -> {verdict} H0")
    print("  (H0: o passado além de hoje não acrescenta informação sobre amanhã)")

    pi = stationary_distribution(P)
    dur = expected_duration(P)
    print(f"\nDistribuição estacionária: Bear = {pi[BEAR]:.1%} | Bull = {pi[BULL]:.1%}")
    print(f"Duração esperada:          Bear = {dur[BEAR]:.1f} dias | Bull = {dur[BULL]:.1f} dias")

    cur = int(s[-1])
    print(f"\nEstado atual: {STATE_NAMES[cur]}.  Previsão via P^k (Chapman-Kolmogorov):")
    for k in (1, 5, 21, 63):
        d = k_step_forecast(P, cur, k)
        print(f"  daqui a {k:>2d} dias: P(Bear) = {d[BEAR]:.1%} | P(Bull) = {d[BULL]:.1%}")

    r = returns.loc[states.index]
    print("\nRetornos diários por regime observável (note a sobreposição entre as duas curvas):")
    tab = pd.DataFrame({
        STATE_NAMES[k]: {"média diária": r[s == k].mean(), "desvio diário": r[s == k].std(), "dias": int((s == k).sum())}
        for k in (BEAR, BULL)
    })
    print(tab.round(5).to_string())
    return P, states


# =====================================================================================
# PARTE 2 -- Hidden Markov Model gaussiano (Baum-Welch em numpy)
# =====================================================================================
class GaussianHMM:
    """HMM com K estados e emissão N(mu_k, sigma_k^2) para o retorno diário.
    Estados são reordenados por média crescente: índice 0 = Bear, último = Bull."""

    def __init__(self, n_states: int = 2, n_iter: int = 300, tol: float = 1e-7, min_sigma: float = 1e-4):
        self.K, self.n_iter, self.tol, self.min_sigma = n_states, n_iter, tol, min_sigma
        self.pi = self.A = self.mu = self.sigma = None
        self.loglik_ = -np.inf

    # ---- emissões / forward / backward (versão escalada, estável numericamente) ----
    def _emission(self, x: np.ndarray) -> np.ndarray:
        B = norm.pdf(x[:, None], self.mu[None, :], self.sigma[None, :])
        return np.maximum(B, 1e-300)

    def _forward(self, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T, K = B.shape
        alpha, c = np.zeros((T, K)), np.zeros(T)
        a = self.pi * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ self.A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        return alpha, c

    def _backward(self, B: np.ndarray, c: np.ndarray) -> np.ndarray:
        T, K = B.shape
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        return beta

    # ---- treino (EM) ----
    def fit(self, x: np.ndarray) -> "GaussianHMM":
        x = np.asarray(x, dtype=float)
        m, s = x.mean(), x.std()
        K = self.K
        # inicialização que quebra a simetria: estados diferem em média e, principalmente, em vol
        self.mu = m + s * np.linspace(-0.2, 0.2, K)
        self.sigma = s * np.linspace(1.6, 0.6, K)
        self.A = np.full((K, K), 0.05 / max(K - 1, 1))
        np.fill_diagonal(self.A, 0.95)
        self.pi = np.full(K, 1.0 / K)

        prev = -np.inf
        for _ in range(self.n_iter):
            B = self._emission(x)
            alpha, c = self._forward(B)
            beta = self._backward(B, c)
            ll = np.log(c).sum()

            gamma = alpha * beta                                   # P(S_t = k | x_1..T)
            W = B[1:] * beta[1:] / c[1:, None]
            xi_sum = self.A * (alpha[:-1].T @ W)                   # sum_t P(S_t=i, S_{t+1}=j | x)

            self.pi = gamma[0] / gamma[0].sum()
            self.A = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            g_sum = gamma.sum(axis=0)
            self.mu = (gamma * x[:, None]).sum(axis=0) / g_sum
            var = (gamma * (x[:, None] - self.mu) ** 2).sum(axis=0) / g_sum
            self.sigma = np.sqrt(np.maximum(var, self.min_sigma ** 2))

            if abs(ll - prev) < self.tol * (1 + abs(ll)):
                break
            prev = ll
        self.loglik_ = ll
        self._sort_states()
        return self

    def _sort_states(self) -> None:
        order = np.argsort(self.mu)  # Bear (menor média) ... Bull (maior média)
        self.mu, self.sigma, self.pi = self.mu[order], self.sigma[order], self.pi[order]
        self.A = self.A[np.ix_(order, order)]

    # ---- inferência ----
    def filtered_probs(self, x: np.ndarray) -> np.ndarray:
        """P(S_t | x_1..t): usa só informação disponível em t (sem look-ahead). Use para PREVER."""
        return self._forward(self._emission(np.asarray(x, dtype=float)))[0]

    def smoothed_probs(self, x: np.ndarray) -> np.ndarray:
        """P(S_t | x_1..T): usa a amostra inteira (tem look-ahead). Use só para ANÁLISE descritiva."""
        B = self._emission(np.asarray(x, dtype=float))
        alpha, c = self._forward(B)
        return alpha * self._backward(B, c)

    def viterbi(self, x: np.ndarray) -> np.ndarray:
        """Sequência de estados mais provável (global)."""
        B = np.log(self._emission(np.asarray(x, dtype=float)))
        logA, T, K = np.log(self.A), len(x), self.K
        delta, psi = np.zeros((T, K)), np.zeros((T, K), dtype=int)
        delta[0] = np.log(self.pi) + B[0]
        for t in range(1, T):
            cand = delta[t - 1][:, None] + logA
            psi[t] = cand.argmax(axis=0)
            delta[t] = cand.max(axis=0) + B[t]
        path = np.zeros(T, dtype=int)
        path[-1] = delta[-1].argmax()
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    # ---- previsão do próximo dia ----
    def predict_next_state(self, alpha_t: np.ndarray) -> np.ndarray:
        """P(S_{t+1} | x_1..t) = alpha_t @ A."""
        return np.atleast_2d(alpha_t) @ self.A

    def mixture_moments(self, p_next: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Média e variância do retorno de amanhã sob a mistura de gaussianas ponderada por p_next."""
        p = np.atleast_2d(p_next)
        mu_mix = p @ self.mu
        var_mix = p @ (self.sigma ** 2 + self.mu ** 2) - mu_mix ** 2
        return mu_mix, var_mix

    def mixture_logpdf(self, p_next: np.ndarray, x: np.ndarray) -> np.ndarray:
        dens = (np.atleast_2d(p_next) * norm.pdf(np.asarray(x)[:, None], self.mu, self.sigma)).sum(axis=1)
        return np.log(np.maximum(dens, 1e-300))


def run_hmm(returns: pd.Series, markov_states: pd.Series) -> tuple[GaussianHMM, pd.DataFrame]:
    print("\n" + "=" * 78)
    print("PARTE 2 -- HIDDEN MARKOV MODEL (2 estados, emissão gaussiana)")
    print("=" * 78)
    x = returns.values
    hmm = GaussianHMM(2).fit(x)

    print(f"Log-verossimilhança: {hmm.loglik_:.1f}")
    print("\nCurva de retornos de cada estado (a curva 'wild' é MAIS LARGA e mais baixa no pico):")
    tab = pd.DataFrame({
        STATE_NAMES[k]: {
            "mu diário": hmm.mu[k], "sigma diário": hmm.sigma[k],
            "retorno anualizado": hmm.mu[k] * TRADING_DAYS,
            "vol anualizada": hmm.sigma[k] * np.sqrt(TRADING_DAYS),
            "pico da densidade": norm.pdf(hmm.mu[k], hmm.mu[k], hmm.sigma[k]),
        } for k in (BEAR, BULL)
    })
    print(tab.round(5).to_string())

    print("\nMatriz de transição do HMM (estados LATENTES):")
    print(pd.DataFrame(hmm.A, index=["Bear", "Bull"], columns=["Bear", "Bull"]).round(4).to_string())
    print(f"Duração esperada: Bear = {expected_duration(hmm.A)[BEAR]:.1f} d | Bull = {expected_duration(hmm.A)[BULL]:.1f} d")

    alpha = hmm.filtered_probs(x)
    smooth = hmm.smoothed_probs(x)
    p_next = hmm.predict_next_state(alpha[-1])[0]
    mu_m, var_m = hmm.mixture_moments(p_next)
    print(f"\nHoje ({returns.index[-1].date()}): P(Bear) = {alpha[-1][BEAR]:.1%} | P(Bull) = {alpha[-1][BULL]:.1%}")
    print(f"Amanhã (filtrado @ A):      P(Bear) = {p_next[BEAR]:.1%} | P(Bull) = {p_next[BULL]:.1%}")
    print(f"Retorno esperado amanhã: {mu_m[0]:+.4%} | vol esperada (mistura): {np.sqrt(var_m[0]):.3%} ao dia "
          f"({np.sqrt(var_m[0] * TRADING_DAYS):.1%} a.a.)")

    smooth_state = pd.Series(smooth.argmax(axis=1), index=returns.index)
    agree = float((smooth_state.loc[markov_states.index] == markov_states).mean())
    print(f"Concordância HMM(smoothed) vs regra de tendência: {agree:.1%}  "
          "(o HMM separa por volatilidade/média, a regra por tendência -> não precisam coincidir)")

    out = pd.DataFrame({"p_bear_filt": alpha[:, BEAR], "p_bull_filt": alpha[:, BULL],
                        "p_bear_smooth": smooth[:, BEAR], "p_bull_smooth": smooth[:, BULL],
                        "viterbi": hmm.viterbi(x)}, index=returns.index)
    return hmm, out


# =====================================================================================
# PARTE 3 -- GARCH(1,1), Kelly e backtest walk-forward
# =====================================================================================
class GARCH11:
    """r_t = mu + e_t,  e_t ~ N(0, h_t),  h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}  (MLE gaussiano)."""

    def fit(self, r: np.ndarray) -> "GARCH11":
        y = np.asarray(r, dtype=float) * 100.0  # escala melhora a otimização
        v0 = y.var()

        def nll(p):
            mu, om, a, b = p
            e = y - mu
            h = self._filter(e, om, a, b, v0)
            return 0.5 * np.sum(np.log(h) + e ** 2 / h)

        x0 = [y.mean(), 0.05 * v0, 0.08, 0.90]
        res = minimize(nll, x0, method="SLSQP",
                       bounds=[(-5, 5), (1e-6, None), (1e-6, 0.5), (0.0, 0.9995)],
                       constraints=[{"type": "ineq", "fun": lambda p: 0.9999 - p[2] - p[3]}])
        mu, om, a, b = res.x
        self.mu, self.omega, self.alpha, self.beta = mu / 100.0, om / 1e4, a, b
        self.var0 = float(np.var(r))
        return self

    @staticmethod
    def _filter(e: np.ndarray, om: float, a: float, b: float, v0: float) -> np.ndarray:
        u = np.empty_like(e)
        u[0] = v0
        u[1:] = om + a * e[:-1] ** 2
        return lfilter([1.0], [1.0, -b], u)  # h_t = b h_{t-1} + u_t

    def next_variance(self, r: np.ndarray) -> np.ndarray:
        """Para cada t: previsão de Var(r_{t+1} | info até t)  (usa só dados até t)."""
        e = np.asarray(r, dtype=float) - self.mu
        h = self._filter(e, self.omega, self.alpha, self.beta, self.var0)
        return self.omega + self.alpha * e ** 2 + self.beta * h

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def kelly_fraction(mu: np.ndarray, var: np.ndarray, fraction: float = 0.5,
                   max_leverage: float = 1.5, rf_daily: float = 0.0) -> np.ndarray:
    """Kelly contínuo f* = (mu - rf) / sigma^2, fracionado e limitado a [0, max_leverage] (long-only)."""
    f = fraction * (mu - rf_daily) / np.maximum(var, 1e-10)
    return np.clip(f, 0.0, max_leverage)


def perf_stats(simple_ret: pd.Series) -> dict:
    eq = (1 + simple_ret).cumprod()
    n = len(simple_ret)
    return {
        "retorno a.a.": eq.iloc[-1] ** (TRADING_DAYS / n) - 1,
        "vol a.a.": simple_ret.std() * np.sqrt(TRADING_DAYS),
        "Sharpe": simple_ret.mean() / simple_ret.std() * np.sqrt(TRADING_DAYS) if simple_ret.std() > 0 else np.nan,
        "max drawdown": (eq / eq.cummax() - 1).min(),
        "riqueza final": eq.iloc[-1],
    }


def walk_forward(returns: pd.Series, min_train: int = 750, refit_every: int = 63,
                 kelly_frac: float = 0.5, max_lev: float = 1.5) -> pd.DataFrame:
    """A cada `refit_every` dias reestima HMM e GARCH SÓ com o passado e gera, para cada dia t,
    as previsões de t+1 (estado, média, variância). Nada do futuro vaza para o treino."""
    r = returns.values
    T = len(r)
    rows = []
    for start in range(min_train, T - 1, refit_every):
        end = min(start + refit_every, T)
        hmm = GaussianHMM(2).fit(r[:start])
        gar = GARCH11().fit(r[:start])
        static_mu, static_sd = r[:start].mean(), r[:start].std()

        alpha = hmm.filtered_probs(r[:end])           # parâmetros fixos, filtro só olha para trás
        idx = np.arange(start - 1, end - 1)           # t: previsão feita no fim do dia t, alvo = t+1
        tgt = idx + 1
        p_next = hmm.predict_next_state(alpha[idx])
        mu_mix, var_mix = hmm.mixture_moments(p_next)
        var_gar = gar.next_variance(r[:end])[idx]
        x = r[tgt]

        rows.append(pd.DataFrame({
            "ret": x,
            "state_today": alpha[idx].argmax(axis=1),
            "state_pred": p_next.argmax(axis=1),
            "state_filt_next": alpha[tgt].argmax(axis=1),
            "p_bear_next": p_next[:, BEAR],
            "mu_hat": mu_mix, "var_hmm": var_mix, "var_garch": var_gar,
            "ll_static": norm.logpdf(x, static_mu, static_sd),
            "ll_hmm": hmm.mixture_logpdf(p_next, x),
            "ll_garch": norm.logpdf(x, gar.mu, np.sqrt(var_gar)),
        }, index=returns.index[tgt]))
    wf = pd.concat(rows)

    # posições (decididas em t, aplicadas ao retorno de t+1)
    wf["pos_hmm"] = kelly_fraction(wf["mu_hat"].values, wf["var_hmm"].values, kelly_frac, max_lev)
    wf["pos_garch"] = kelly_fraction(wf["mu_hat"].values, wf["var_garch"].values, kelly_frac, max_lev)
    wf["pos_blend"] = kelly_fraction(wf["mu_hat"].values, 0.5 * (wf["var_hmm"] + wf["var_garch"]).values, kelly_frac, max_lev)
    return wf


def run_walk_forward(returns: pd.Series, args) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("PARTE 3 -- PREVISÃO WALK-FORWARD, GARCH E KELLY")
    print("=" * 78)
    wf = walk_forward(returns, args.min_train, args.refit_every, args.kelly_frac, args.max_lev)
    print(f"Janela fora da amostra: {wf.index[0].date()} -> {wf.index[-1].date()}  ({len(wf)} dias)")
    print(f"Treino inicial = {args.min_train} dias, refit a cada {args.refit_every} dias (expanding window)")

    print("\n(a) Qualidade da previsão da DISTRIBUIÇÃO do retorno de amanhã (log-verossimilhança média; maior = melhor)")
    ll = pd.Series({"Gaussiana estática": wf["ll_static"].mean(),
                    "HMM (mistura de regimes)": wf["ll_hmm"].mean(),
                    "GARCH(1,1)": wf["ll_garch"].mean()})
    print(ll.round(4).to_string())

    acc = (wf["state_pred"] == wf["state_filt_next"]).mean()
    pers = (wf["state_today"] == wf["state_filt_next"]).mean()
    print(f"\n(b) Estado de amanhã: previsto vs. filtrado no dia seguinte = {acc:.1%} "
          f"(persistência ingênua 'amanhã = hoje': {pers:.1%})")
    print("    Com regimes tão persistentes, argmax(alpha @ A) quase sempre repete o estado de hoje;")
    print("    o ganho real do HMM está na PROBABILIDADE (p_bear_next) e na variância da mistura, não no rótulo.")

    print(f"\n(c) Estratégias (Kelly {args.kelly_frac:.0%}, alavancagem máx. {args.max_lev}x, long-only, sem custos)")
    simple = np.expm1(wf["ret"])
    strategies = {
        "Buy & Hold": simple,
        "Kelly c/ var. do HMM": wf["pos_hmm"] * simple,
        "Kelly c/ var. do GARCH": wf["pos_garch"] * simple,
        "Kelly c/ var. blend": wf["pos_blend"] * simple,
    }
    table = pd.DataFrame({k: perf_stats(v) for k, v in strategies.items()}).T
    print(table.round(3).to_string())
    print(f"\nExposição média: HMM {wf['pos_hmm'].mean():.2f}x | GARCH {wf['pos_garch'].mean():.2f}x | blend {wf['pos_blend'].mean():.2f}x")
    wf.attrs["strategies"] = strategies
    return wf


# =====================================================================================
# PARTE 4 -- Desempenho dos ativos por regime
# =====================================================================================
def regime_asset_table(asset_returns: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    """Estatísticas anualizadas de cada ativo condicionadas ao regime (alinhado por data)."""
    df = asset_returns.join(regime.rename("regime"), how="inner")
    rows = []
    for k in (BEAR, BULL):
        sub = df[df["regime"] == k].drop(columns="regime")
        for a in sub.columns:
            r = sub[a]
            rows.append({
                "regime": STATE_NAMES[k], "ativo": a, "dias": len(r),
                "retorno a.a.": r.mean() * TRADING_DAYS,
                "vol a.a.": r.std() * np.sqrt(TRADING_DAYS),
                "Sharpe": r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan,
                "% dias positivos": (r > 0).mean(),
                "pior dia": r.min(),
            })
    return pd.DataFrame(rows).set_index(["regime", "ativo"])


def run_asset_analysis(asset_rets: pd.DataFrame, hmm_out: pd.DataFrame, wf: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("PARTE 4 -- QUAIS ATIVOS FUNCIONAM MELHOR EM CADA REGIME?")
    print("=" * 78)

    desc = regime_asset_table(asset_rets, hmm_out["p_bull_smooth"].gt(0.5).astype(int))
    print("\n(a) DESCRITIVO: regime = estado suavizado do HMM em t (usa a amostra toda; serve para entender o passado)")
    print(desc.round(3).to_string())

    act = regime_asset_table(asset_rets.shift(0), wf["state_pred"])
    print("\n(b) ACIONÁVEL: regime previsto NO FECHAMENTO de t-1 (walk-forward), retorno do ativo em t")
    print(act.round(3).to_string())

    print("\nMelhor ativo por Sharpe (tabela acionável):")
    for k in (BEAR, BULL):
        s = act.loc[STATE_NAMES[k], "Sharpe"].sort_values(ascending=False)
        print(f"  {STATE_NAMES[k]}: " + " > ".join(f"{a} ({v:.2f})" for a, v in s.items()))


# =====================================================================================
# Gráficos (opcional)
# =====================================================================================
def make_plots(prices: pd.Series, returns: pd.Series, hmm: GaussianHMM, hmm_out: pd.DataFrame,
               wf: pd.DataFrame, outdir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)

    # 1) preço + regimes
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(prices.index, prices.values, color="black", lw=0.9)
    bear = (hmm_out["p_bear_smooth"] > 0.5).values
    ax.fill_between(prices.index, prices.min(), prices.max(), where=bear, color="red", alpha=0.18, label="Bear (HMM)")
    ax.set_yscale("log")
    ax.set_title("Preço do mercado e regimes Bear (HMM, suavizado)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "1_regimes.png"), dpi=130)

    # 2) curvas de sino por estado
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.linspace(returns.quantile(0.001), returns.quantile(0.999), 500)
    ax.hist(returns, bins=120, density=True, color="lightgray", label="retornos observados")
    dens = []
    for k, col in ((BEAR, "red"), (BULL, "green")):
        d = norm.pdf(xs, hmm.mu[k], hmm.sigma[k])
        dens.append(d)
        ax.plot(xs, d * hmm_out.attrs.get("w", [0.5, 0.5])[k], color=col, label=f"{STATE_NAMES[k]}: mu={hmm.mu[k]:.4f}, sigma={hmm.sigma[k]:.4f}")
    ax.set_title("Curva de retornos x densidade de cada regime (ponderada pela ocupação)")
    ax.set_xlabel("retorno diário")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "2_bells.png"), dpi=130)

    # 3) equity curves
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, ret in wf.attrs["strategies"].items():
        ax.plot((1 + ret).cumprod(), label=name, lw=1.1)
    ax.set_yscale("log")
    ax.set_title("Walk-forward: Buy & Hold vs Kelly com diferentes modelos de variância")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "3_equity.png"), dpi=130)
    print(f"\nGráficos salvos em: {os.path.abspath(outdir)}")


# =====================================================================================
# main
# =====================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Regimes Bull/Bear: Markov chain + HMM + GARCH/Kelly")
    ap.add_argument("--market", default="^BVSP", help="ticker usado para estimar os regimes")
    ap.add_argument("--assets", nargs="+", default=["^BVSP", "^GSPC", "GLD", "TLT", "BTC-USD"])
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--synthetic", action="store_true", help="usa dados simulados (não precisa de internet)")
    ap.add_argument("--window", type=int, default=63, help="janela da regra de tendência (Parte 1)")
    ap.add_argument("--min-train", type=int, default=750)
    ap.add_argument("--refit-every", type=int, default=63)
    ap.add_argument("--kelly-frac", type=float, default=0.5)
    ap.add_argument("--max-lev", type=float, default=1.5)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--outdir", default="plots_markov")
    args, _ = ap.parse_known_args()  # tolera argumentos extras do Jupyter/Colab

    prices = None
    if not args.synthetic:
        tickers = list(dict.fromkeys([args.market] + args.assets))
        prices = load_prices(tickers, args.start, args.end)
    if prices is None:
        print("[info] usando dados SIMULADOS (regimes ocultos conhecidos).")
        prices = synthetic_prices()
        args.market, args.assets = "MERCADO", list(prices.columns)

    rets = np.log(prices).diff().dropna()
    market = rets[args.market]
    print(f"Mercado de referência: {args.market} | {market.index[0].date()} -> {market.index[-1].date()} | {len(market)} dias")

    _, markov_states = run_markov_chain(market, args.window)
    hmm, hmm_out = run_hmm(market, markov_states)
    wf = run_walk_forward(market, args)
    run_asset_analysis(rets[args.assets], hmm_out, wf)

    if args.plot:
        hmm_out.attrs["w"] = list(hmm_out[["p_bear_smooth", "p_bull_smooth"]].mean().values)
        make_plots(prices[args.market].loc[market.index], market, hmm, hmm_out, wf, args.outdir)


if __name__ == "__main__":
    main()


# =====================================================================================
# EXTENSÃO: Heston (não implementado aqui de propósito)
# =====================================================================================
# Heston:  dS = mu S dt + sqrt(v) S dW1 ;  dv = kappa (theta - v) dt + xi sqrt(v) dW2 ; corr(dW1,dW2)=rho
# Para usá-lo de forma útil é preciso CALIBRAR (kappa, theta, xi, rho, v0) em superfície de opções
# (ou via filtro de partículas/QMLE nos retornos + variância realizada). Ideias de integração:
#   1) calibrar um Heston separado por regime (theta_bear > theta_bull, kappa maior no Bear);
#   2) usar p_bear_next como peso para misturar as trajetórias de variância simuladas;
#   3) comparar a variância 1-passo do Heston com a do GARCH no mesmo walk-forward.

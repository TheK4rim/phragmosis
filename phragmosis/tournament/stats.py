"""Match statistics: Elo with confidence intervals, LOS and SPRT.

Scores are modelled per game pair (each opening played with both colours),
the pentanomial model used by most engine-testing frameworks; it removes the
variance contributed by unbalanced openings. With unpaired games the
trinomial (per game) model is used instead.

SPRT uses the generalised SPRT with the normal approximation of the
log-likelihood ratio on the logistic Elo scale:
    LLR = N * (s1 - s0) * (2 * mean - s0 - s1) / (2 * variance)
where s0/s1 are the expected scores at elo0/elo1, mean/variance are the
empirical per-sample statistics and N the number of samples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / score - 1.0)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass
class MatchStats:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    # pentanomial counts of pair scores 0, 0.5, 1, 1.5, 2 (from the first engine's view)
    pairs: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    def add_game(self, score: float) -> None:
        if score == 1.0:
            self.wins += 1
        elif score == 0.5:
            self.draws += 1
        else:
            self.losses += 1

    def add_pair(self, s1: float, s2: float) -> None:
        self.add_game(s1)
        self.add_game(s2)
        self.pairs[int(round((s1 + s2) * 2))] += 1

    # -------------------------------------------------------------- moments
    def _samples(self) -> tuple[int, list[tuple[float, float]]]:
        """(N, [(value, probability)]) per pair if pairs exist, else per game."""
        n_pairs = sum(self.pairs)
        if n_pairs:
            return n_pairs, [(i / 4.0, c / n_pairs) for i, c in enumerate(self.pairs)]
        n = self.games
        if not n:
            return 0, []
        return n, [(1.0, self.wins / n), (0.5, self.draws / n), (0.0, self.losses / n)]

    def mean_variance(self) -> tuple[int, float, float]:
        n, pdf = self._samples()
        if not n:
            return 0, 0.5, 0.0
        mu = sum(v * p for v, p in pdf)
        var = sum(p * (v - mu) ** 2 for v, p in pdf)
        return n, mu, var

    # -------------------------------------------------------------- results
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.5

    def elo(self) -> tuple[float, float, float]:
        """Elo difference with a 95% confidence interval (estimate, low, high)."""
        n, mu, var = self.mean_variance()
        if not n:
            return 0.0, float("-inf"), float("inf")
        se = math.sqrt(var / n) if var > 0 else 0.0
        lo, hi = mu - 1.959964 * se, mu + 1.959964 * se
        return score_to_elo(mu), score_to_elo(lo), score_to_elo(hi)

    def los(self) -> float:
        """Likelihood of superiority (probability that the first engine is stronger)."""
        if self.wins + self.losses == 0:
            return 0.5
        return _phi((self.wins - self.losses) / math.sqrt(self.wins + self.losses))

    def summary(self) -> str:
        e, lo, hi = self.elo()
        return (
            f"{self.games} games  +{self.wins} ={self.draws} -{self.losses}  score {self.score():.3f}  "
            f"Elo {e:+.1f} [{lo:+.1f}, {hi:+.1f}] (95%)  LOS {self.los():.1%}"
        )


@dataclass
class SPRT:
    elo0: float = 0.0
    elo1: float = 10.0
    alpha: float = 0.05
    beta: float = 0.05

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1 - self.alpha))

    @property
    def upper(self) -> float:
        return math.log((1 - self.beta) / self.alpha)

    def llr(self, stats: MatchStats) -> float:
        n, mu, var = stats.mean_variance()
        if n == 0 or var <= 0:
            return 0.0
        s0, s1 = elo_to_score(self.elo0), elo_to_score(self.elo1)
        if sum(stats.pairs):  # pair scores are averages of two games: same scale
            pass
        return n * (s1 - s0) * (2 * mu - s0 - s1) / (2 * var)

    def status(self, stats: MatchStats) -> str:
        """'H1' (accept: elo >= elo1 more likely), 'H0' (reject), or 'continue'."""
        llr = self.llr(stats)
        if llr >= self.upper:
            return "H1"
        if llr <= self.lower:
            return "H0"
        return "continue"

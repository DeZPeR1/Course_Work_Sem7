"""Генератори випадкових величин."""
import numpy as np


def sample_interarrival(rng: np.random.Generator, rate: float) -> float:
    """Інтервал між запитами клієнтів (експоненційний розподіл, пуассонівський потік)."""
    return rng.exponential(1.0 / rate)


def sample_lead_time(rng: np.random.Generator, mean: float, cv: float) -> float:
    """Час доставки з міжнародного постачання (лог-нормальний розподіл).

    Параметри підбираються так, щоб E[X] = mean та CV[X] = cv:
        sigma^2 = ln(1 + cv^2),  mu = ln(mean) - sigma^2 / 2
    При cv = 0 повертає детерміноване значення.
    """
    if cv <= 0:
        return mean
    sigma2 = np.log1p(cv ** 2)
    mu = np.log(mean) - sigma2 / 2.0
    return rng.lognormal(mu, np.sqrt(sigma2))

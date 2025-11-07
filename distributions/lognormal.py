import numpy as np
from scipy import stats
from typing import Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from base import BaseDistribution


class LogNormalDistribution(BaseDistribution):
    """Log-normal distribution implementation."""
    
    def _validate_params(self) -> None:
        """Validate log-normal distribution parameters."""
        if 'mu' not in self.params:
            self.params['mu'] = 0.0  # Mean of underlying normal distribution
        if 'sigma' not in self.params:
            self.params['sigma'] = 1.0  # Std of underlying normal distribution
        
        if self.params['sigma'] <= 0:
            raise ValueError("Sigma (std of underlying normal) must be positive")
    
    def sample(self, n: int, random_state: Optional[int] = None) -> np.ndarray:
        """Generate random samples from log-normal distribution."""
        if random_state is not None:
            np.random.seed(random_state)
        
        return np.random.lognormal(
            mean=self.params['mu'], 
            sigma=self.params['sigma'], 
            size=n
        )
    
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Probability density function of log-normal distribution."""
        return stats.lognorm.pdf(x, s=self.params['sigma'], scale=np.exp(self.params['mu']))
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Cumulative distribution function of log-normal distribution."""
        return stats.lognorm.cdf(x, s=self.params['sigma'], scale=np.exp(self.params['mu']))
    
    def mean(self) -> float:
        """Return the mean of the log-normal distribution."""
        return np.exp(self.params['mu'] + (self.params['sigma'] ** 2) / 2)
    
    def variance(self) -> float:
        """Return the variance of the log-normal distribution."""
        mu, sigma = self.params['mu'], self.params['sigma']
        return (np.exp(sigma ** 2) - 1) * np.exp(2 * mu + sigma ** 2)
    
    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return stats.lognorm.ppf(q, s=self.params['sigma'], scale=np.exp(self.params['mu']))
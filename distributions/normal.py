import numpy as np
from scipy import stats
from typing import Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from base import BaseDistribution


class NormalDistribution(BaseDistribution):
    """Normal (Gaussian) distribution implementation."""
    
    def _validate_params(self) -> None:
        """Validate normal distribution parameters."""
        if 'mean' not in self.params:
            self.params['mean'] = 0.0
        if 'std' not in self.params:
            self.params['std'] = 1.0
        
        if self.params['std'] <= 0:
            raise ValueError("Standard deviation must be positive")
    
    def sample(self, n: int, random_state: Optional[int] = None) -> np.ndarray:
        """Generate random samples from normal distribution."""
        if random_state is not None:
            np.random.seed(random_state)
        
        return np.random.normal(
            loc=self.params['mean'], 
            scale=self.params['std'], 
            size=n
        )
    
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Probability density function of normal distribution."""
        return stats.norm.pdf(x, loc=self.params['mean'], scale=self.params['std'])
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Cumulative distribution function of normal distribution."""
        return stats.norm.cdf(x, loc=self.params['mean'], scale=self.params['std'])
    
    def mean(self) -> float:
        """Return the mean of the normal distribution."""
        return self.params['mean']
    
    def variance(self) -> float:
        """Return the variance of the normal distribution."""
        return self.params['std'] ** 2
    
    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF)."""
        return stats.norm.ppf(q, loc=self.params['mean'], scale=self.params['std'])
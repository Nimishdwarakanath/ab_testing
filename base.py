from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class TestResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    reject_null: bool
    alpha: float
    effect_size: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    additional_info: Optional[Dict[str, Any]] = None
    
    def __str__(self) -> str:
        result = f"""
Test: {self.test_name}
Statistic: {self.statistic:.6f}
P-value: {self.p_value:.6f}
Alpha: {self.alpha}
Reject Null Hypothesis: {self.reject_null}
"""
        if self.effect_size is not None:
            result += f"Effect Size: {self.effect_size:.6f}\n"
        if self.confidence_interval is not None:
            result += f"95% CI: [{self.confidence_interval[0]:.6f}, {self.confidence_interval[1]:.6f}]\n"
        return result.strip()


class BaseDistribution(ABC):
    """Abstract base class for probability distributions."""
    
    def __init__(self, **params: Dict[str, Any]):
        """
        Initialize distribution with parameters.
        
        Args:
            **params: Distribution-specific parameters as key-value pairs
        """
        self.params = params
        self._validate_params()
    
    @abstractmethod
    def _validate_params(self) -> None:
        """Validate distribution parameters."""
        pass
    
    @abstractmethod
    def sample(self, n: int, random_state: Optional[int] = None) -> np.ndarray:
        """
        Generate random samples from the distribution.
        
        Args:
            n: Number of samples to generate
            random_state: Random seed for reproducibility
            
        Returns:
            Array of random samples
        """
        pass
    
    @abstractmethod
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """
        Probability density function.
        
        Args:
            x: Input values
            
        Returns:
            Probability density at x
        """
        pass
    
    @abstractmethod
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """
        Cumulative distribution function.
        
        Args:
            x: Input values
            
        Returns:
            Cumulative probability at x
        """
        pass
    
    @abstractmethod
    def mean(self) -> float:
        """Return the mean of the distribution."""
        pass
    
    @abstractmethod
    def variance(self) -> float:
        """Return the variance of the distribution."""
        pass
    
    def std(self) -> float:
        """Return the standard deviation of the distribution."""
        return np.sqrt(self.variance())
    
    def __repr__(self) -> str:
        param_str = ", ".join([f"{k}={v}" for k, v in self.params.items()])
        return f"{self.__class__.__name__}({param_str})"


class BaseStatisticalTest(ABC):
    """Abstract base class for statistical tests."""
    
    def __init__(self, alpha: float = 0.05, **test_params: Dict[str, Any]):
        """
        Initialize statistical test.
        
        Args:
            alpha: Significance level (default 0.05)
            **test_params: Test-specific parameters as key-value pairs
        """
        self.alpha = alpha
        self.test_params = test_params
        self._validate_params()
    
    @abstractmethod
    def _validate_params(self) -> None:
        """Validate test parameters."""
        pass
    
    @abstractmethod
    def test(self, sample1: np.ndarray, sample2: Optional[np.ndarray] = None) -> TestResult:
        """
        Perform the statistical test.
        
        Args:
            sample1: First sample
            sample2: Second sample (for two-sample tests)
            
        Returns:
            TestResult object containing test statistics and results
        """
        pass
    
    @abstractmethod
    def power_analysis(self, effect_size: float, n: int) -> float:
        """
        Calculate statistical power for given effect size and sample size.
        
        Args:
            effect_size: Expected effect size
            n: Sample size
            
        Returns:
            Statistical power (1 - β)
        """
        pass
    
    def __repr__(self) -> str:
        param_str = ", ".join([f"{k}={v}" for k, v in self.test_params.items()])
        return f"{self.__class__.__name__}(alpha={self.alpha}, {param_str})"


class ABTestFramework:
    """Main framework for running A/B tests with different distributions and tests."""
    
    def __init__(self):
        self.distributions = {}
        self.tests = {}
    
    def register_distribution(self, name: str, distribution_class: type) -> None:
        """Register a distribution class."""
        if not issubclass(distribution_class, BaseDistribution):
            raise ValueError("Distribution must inherit from BaseDistribution")
        self.distributions[name] = distribution_class
    
    def register_test(self, name: str, test_class: type) -> None:
        """Register a statistical test class."""
        if not issubclass(test_class, BaseStatisticalTest):
            raise ValueError("Test must inherit from BaseStatisticalTest")
        self.tests[name] = test_class
    
    def create_distribution(self, name: str, **params) -> BaseDistribution:
        """Create a distribution instance."""
        if name not in self.distributions:
            raise ValueError(f"Distribution '{name}' not registered")
        return self.distributions[name](**params)
    
    def create_test(self, name: str, **params) -> BaseStatisticalTest:
        """Create a statistical test instance."""
        if name not in self.tests:
            raise ValueError(f"Test '{name}' not registered")
        return self.tests[name](**params)
    
    def run_ab_test(self, 
                    distribution_a: BaseDistribution,
                    distribution_b: BaseDistribution,
                    test: BaseStatisticalTest,
                    n_a: int,
                    n_b: int,
                    random_state: Optional[int] = None) -> TestResult:
        """
        Run an A/B test comparing two distributions.
        
        Args:
            distribution_a: Distribution for group A
            distribution_b: Distribution for group B
            test: Statistical test to use
            n_a: Sample size for group A
            n_b: Sample size for group B
            random_state: Random seed
            
        Returns:
            TestResult object
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        sample_a = distribution_a.sample(n_a, random_state)
        sample_b = distribution_b.sample(n_b, random_state)
        
        return test.test(sample_a, sample_b)
    
    def simulation_study(self,
                        distribution_a: BaseDistribution,
                        distribution_b: BaseDistribution,
                        test: BaseStatisticalTest,
                        n_a: int,
                        n_b: int,
                        n_simulations: int = 1000,
                        random_state: Optional[int] = None) -> Dict[str, Any]:
        """
        Run simulation study to estimate Type I and Type II error rates.
        
        Args:
            distribution_a: Distribution for group A
            distribution_b: Distribution for group B  
            test: Statistical test to use
            n_a: Sample size for group A
            n_b: Sample size for group B
            n_simulations: Number of simulation iterations
            random_state: Random seed
            
        Returns:
            Dictionary with simulation results
        """
        if random_state is not None:
            np.random.seed(random_state)
        
        results = []
        p_values = []
        
        for i in range(n_simulations):
            seed = random_state + i if random_state is not None else None
            result = self.run_ab_test(distribution_a, distribution_b, test, 
                                    n_a, n_b, seed)
            results.append(result.reject_null)
            p_values.append(result.p_value)
        
        # Calculate error rates
        rejection_rate = np.mean(results)
        
        # If distributions are identical, rejection_rate = Type I error
        # If distributions differ, 1 - rejection_rate = Type II error
        same_distribution = (distribution_a.mean() == distribution_b.mean() and 
                           distribution_a.variance() == distribution_b.variance())
        
        return {
            'n_simulations': n_simulations,
            'rejection_rate': rejection_rate,
            'type_i_error': rejection_rate if same_distribution else None,
            'type_ii_error': 1 - rejection_rate if not same_distribution else None,
            'power': rejection_rate if not same_distribution else None,
            'mean_p_value': np.mean(p_values),
            'p_values': p_values,
            'same_distribution': same_distribution
        }
    
    def list_distributions(self) -> List[str]:
        """List all registered distributions."""
        return list(self.distributions.keys())
    
    def list_tests(self) -> List[str]:
        """List all registered tests."""
        return list(self.tests.keys())
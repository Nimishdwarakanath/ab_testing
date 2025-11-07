import numpy as np
from scipy import stats
from typing import Optional, Tuple
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from base import BaseStatisticalTest, TestResult


class StudentTTest(BaseStatisticalTest):
    """Student's t-test for comparing means of two samples."""
    
    def _validate_params(self) -> None:
        """Validate t-test parameters."""
        if 'equal_var' not in self.test_params:
            self.test_params['equal_var'] = True  # Assume equal variances by default
        if 'alternative' not in self.test_params:
            self.test_params['alternative'] = 'two-sided'  # two-sided, less, greater
        
        valid_alternatives = ['two-sided', 'less', 'greater']
        if self.test_params['alternative'] not in valid_alternatives:
            raise ValueError(f"Alternative must be one of {valid_alternatives}")
    
    def test(self, sample1: np.ndarray, sample2: Optional[np.ndarray] = None) -> TestResult:
        """
        Perform Student's t-test.
        
        Args:
            sample1: First sample
            sample2: Second sample (required for two-sample test)
            
        Returns:
            TestResult object
        """
        if sample2 is None:
            return self._one_sample_test(sample1)
        else:
            return self._two_sample_test(sample1, sample2)
    
    def _one_sample_test(self, sample: np.ndarray) -> TestResult:
        """Perform one-sample t-test against population mean of 0."""
        pop_mean = self.test_params.get('pop_mean', 0.0)
        
        # Perform one-sample t-test
        statistic, p_value = stats.ttest_1samp(sample, pop_mean, 
                                             alternative=self.test_params['alternative'])
        
        # Calculate effect size (Cohen's d)
        effect_size = (np.mean(sample) - pop_mean) / np.std(sample, ddof=1)
        
        # Calculate confidence interval for the mean
        n = len(sample)
        df = n - 1
        se = stats.sem(sample)
        t_critical = stats.t.ppf(1 - self.alpha/2, df)
        margin_error = t_critical * se
        mean_sample = np.mean(sample)
        ci = (mean_sample - margin_error, mean_sample + margin_error)
        
        reject_null = p_value < self.alpha
        
        return TestResult(
            test_name="One-Sample Student's T-Test",
            statistic=statistic,
            p_value=p_value,
            reject_null=reject_null,
            alpha=self.alpha,
            effect_size=effect_size,
            confidence_interval=ci,
            additional_info={
                'sample_mean': mean_sample,
                'pop_mean': pop_mean,
                'sample_size': n,
                'degrees_freedom': df,
                'alternative': self.test_params['alternative']
            }
        )
    
    def _two_sample_test(self, sample1: np.ndarray, sample2: np.ndarray) -> TestResult:
        """Perform two-sample t-test."""
        # Perform two-sample t-test
        statistic, p_value = stats.ttest_ind(
            sample1, sample2, 
            equal_var=self.test_params['equal_var'],
            alternative=self.test_params['alternative']
        )
        
        # Calculate effect size (Cohen's d)
        n1, n2 = len(sample1), len(sample2)
        mean1, mean2 = np.mean(sample1), np.mean(sample2)
        
        if self.test_params['equal_var']:
            # Pooled standard deviation
            pooled_std = np.sqrt(((n1 - 1) * np.var(sample1, ddof=1) + 
                                (n2 - 1) * np.var(sample2, ddof=1)) / (n1 + n2 - 2))
            effect_size = (mean1 - mean2) / pooled_std
        else:
            # Welch's t-test effect size
            s1, s2 = np.std(sample1, ddof=1), np.std(sample2, ddof=1)
            pooled_std = np.sqrt((s1**2 + s2**2) / 2)
            effect_size = (mean1 - mean2) / pooled_std
        
        # Calculate confidence interval for difference in means
        if self.test_params['equal_var']:
            se_diff = pooled_std * np.sqrt(1/n1 + 1/n2)
            df = n1 + n2 - 2
        else:
            se_diff = np.sqrt(np.var(sample1, ddof=1)/n1 + np.var(sample2, ddof=1)/n2)
            # Welch-Satterthwaite equation for degrees of freedom
            s1_sq, s2_sq = np.var(sample1, ddof=1), np.var(sample2, ddof=1)
            df = (s1_sq/n1 + s2_sq/n2)**2 / ((s1_sq/n1)**2/(n1-1) + (s2_sq/n2)**2/(n2-1))
        
        t_critical = stats.t.ppf(1 - self.alpha/2, df)
        margin_error = t_critical * se_diff
        mean_diff = mean1 - mean2
        ci = (mean_diff - margin_error, mean_diff + margin_error)
        
        reject_null = p_value < self.alpha
        
        return TestResult(
            test_name="Two-Sample Student's T-Test",
            statistic=statistic,
            p_value=p_value,
            reject_null=reject_null,
            alpha=self.alpha,
            effect_size=effect_size,
            confidence_interval=ci,
            additional_info={
                'mean_sample1': mean1,
                'mean_sample2': mean2,
                'mean_difference': mean_diff,
                'sample_size1': n1,
                'sample_size2': n2,
                'degrees_freedom': df,
                'equal_var': self.test_params['equal_var'],
                'alternative': self.test_params['alternative']
            }
        )
    
    def power_analysis(self, effect_size: float, n: int) -> float:
        """
        Calculate statistical power for two-sample t-test.
        
        Args:
            effect_size: Cohen's d (standardized effect size)
            n: Sample size per group
            
        Returns:
            Statistical power (1 - β)
        """
        # For two-sample t-test with equal sample sizes
        df = 2 * n - 2
        
        # Critical value for two-tailed test
        t_critical = stats.t.ppf(1 - self.alpha/2, df)
        
        # Non-centrality parameter
        ncp = effect_size * np.sqrt(n/2)
        
        # Power calculation using non-central t-distribution
        # P(|T| > t_critical | H1 is true)
        power = (1 - stats.nct.cdf(t_critical, df, ncp) + 
                stats.nct.cdf(-t_critical, df, ncp))
        
        return power
    
    def sample_size_calculation(self, effect_size: float, power: float = 0.8) -> int:
        """
        Calculate required sample size per group for desired power.
        
        Args:
            effect_size: Cohen's d (standardized effect size)
            power: Desired statistical power (default 0.8)
            
        Returns:
            Required sample size per group
        """
        from scipy.optimize import brentq
        
        def power_diff(n):
            return self.power_analysis(effect_size, int(n)) - power
        
        # Search for sample size between 2 and 10000
        try:
            n_required = brentq(power_diff, 2, 10000)
            return int(np.ceil(n_required))
        except ValueError:
            # If no solution found in range, return maximum
            return 10000


class WelchTTest(StudentTTest):
    """Welch's t-test (unequal variances version of Student's t-test)."""
    
    def _validate_params(self) -> None:
        """Validate Welch t-test parameters."""
        super()._validate_params()
        # Force equal_var to False for Welch's test
        self.test_params['equal_var'] = False
    
    def test(self, sample1: np.ndarray, sample2: Optional[np.ndarray] = None) -> TestResult:
        """Perform Welch's t-test (assumes unequal variances)."""
        if sample2 is None:
            return self._one_sample_test(sample1)
        
        result = self._two_sample_test(sample1, sample2)
        result.test_name = "Welch's T-Test (Unequal Variances)"
        return result
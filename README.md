# A/B Testing Framework

An extensible A/B testing framework with statistical tests and probability distributions for comprehensive experimentation and analysis.

## Features

- **Extensible Architecture**: Abstract base classes for easy addition of new distributions and statistical tests
- **Dictionary-Based Parameters**: Flexible parameter configuration using dictionaries
- **Comprehensive Analysis**: Type I/II error analysis, power calculations, and effect size measurements
- **Built-in Visualizations**: Automated plotting for distributions, test results, and power analysis
- **Simulation Capabilities**: Monte Carlo simulations for robust statistical inference

## Structure

```
├── base.py                     # Abstract base classes and framework core
├── distributions/              # Probability distributions
│   ├── __init__.py
│   ├── normal.py              # Normal distribution
│   └── lognormal.py           # Log-normal distribution
├── statistical_tests/          # Statistical tests
│   ├── __init__.py
│   └── student_t_test.py      # Student's t-test and Welch's t-test
├── simulations.ipynb          # Demonstration notebook
├── data/                      # Directory for data files
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Basic Usage

```python
from base import ABTestFramework
from distributions.normal import NormalDistribution
from statistical_tests.student_t_test import StudentTTest

# Initialize framework
framework = ABTestFramework()
framework.register_distribution('normal', NormalDistribution)
framework.register_test('student_t', StudentTTest)

# Create distributions with dictionary parameters
control = framework.create_distribution('normal', mean=10.0, std=2.5)
treatment = framework.create_distribution('normal', mean=10.8, std=2.5)

# Create and configure statistical test
test = framework.create_test('student_t', alpha=0.05, equal_var=True)

# Run A/B test
result = framework.run_ab_test(
    distribution_a=control,
    distribution_b=treatment,
    test=test,
    n_a=500,
    n_b=500,
    random_state=42
)

print(result)
```

### 3. Simulation Studies

```python
# Run simulation to analyze Type I and Type II errors
sim_results = framework.simulation_study(
    distribution_a=control,
    distribution_b=treatment,
    test=test,
    n_a=100,
    n_b=100,
    n_simulations=1000,
    random_state=42
)

print(f"Statistical Power: {sim_results['power']:.3f}")
print(f"Type I Error: {sim_results['type_i_error']:.3f}")
```

## Key Components

### Base Classes

- **BaseDistribution**: Abstract class for probability distributions
- **BaseStatisticalTest**: Abstract class for statistical tests  
- **TestResult**: Standardized container for test results
- **ABTestFramework**: Main framework for orchestrating experiments

### Implemented Distributions

- **NormalDistribution**: Gaussian distribution with mean and std parameters
- **LogNormalDistribution**: Log-normal distribution with mu and sigma parameters

### Implemented Tests

- **StudentTTest**: Student's t-test (assumes equal variances)
- **WelchTTest**: Welch's t-test (unequal variances)

## Extensibility

The framework is designed for easy extension. To add a new distribution:

```python
class CustomDistribution(BaseDistribution):
    def _validate_params(self):
        # Validate parameters
        pass
    
    def sample(self, n, random_state=None):
        # Generate samples
        pass
    
    def pdf(self, x):
        # Probability density function
        pass
    
    # ... implement other required methods
    
# Register with framework
framework.register_distribution('custom', CustomDistribution)
```

## Error Analysis

The framework provides comprehensive error analysis:

- **Type I Error (α)**: False positive rate - rejecting a true null hypothesis
- **Type II Error (β)**: False negative rate - failing to reject a false null hypothesis  
- **Statistical Power (1-β)**: Probability of correctly rejecting a false null hypothesis
- **Effect Size**: Standardized measure of the difference between groups

## Visualization

The framework includes built-in visualizations for:

- Distribution comparisons
- Sample data histograms
- P-value distributions
- Power curves
- Error rate analysis
- Sample size requirements

## Advanced Features

- **Power Analysis**: Calculate statistical power for different effect sizes and sample sizes
- **Sample Size Calculation**: Determine required sample sizes for desired power
- **Monte Carlo Simulations**: Robust statistical inference through simulation
- **Confidence Intervals**: Automatic calculation of confidence intervals
- **Effect Size Metrics**: Cohen's d and other standardized effect size measures

## Use Cases

- **A/B Testing**: Compare conversion rates, click-through rates, etc.
- **Experimental Design**: Power analysis and sample size planning
- **Statistical Education**: Learn about Type I/II errors and statistical power
- **Method Comparison**: Compare parametric vs non-parametric tests
- **Simulation Studies**: Validate statistical methods through Monte Carlo

## Contributing

To contribute to the framework:

1. Follow the abstract base class interfaces
2. Include comprehensive parameter validation
3. Provide clear documentation
4. Add unit tests for new components
5. Update the registration in the demonstration notebook

## License

This framework is provided for educational and research purposes.
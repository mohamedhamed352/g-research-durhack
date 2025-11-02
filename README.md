# World War 3 Prediction Analysis

A comprehensive data science project that uses historical battle data to predict the timing and participants of a potential World War 3 scenario.

## Overview

This project analyzes 17,762 historical battles from 1468 BC to August 2022 using the HCED (Historical Conflict Event Database) to identify patterns and predict future large-scale conflicts.

## Dataset

- **Source**: HCED Data v2.csv
- **Records**: 17,762+ battle records
- **Time Span**: 1468 BC to August 15, 2022
- **Key Feature**: Lehmann-Zhukov Scale (1-6) measuring battle size
  - Scale 1: <5,000 troops
  - Scale 6: >1,000,000 troops

## Methodology

The analysis employs multiple approaches:

1. **Historical Pattern Recognition**
   - Analysis of World War I and II patterns
   - Identification of mega-conflict cycles
   - Temporal trend analysis

2. **Statistical Modeling**
   - Poisson process for rare event prediction
   - Exponential distribution for time-to-event
   - Monte Carlo simulation (10,000 iterations)

3. **Machine Learning**
   - Polynomial regression (degrees 1-3)
   - Time series forecasting
   - 5-year period aggregation for trend analysis

4. **Current Geopolitical Data Integration**
   - 2025 military spending data
   - Nuclear arsenal inventories
   - Active personnel counts
   - Current tension hotspots

## Key Findings

### Predicted Year: **2025**

**Confidence Ranges:**
- High confidence (60%): 2018-2032
- Medium confidence (80%): 2013-2037
- Wide range (95%): 2005-2045

### Most Probable Scenario
- **Name**: Taiwan Strait Crisis Escalation
- **Probability**: 52%
- **Primary Participants**: China, Taiwan, United States
- **Risk Level**: CRITICAL

### Tier 1 Participants (>90% probability)
1. United States (99%)

### Tier 2 Participants (70-90% probability)
- China (86%)
- Russia (71%)

### Tier 3 Participants (50-70% probability)
- India (62%)
- United Kingdom (58%)
- France (50%)

## Project Structure

```
g-research/
├── HCED Data v2.csv          # Historical battle dataset
├── war-prediction.ipynb      # Main analysis notebook (47 cells)
└── README.md                 # This file
```

## Requirements

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/g-research.git
cd g-research
```

2. Install required packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

3. Open the Jupyter notebook:
```bash
jupyter notebook war-prediction.ipynb
```

## Usage

Run all cells in `war-prediction.ipynb` sequentially. The notebook is organized into sections:

1. **Documentation Guide** - Explains each cell's purpose
2. **Data Loading** - Loads and cleans the HCED dataset
3. **Temporal Analysis** - Analyzes battle frequency over time
4. **Statistical Modeling** - Poisson and exponential models
5. **Machine Learning** - Time series forecasting
6. **Specific Predictions** - Year and country predictions
7. **Current Data Integration** - 2025 geopolitical situation
8. **Final Synthesis** - Comprehensive prediction

## Important Disclaimer

⚠️ **This is a statistical model based on historical patterns - NOT a prophecy.**

Human decisions, diplomacy, and leadership can prevent this outcome. Understanding the risks is the first step toward preventing them. This analysis is for educational and research purposes only.

## License

This project is for educational purposes. Please cite appropriately if using this analysis.

## Author

Analysis conducted in November 2025 using historical data and current geopolitical assessments.

## Acknowledgments

- HCED (Historical Conflict Event Database) for comprehensive battle data
- Various open-source data providers for current military statistics

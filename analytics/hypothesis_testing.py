# analytics/hypothesis_testing.py

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Optional

def run_hypothesis_tests(df: pd.DataFrame, group_col: Optional[str] = None,
                         outcome_col: Optional[str] = None) -> Dict[str, Any]:
    """
    Run hypothesis tests. If group_col and outcome_col are provided, performs t-test/ANOVA.
    Otherwise, runs basic tests for normality, etc.
    """
    results = {}
    # Test for normality on numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        normality = {}
        for col in numeric_cols:
            sample = df[col].dropna()
            if len(sample) > 3 and len(sample) <= 5000:
                stat, p = stats.shapiro(sample)
                normality[col] = {
                    'statistic': float(stat),
                    'p_value': float(p),
                    'normal': bool(p > 0.05)  
                }
            else:
                normality[col] = {'statistic': None, 'p_value': None, 'normal': None}
        results['normality'] = normality

    # If group and outcome provided, perform group comparison
    if group_col and outcome_col and group_col in df.columns and outcome_col in df.columns:
        groups = df[group_col].dropna().unique()
        if len(groups) == 2:
            group1 = df[df[group_col] == groups[0]][outcome_col].dropna()
            group2 = df[df[group_col] == groups[1]][outcome_col].dropna()
            if len(group1) > 1 and len(group2) > 1:
                _, p_var = stats.levene(group1, group2)
                equal_var = bool(p_var > 0.05)
                t_stat, p_t = stats.ttest_ind(group1, group2, equal_var=equal_var)
                results['group_comparison'] = {
                    'group1': str(groups[0]),
                    'group2': str(groups[1]),
                    'test': 't-test',
                    'statistic': float(t_stat),
                    'p_value': float(p_t),
                    'significant': bool(p_t < 0.05)
                }
        elif len(groups) > 2:
            data_by_group = [df[df[group_col] == g][outcome_col].dropna() for g in groups]
            if all(len(g) > 1 for g in data_by_group):
                f_stat, p_anova = stats.f_oneway(*data_by_group)
                results['group_comparison'] = {
                    'groups': [str(g) for g in groups],
                    'test': 'ANOVA',
                    'statistic': float(f_stat),
                    'p_value': float(p_anova),
                    'significant': bool(p_anova < 0.05)
                }
        # Chi-square test for categorical association (if both are categorical)
        if df[group_col].dtype == 'object' and df[outcome_col].dtype == 'object':
            contingency = pd.crosstab(df[group_col], df[outcome_col])
            chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
            results['chi_square'] = {
                'chi2': float(chi2),
                'p_value': float(p_chi),
                'dof': int(dof),
                'significant': bool(p_chi < 0.05)
            }
    return results
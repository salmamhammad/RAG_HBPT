# phase5_analytics/regression.py

import pandas as pd
import statsmodels.api as sm
from typing import Dict, Any, Optional

def run_linear_regression(df: pd.DataFrame, target: str, features: Optional[list] = None) -> Dict[str, Any]:
    """
    Fit a linear regression model using statsmodels OLS.
    If features is None, uses all numeric columns except target.
    """
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    if target not in numeric_cols:
        return {'error': f'Target {target} must be numeric.'}
    if features is None:
        features = [col for col in numeric_cols if col != target]
    # Drop rows with missing values in features or target
    data = df[features + [target]].dropna()
    if data.empty:
        return {'error': 'No valid data for regression.'}
    X = data[features]
    X = sm.add_constant(X)
    y = data[target]
    model = sm.OLS(y, X).fit()
    # Extract coefficients and stats
    coef = model.params.to_dict()
    pvals = model.pvalues.to_dict()
    # Confidence intervals: get as DataFrame, convert to dict of {var: {lower, upper}}
    conf_int_df = model.conf_int()
    conf_int_dict = {}
    for var in conf_int_df.index:
        lower = conf_int_df.loc[var, 0]
        upper = conf_int_df.loc[var, 1]
        conf_int_dict[var] = {'lower': float(lower), 'upper': float(upper)}
    results = {
        'target': target,
        'features': features,
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'f_statistic': model.fvalue,
        'f_p_value': model.f_pvalue,
        'aic': model.aic,
        'bic': model.bic,
        'nobs': int(model.nobs),
        'coefficients': {k: float(v) for k, v in coef.items()},
        'p_values': {k: float(v) for k, v in pvals.items()},
        'conf_int': conf_int_dict,
        'significant_features': [k for k, v in pvals.items() if v < 0.05]
    }
    return results
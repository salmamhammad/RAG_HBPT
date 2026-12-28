# analytics/survival.py

import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from typing import Dict, Any, Optional

def run_survival_analysis(df: pd.DataFrame, time_col: str, event_col: str, features: Optional[list] = None) -> Dict[str, Any]:
    """
    Fit Kaplan-Meier and Cox proportional hazards model.
    """
    # Ensure required columns exist
    if time_col not in df.columns or event_col not in df.columns:
        return {'error': 'Time or event column not found.'}
    # Drop missing
    data = df[[time_col, event_col] + (features if features else [])].dropna()
    if data.empty:
        return {'error': 'No valid data for survival analysis.'}
    # Kaplan-Meier
    kmf = KaplanMeierFitter()
    kmf.fit(data[time_col], data[event_col])
    km_results = {
        'median_survival_time': kmf.median_survival_time_,
        'survival_function': kmf.survival_function_.to_dict(orient='list') 
    }
    # Cox regression
    if features and len(features) > 0:
        cph = CoxPHFitter()
        cph.fit(data, duration_col=time_col, event_col=event_col, show_progress=False)
        coef = cph.params_.to_dict()
        pvals = cph.summary['p'].to_dict()
        hr = cph.hazard_ratios_.to_dict()
        cox_results = {
            'coefficients': {k: float(v) for k, v in coef.items()},
            'p_values': {k: float(v) for k, v in pvals.items()},
            'hazard_ratios': {k: float(v) for k, v in hr.items()},
            'concordance': cph.concordance_index_
        }
    else:
        cox_results = None
    return {
        'kaplan_meier': km_results,
        'cox': cox_results
    }
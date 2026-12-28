# analytics/visualization.py

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io
import base64
from typing import Dict, Any

def plot_numeric_histograms(df: pd.DataFrame, cols: list = None) -> Dict[str, str]:
    """
    Generate histograms for numeric columns and return base64 encoded images.
    """
    if cols is None:
        cols = df.select_dtypes(include='number').columns.tolist()[:10]  
    images = {}
    for col in cols:
        fig, ax = plt.subplots(figsize=(6,4))
        df[col].hist(ax=ax, bins=30)
        ax.set_title(f'Histogram of {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        images[col] = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
    return images

def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """
    Generate correlation heatmap and return base64.
    """
    numeric_df = df.select_dtypes(include='number')
    if numeric_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title('Correlation Heatmap')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img

def plot_pairplot(df: pd.DataFrame, cols: list = None) -> str:
    """
    Generate pairplot for selected columns.
    """
    if cols is None:
        cols = df.select_dtypes(include='number').columns.tolist()[:5]
    if len(cols) < 2:
        return None
    sns.pairplot(df[cols])
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return img

def generate_all_plots(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate all plots and return dict with images.
    """
    plots = {}
    plots['histograms'] = plot_numeric_histograms(df)
    heatmap = plot_correlation_heatmap(df)
    if heatmap:
        plots['correlation_heatmap'] = heatmap
    pairplot_img = plot_pairplot(df)
    if pairplot_img:
        plots['pairplot'] = pairplot_img
    return plots
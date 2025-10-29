import time, webbrowser
import pandas as pd
from config import paths
from src.utils.logger import Logger

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.io import write_html, write_image

try:
    np.VisibleDeprecationWarning
except AttributeError:
    from numpy.exceptions import VisibleDeprecationWarning
    np.VisibleDeprecationWarning = VisibleDeprecationWarning

import sweetviz as sv
from autoviz.AutoViz_Class import AutoViz_Class

logger = Logger("Income Data - EDA")

def generate_sweetviz_report(df: pd.DataFrame):
    out = paths.eda / "sweetviz.html"
    r = sv.analyze(source=df, target_feat="college_gpa")
    r.show_html(str(out), open_browser=False)
    logger.info(f"Sweetviz report → {out}")
    # open it yourself if you want:
    # webbrowser.open(out.as_uri())


def generate_autoviz_report(df: pd.DataFrame):
    out_dir = paths.eda / "autoviz"
    out_dir.mkdir(parents=True, exist_ok=True)
    AV = AutoViz_Class()
    # IMPORTANT: when passing a DataFrame, set filename="" and use dfte=df
    _ = AV.AutoViz(
        filename=None,  # not a path → we pass dfte instead
        dfte=df,
        depVar="college_gpa",
        verbose=1,
        chart_format="svg",  # files saved into out_dir
        save_plot_dir=str(out_dir),
    )
    logger.info(f"AutoViz plots saved under → {out_dir}")





def corr_heatmap_interactive(
    df: pd.DataFrame,
    method: str = "pearson",  # or "spearman", "kendall"
    triangle: str = "upper",  # "upper" | "lower" | "full"
    annotate: bool = True,
    fname: str = "correlation_matrix.html",
):
    corr = df.corr(numeric_only=True, method=method)

    z = corr.to_numpy().copy()
    if triangle == "upper":
        z[np.tril_indices_from(z, k=-1)] = np.nan
    elif triangle == "lower":
        z[np.triu_indices_from(z, k=1)] = np.nan

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=corr.columns,
            y=corr.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            colorbar=dict(title="r"),
            hovertemplate="%{y} × %{x}<br>r=%{z:.2f}<extra></extra>",
            hoverongaps=False,
        )
    )

    # show numbers on the cells (like seaborn annot=True)
    if annotate:
        for i, ry in enumerate(corr.index):
            for j, cx in enumerate(corr.columns):
                val = z[i, j]
                if not (isinstance(val, float) and np.isnan(val)):
                    fig.add_annotation(
                        x=cx,
                        y=ry,
                        text=f"{val:.2f}",
                        showarrow=False,
                        font=dict(size=10, color="black"),
                    )

    fig.update_layout(
        title=f"Correlation matrix ({method})",
        xaxis=dict(tickangle=45, side="bottom"),
        yaxis=dict(autorange="reversed"),  # aligns like seaborn
        margin=dict(l=120, b=120, r=10, t=60),
        width=1000,
        height=1000,
    )

    html_path = paths.eda / fname
    write_html(fig, str(html_path), include_plotlyjs="cdn", auto_open=False)
    logger.info(f"Interactive correlation matrix → {html_path}")

    # Optional static image (needs kaleido)
    png_path = paths.eda / "correlation_matrix.png"
    write_image(fig, str(png_path), scale=2)
    logger.info(f"Static PNG saved → {png_path}")

    return fig


def run_eda(df: pd.DataFrame):
    
    logger.info(f"Starting EDA reports. DataFrame shape: {df.shape}")
    generate_sweetviz_report(df)
    generate_autoviz_report(df)
    generate_dtale_report(df)
    #corr_heatmap_interactive(df, method="pearson", triangle="upper", annotate=True)

    logger.info("EDA reports generated.")

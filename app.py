"""StayWise: NYC Airbnb price prediction and market insights."""

import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st


ROOT = Path(__file__).absolute().parent
if not (ROOT / "AB_NYC_2019.csv").exists() and (Path.cwd() / "AB_NYC_2019.csv").exists():
    ROOT = Path.cwd()
DATA_FILE = ROOT / "AB_NYC_2019.csv"
MODEL_FILE = ROOT / "final_airbnb_price_pipeline.pkl"
BACKGROUND_FILE = ROOT / "explanation_background.csv"
IMPORTANCE_FILE = ROOT / "global_shap_importance.csv"
ERROR_BAND_FILE = ROOT / "prediction_error_band.json"
TEST_FEATURES_FILE = ROOT / "X_test_processed.npz"
TEST_TARGET_FILE = ROOT / "y_test.csv"
NYC_BUILDING_PHOTO = "photo-1664353657285-95015f8da18f"
APARTMENT_PHOTO = "photo-1600607687939-ce8a6c25118c"
INTERIOR_PHOTO = "photo-1600210492486-724fe5c67fb0"
CITY_INTERIOR_PHOTO = "photo-1600566753086-00f18fb6b3ea"
PAGES = ["Home", "Price Prediction", "Market Insights", "Explainable AI", "About the Project"]
PAGE_LABELS = {
    "Home": "Home",
    "Price Prediction": "Predict",
    "Market Insights": "Insights",
    "Explainable AI": "Explain AI",
    "About the Project": "About",
}

st.set_page_config(page_title="StayWise | Airbnb Price Intelligence", page_icon="🏙️", layout="wide", initial_sidebar_state="collapsed")


def photo_url(photo_id, width, quality=76):
    """Request a browser-friendly, appropriately sized Unsplash image."""
    return f"https://images.unsplash.com/{photo_id}?auto=format&fit=crop&w={width}&q={quality}"


@st.cache_data
def load_listings():
    """Read and lightly clean the real 2019 NYC listings dataset once."""
    data = pd.read_csv(DATA_FILE)
    data = data.loc[data["price"] > 0].copy()
    data["reviews_per_month"] = data["reviews_per_month"].fillna(0)
    return data


@st.cache_resource
def load_model():
    """Load the fitted pipeline only on pages that need predictions."""
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_global_importance():
    """Load the saved global explanation summary for the Home and Explain pages."""
    return pd.read_csv(IMPORTANCE_FILE)


@st.cache_data
def load_error_band():
    """Load the saved validation error band for prediction results."""
    with ERROR_BAND_FILE.open(encoding="utf-8") as file:
        return float(json.load(file)["absolute_error_q90"])


@st.cache_resource
def load_explanation_assets():
    """Load SHAP and its background only when an individual prediction needs it."""
    from scipy import sparse

    model = load_model()
    preprocessor = model.named_steps["preprocessing"]
    background_raw = pd.read_csv(BACKGROUND_FILE)
    background = preprocessor.transform(background_raw)
    if sparse.issparse(background):
        background = background.toarray()
    names = preprocessor.get_feature_names_out()
    explainer = None
    try:
        import shap

        explainer = shap.Explainer(
            model.named_steps["model"], background, feature_names=names
        )
    except ImportError:
        pass
    return explainer, names, background


@st.cache_data
def load_test_metrics():
    """Calculate saved held-out test metrics only when the About page is opened."""
    from scipy import sparse
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    model = load_model()
    test_metrics = None
    if TEST_FEATURES_FILE.exists() and TEST_TARGET_FILE.exists():
        try:
            X_test = sparse.load_npz(TEST_FEATURES_FILE)
            y_test = pd.read_csv(TEST_TARGET_FILE).iloc[:, 0].to_numpy()
            predictions = model.named_steps["model"].predict(X_test)
            test_metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)),
                "count": int(len(y_test)),
            }
        except (OSError, ValueError, KeyError) as error:
            return {"error": str(error)}
    return test_metrics


def show_model_metrics(metrics):
    """Explain regression performance using saved, untouched test-set scores."""
    st.markdown("### How well does the model estimate?")
    if isinstance(metrics, dict) and metrics.get("error"):
        st.info(f"Saved test-set metrics could not be loaded: {metrics['error']}")
        return
    if metrics is None:
        st.info("Run the notebook from top to bottom to create the saved test-set files and show model scores here.")
        return
    scores = st.columns(3)
    scores[0].metric("Mean absolute error", f"${metrics['mae']:,.2f}", help="Average absolute difference between predicted and actual asking price. Lower is better.")
    scores[1].metric("Root mean squared error", f"${metrics['rmse']:,.2f}", help="Penalizes larger errors more strongly than MAE. Lower is better.")
    scores[2].metric("R² score", f"{metrics['r2']:.3f}", help="Share of test-set price variation explained by the model. A value closer to 1 is better.")
    st.caption(f"Measured on {metrics['count']:,} held-out test listings from the historical 2019 dataset. Regression uses MAE, RMSE, and R²—not classification accuracy. Scores describe this test split, not current market performance.")


def readable_feature_name(feature):
    """Turn one-hot and numeric model feature names into short labels."""
    name = str(feature).split("__", 1)[-1]
    category_fields = {
        "neighbourhood_group": "Borough",
        "neighbourhood": "Neighbourhood",
        "room_type": "Room type",
        "availability_level": "Availability",
    }
    for field, label in category_fields.items():
        prefix = f"{field}_"
        if name.startswith(prefix):
            return f"{label}: {name[len(prefix):]}"
    numeric_names = {
        "latitude": "Latitude", "longitude": "Longitude",
        "minimum_nights": "Minimum nights", "number_of_reviews": "Review count",
        "reviews_per_month": "Reviews per month",
        "calculated_host_listings_count": "Host listing count",
        "availability_365": "Days available per year",
    }
    return numeric_names.get(name, name.replace("_", " ").capitalize())


def feature_group_name(feature, row=None, include_value=False):
    """Map encoded features to readable input fields."""
    name=str(feature).split("__",1)[-1]
    fields={
        "neighbourhood_group":("Borough","neighbourhood_group"),
        "neighbourhood":("Neighbourhood","neighbourhood"),
        "room_type":("Room type","room_type"),
        "availability_level":("Availability band","availability_level"),
    }
    for field,(label,source) in fields.items():
        if name.startswith(f"{field}_"):
            value=str(row[source]) if include_value and row is not None else name[len(field)+1:]
            return f"{label}: {value}" if include_value else label
    numeric={
        "latitude":"Latitude","longitude":"Longitude","minimum_nights":"Minimum nights",
        "number_of_reviews":"Review count","reviews_per_month":"Reviews per month",
        "calculated_host_listings_count":"Host listing count","availability_365":"Days available per year",
    }
    return numeric.get(name,readable_feature_name(name))


def grouped_local_impacts(local,row):
    """Aggregate encoded SHAP values by the original input fields."""
    data=local.copy()
    data["Feature"]=[feature_group_name(feature,row,True) for feature in data["Feature"]]
    return data.groupby("Feature",as_index=False,sort=False)["Impact ($)"].sum()


def go_to(page):
    """Select a page from the top navigation."""
    st.session_state.page_choice = page


def open_market_for_borough(borough):
    """Open market analytics with the selected borough pre-filtered."""
    st.session_state.page_choice = "Market Insights"
    st.session_state.insights_borough = borough


def open_prediction_for_location(borough, neighbourhood):
    """Open prediction with the selected market area prefilled."""
    st.session_state.page_choice = "Price Prediction"
    st.session_state.borough_input = borough
    st.session_state.neighbourhood_input = neighbourhood


def select_prediction_location():
    """Apply a selected map point before the location widgets are rendered."""
    event = st.session_state.get("prediction_location_map")
    if event is None:
        return
    selection = getattr(event, "selection", {})
    objects = selection.get("objects", {})
    picked = objects.get("prediction_neighbourhoods", [])
    if picked:
        st.session_state.borough_input = picked[0]["neighbourhood_group"]
        st.session_state.neighbourhood_input = picked[0]["neighbourhood"]


def edit_prediction_details():
    """Return from the review screen to the property form."""
    st.session_state.property_preview_ready = False


def reset_market_filters(max_price):
    """Reset all Market Insights widgets to the complete dataset."""
    st.session_state.insights_borough = "All boroughs"
    st.session_state.insights_room = "All room types"
    st.session_state.insights_price_range = (0, int(max_price))


def select_market_section(section):
    """Select a Market Insights dashboard section from its button row."""
    st.session_state.insights_section = section


def reset_prediction():
    """Clear a saved prediction and let the form return to its defaults."""
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("comparison_result", None)
    st.session_state.pop("property_preview_ready", None)
    for key in [
        "borough_input", "neighbourhood_input",
        "room_input", "minimum_nights_input", "reviews_input", "reviews_month_input",
        "host_count_input", "availability_input",
    ]:
        st.session_state.pop(key, None)


def chart_theme(fig, dark):
    """Apply the selected color theme to a Plotly chart."""
    template = "plotly_dark" if dark else "plotly_white"
    foreground = "#F3F0E8" if dark else "#20243A"
    grid_color = "rgba(148,163,184,.16)" if dark else "#E8EBF3"
    fig.update_layout(
        template=template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)" if dark else "#FFFFFF",
        font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=12, color=foreground),
        margin=dict(l=12, r=12, t=48, b=12),
        title_font=dict(size=16),
        legend_title_text="",
        transition=dict(duration=220, easing="cubic-in-out"),
        hoverlabel=dict(
            bgcolor="#202d3b" if dark else "#FFFFFF",
            bordercolor="#19c3ae" if dark else "#625BEE",
            font=dict(color="#f3f0e8" if dark else "#20243A", size=12),
            namelength=-1,
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=grid_color, zeroline=False)
    fig.update_yaxes(showgrid=not dark, gridcolor=grid_color, zeroline=False)
    return fig


def market_chart_theme(fig, dark, height=400):
    """Style Market Insights charts like the compact dashboard previews on Home."""
    chart_theme(fig, dark)
    foreground = "#e8f1fa" if dark else "#20243A"
    muted = "#a8bacb" if dark else "#626981"
    preview_palette = ["#169f9f", "#2abeb2", "#48d6c5", "#62cbdc", "#73c9f4"]
    light_palette = ["#625BEE", "#13A8A8", "#8B7CF6", "#42B8D5", "#8493AD"]
    named_colors = {
        "manhattan": "#169f9f",
        "brooklyn": "#2abeb2",
        "queens": "#48d6c5",
        "bronx": "#62cbdc",
        "staten island": "#73c9f4",
        "entire home/apt": "#169f9f",
        "private room": "#48d6c5",
        "shared room": "#73c9f4",
        "average": "#20b9aa",
        "median": "#69c8ed",
    }
    if not dark:
        named_colors = {
            "manhattan": "#625BEE",
            "brooklyn": "#13A8A8",
            "queens": "#8B7CF6",
            "bronx": "#42B8D5",
            "staten island": "#8493AD",
            "entire home/apt": "#625BEE",
            "private room": "#13A8A8",
            "shared room": "#8B7CF6",
            "average": "#625BEE",
            "median": "#13A8A8",
        }
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#07111d" if dark else "#ffffff",
        colorway=preview_palette if dark else light_palette,
        font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13, color=foreground),
        margin=dict(l=26, r=24, t=42, b=34),
        hoverlabel=dict(
            bgcolor="#101d2d" if dark else "#ffffff",
            bordercolor="#39cdbb" if dark else "#D6DAE7",
            font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13, color=foreground),
            align="left",
            namelength=-1,
        ),
        legend=dict(
            title_text="",
            orientation="h",
            x=.5,
            y=1.08,
            xanchor="center",
            yanchor="bottom",
            bgcolor="rgba(8,18,30,.42)" if dark else "rgba(255,255,255,.92)",
            borderwidth=0,
            font=dict(size=12, color=muted),
        ),
        # These are native Plotly layout properties (supported by the installed
        # Plotly 7.2.0); styling the toolbar through app CSS is unreliable.
        modebar=dict(
            bgcolor="#0b1826" if dark else "#FFFFFF",
            color="#b8c9d8" if dark else "#626981",
            activecolor="#27d8c2" if dark else "#625BEE",
            orientation="h",
        ),
    )
    axis_color = "#c5d2de" if dark else "#626981"
    grid_color = "rgba(83,190,184,.14)" if dark else "#E8EBF3"
    fig.update_xaxes(
        tickfont=dict(size=12, color=axis_color),
        title_font=dict(size=13, color=axis_color),
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(size=12, color=axis_color),
        title_font=dict(size=13, color=axis_color),
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        automargin=True,
    )
    for index, trace in enumerate(fig.data):
        trace_name = str(getattr(trace, "name", "")).strip().casefold()
        color = named_colors.get(trace_name, preview_palette[index % len(preview_palette)])
        if trace.type == "bar":
            trace.marker.color = color
            trace.marker.cornerradius = 6
            trace.marker.line.color = color
            trace.marker.line.width = 0
        elif trace.type == "box":
            trace.line.color = color
            trace.marker.color = color
            trace.fillcolor = color + "35"
        elif trace.type == "pie":
            labels = list(trace.labels) if trace.labels is not None else []
            trace.marker.colors = [
                named_colors.get(str(label).strip().casefold(), preview_palette[i % len(preview_palette)])
                for i, label in enumerate(labels)
            ]
            trace.marker.line.color = "#07111d" if dark else "#FFFFFF"
            trace.marker.line.width = 3
    return fig


def market_plotly_config():
    """Keep the useful Plotly actions and remove less-used toolbar clutter."""
    return {
        "displayModeBar": "hover",
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": {
            "format": "png",
            "filename": "staywise-market-insights",
            "scale": 2,
        },
        "modeBarButtonsToRemove": [
            "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
            "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines",
        ],
    }


def explain_chart_theme(fig, dark=True, height=None):
    """Apply the Explainable AI page's readable, StayWise chart styling."""
    chart_theme(fig, dark)
    foreground = "#eaf3fc" if dark else "#20243A"
    muted = "#a8bacb" if dark else "#626981"
    grid = "rgba(123,177,194,.17)" if dark else "#E8EBF3"
    layout = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#07111d" if dark else "#FFFFFF",
        "font": dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13, color=foreground),
        "hoverlabel": dict(
            bgcolor="#101d2d" if dark else "#FFFFFF",
            bordercolor="#35d3bf" if dark else "#D6DAE7",
            font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13, color=foreground),
            align="left",
        ),
        "modebar": dict(
            bgcolor="#0b1826" if dark else "#FFFFFF",
            color="#b8c9d8" if dark else "#626981",
            activecolor="#27d8c2" if dark else "#625BEE",
        ),
    }
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(
        tickfont=dict(size=12, color=muted),
        title_font=dict(size=13, color=muted),
        gridcolor=grid,
        zerolinecolor=grid,
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(size=12, color=muted),
        title_font=dict(size=13, color=muted),
        gridcolor=grid,
        zerolinecolor=grid,
        automargin=True,
    )
    for trace in fig.data:
        if trace.type == "bar":
            trace.marker.cornerradius = 6
            trace.marker.line.width = 0
    return fig


def show_home_kpis(stats, dark, animate):
    """Render the real Home metrics with a one-time, reduced-motion-aware count-up."""
    bg = "#202d3b" if dark else "#ffffff"
    fg = "#f3f0e8" if dark else "#101722"
    muted = "#a3aeba" if dark else "#6b7280"
    border_color = "#344454" if dark else "#dfe4e6"
    cards = []
    for label, value, kind, icon in stats:
        if kind == "currency":
            value_markup = f'<span class="counter" data-value="{float(value)}" data-kind="currency">${float(value):,.0f}</span>'
        elif kind == "integer":
            value_markup = f'<span class="counter" data-value="{int(value)}" data-kind="integer">{int(value):,}</span>'
        else:
            value_markup = html.escape(str(value))
        cards.append(
            f'<article class="home-kpi-card"><span class="home-kpi-icon" aria-hidden="true">{html.escape(icon)}</span>'
            f'<div class="home-kpi-label">{html.escape(label)}</div>'
            f'<div class="home-kpi-value">{value_markup}</div></article>'
        )
    animation_script = """
    <script>
    (() => {
      const counters = document.querySelectorAll('.counter');
      const format = (value, kind) => kind === 'currency'
        ? '$' + Math.round(value).toLocaleString('en-US')
        : Math.round(value).toLocaleString('en-US');
      const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const animateCounter = (counter) => {
        const target = Number(counter.dataset.value);
        if (!Number.isFinite(target)) return;
        if (!ANIMATE || reduced) {
          counter.textContent = format(target, counter.dataset.kind);
          return;
        }
        counter.textContent = format(0, counter.dataset.kind);
        const duration = 680;
        let startTime;
        const tick = (time) => {
          if (startTime === undefined) startTime = time;
          const progress = Math.min((time - startTime) / duration, 1);
          const eased = 1 - Math.pow(1 - progress, 3);
          counter.textContent = format(target * eased, counter.dataset.kind);
          if (progress < 1) requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      };
      const grid = document.querySelector('.home-kpi-grid');
      if (!grid || !('IntersectionObserver' in window)) {
        counters.forEach(animateCounter);
        return;
      }
      const observer = new IntersectionObserver((entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          counters.forEach(animateCounter);
          observer.disconnect();
        }
      }, { threshold: 0.2 });
      observer.observe(grid);
    })();
    </script>
    """.replace("ANIMATE", "true" if animate else "false")
    page = f"""
    <style>
      .home-kpi-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;font-family:Arial,sans-serif;color:{fg}}}
      .home-kpi-card{{position:relative;box-sizing:border-box;min-height:112px;padding:17px 18px;background:{bg};border:1px solid {border_color};border-radius:18px;
        box-shadow:0 8px 20px #00000012;transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}}
      .home-kpi-card:hover{{transform:translateY(-2px);box-shadow:0 13px 25px #0000001a;border-color:#19c3ae55}}
      .home-kpi-icon{{position:absolute;top:14px;right:16px;display:grid;place-items:center;width:30px;height:30px;border-radius:10px;background:#19c3ae1a;color:#19c3ae;font-size:15px;font-weight:800}}
      .home-kpi-label{{font-size:11px;line-height:1.4;font-weight:750;letter-spacing:.07em;text-transform:uppercase;color:{muted}}}
      .home-kpi-value{{margin-top:12px;font-size:25px;line-height:1.2;font-weight:800;letter-spacing:-.02em;color:{fg}}}
      @media(max-width:700px){{.home-kpi-grid{{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}}.home-kpi-card{{padding:14px;min-height:88px}}.home-kpi-value{{font-size:18px}}}}
      @media(prefers-reduced-motion:reduce){{.home-kpi-grid *, .home-kpi-grid *::before, .home-kpi-grid *::after{{transition-duration:.01ms!important;transform:none!important}}}}
    </style>
    <div class="home-kpi-grid">{''.join(cards)}</div>{animation_script}
    """
    st.html(page, unsafe_allow_javascript=True)


def local_fallback_explanation(model, transformed_row, background, feature_names, count):
    """Estimate local feature sensitivity if SHAP is not installed."""
    model_step = model.named_steps["model"]
    row = np.asarray(transformed_row).reshape(1, -1)
    baseline_row = np.nanmedian(background, axis=0)
    impacts = []
    for index in range(row.shape[1]):
        changed = row.copy()
        changed[0, index] = baseline_row[index]
        impacts.append(float(model_step.predict(row)[0] - model_step.predict(changed)[0]))
    local = pd.DataFrame({"Feature": feature_names, "Impact ($)": impacts})
    local = local.reindex(local["Impact ($)"].abs().sort_values(ascending=False).index)
    return local.head(count)


# Establish navigation state before loading any model or explanation libraries.
if "page_choice" not in st.session_state:
    st.session_state.page_choice = "Home"
page = st.session_state.page_choice
st.session_state.theme_choice = "Dark"
dark = True

if dark:
    ambient = "#19c3ae20"
    page_bg, card_bg, main_text, muted_text, border = "#101722", "#202d3b", "#f3f0e8", "#a3aeba", "#344454"
    input_bg = "#101722"
    secondary_button_bg = "#202d3b"
    active_nav_bg, active_nav_text = "#263b43", "#a4f3e2"
    nav_gradient = "linear-gradient(105deg,#101722f5,#172838f5)"
    nav_text, nav_muted, nav_logo_bg, nav_logo_text = "#f5f7ff", "#9aa9bf", "#10293b", "#7de7df"
    chart_palette = ["#19C3AE", "#13A8A8", "#8B7CF6", "#42B8D5", "#8493AD", "#E5A84B", "#F08C69"]
else:
    ambient = "#625BEE12"
    page_bg, card_bg, main_text, muted_text, border = "#F7F8FC", "#FFFFFF", "#20243A", "#626981", "#E5E8F0"
    input_bg = "#ffffff"
    secondary_button_bg = "#ffffff"
    active_nav_bg, active_nav_text = "#625BEE", "#FFFFFF"
    nav_gradient = "linear-gradient(105deg,#fffffffa,#f7f8fcfa)"
    nav_text, nav_muted, nav_logo_bg, nav_logo_text = "#20243A", "#626981", "#EFEEFF", "#625BEE"
    chart_palette = ["#625BEE", "#13A8A8", "#8B7CF6", "#42B8D5", "#F08C69", "#E5A84B", "#8493AD"]

# Apply the navigation's essential styling before Streamlit renders its buttons.
st.markdown(f"""
<style>
header[data-testid="stHeader"]{{display:none!important;height:0!important;min-height:0!important}}
[data-testid="stToolbar"],[data-testid="stDecoration"]{{display:none!important}}
.stAppViewContainer>section.main,
.stAppViewContainer [data-testid="stMainBlockContainer"],
.stApp .block-container{{margin-top:0!important;padding-top:0!important}}
.st-key-top_navigation{{position:relative;isolation:isolate;z-index:20;width:100vw!important;max-width:none!important;margin-left:calc(50% - 50vw);box-sizing:border-box;padding:.65rem max(calc((100vw - 1280px)/2 + 2rem),2rem)!important;margin-bottom:1.4rem}}
.st-key-top_navigation::before{{content:"";position:absolute;z-index:-1;inset:0 auto 0 50%;width:100vw;transform:translateX(-50%);background:{nav_gradient};backdrop-filter:blur(18px);border-block:1px solid {'#ffffff16' if dark else '#E5E8F0'};box-shadow:0 12px 34px {'#03071235' if dark else '#20243A0D'}}}
.st-key-top_navigation .nav-brand{{display:flex;align-items:center;gap:12px;padding:.2rem .25rem;color:{nav_text};white-space:nowrap}}
.st-key-top_navigation .nav-logo{{display:grid;place-items:center;flex:0 0 38px;width:38px;height:38px;border:1px solid {'#79f0dd88' if dark else '#D6DAE7'};border-radius:13px;background:{nav_logo_bg};color:{nav_logo_text};font-size:1.15rem;font-weight:800;box-shadow:0 0 18px {'#19c3ae2b' if dark else '#625BEE1C'}}}
.st-key-top_navigation .nav-brand-name{{font-size:1.04rem;font-weight:800;line-height:1.1;letter-spacing:-.025em}}
.st-key-top_navigation .nav-brand-name small{{display:block;margin-top:4px;color:{nav_muted};font-size:.62rem;letter-spacing:.12em;font-weight:750}}
.st-key-top_navigation button{{min-height:2.85rem!important;padding:0 .72rem!important;border-radius:999px!important;font-size:.88rem!important;font-weight:650!important;white-space:nowrap!important;transition:all .18s ease!important}}
.st-key-top_navigation button[kind="secondary"]{{background:{'transparent' if dark else '#FFFFFF'}!important;border:1px solid {'transparent' if dark else '#E5E8F0'}!important;color:{'#b7c3d2' if dark else '#626981'}!important;box-shadow:none!important}}
.st-key-top_navigation button[kind="secondary"]:hover{{background:{'#ffffff0b' if dark else '#EFEEFF'}!important;border-color:{'#ffffff1c' if dark else '#625BEE'}!important;color:{'#fff' if dark else '#625BEE'}!important;transform:translateY(-1px)}}
.st-key-top_navigation button[kind="primary"]{{background:{active_nav_bg}!important;border:1px solid #79f0dd66!important;color:{active_nav_text}!important;box-shadow:0 4px 14px #19c3ae22!important}}
.st-key-top_navigation [data-testid="column"]:nth-child(6) button[kind="secondary"]{{background:{'transparent' if dark else '#FFFFFF'}!important;border:1px solid {'transparent' if dark else '#E5E8F0'}!important;color:{'#b7c3d2' if dark else '#626981'}!important;box-shadow:none!important}}
.st-key-top_navigation [data-testid="column"]:nth-child(6) button[kind="secondary"]:hover{{background:{'#ffffff0b' if dark else '#EFEEFF'}!important;border-color:{'#ffffff1c' if dark else '#625BEE'}!important;color:{'#fff' if dark else '#625BEE'}!important}}
@media(max-width:760px){{.st-key-top_navigation{{padding:.55rem 1rem!important}}.st-key-top_navigation [data-testid="stHorizontalBlock"]{{display:flex!important;flex-wrap:wrap!important;gap:.3rem!important}}.st-key-top_navigation [data-testid="column"]:first-child{{flex:1 0 100%!important;width:100%!important}}.st-key-top_navigation [data-testid="column"]:nth-child(n+2):nth-child(-n+6){{flex:1 1 calc(20% - .3rem)!important}}.st-key-top_navigation [data-testid="column"]:last-child{{flex:1 0 100%!important;width:100%!important}}.st-key-top_navigation button{{font-size:.72rem!important;min-height:2.55rem!important;padding:.25rem .15rem!important;white-space:normal!important;line-height:1.15!important}}}}
</style>
""", unsafe_allow_html=True)

# Top navigation, theme control and project identity.
with st.container(key="top_navigation"):
    brand_col, home_col, predict_col, market_col, explain_col, about_col = st.columns(
        [1.6, .72, .88, .92, 1.0, .76], vertical_alignment="center"
    )
    with brand_col:
        st.markdown("<div class='nav-brand'><span class='nav-logo' aria-hidden='true'>⌂</span><span class='nav-brand-name'>StayWise<small>NYC PRICE INTELLIGENCE</small></span></div>", unsafe_allow_html=True)
    for col, page_name, key in [
        (home_col, "Home", "nav_home"),
        (predict_col, "Price Prediction", "nav_prediction"),
        (market_col, "Market Insights", "nav_market"),
        (explain_col, "Explainable AI", "nav_explain"),
        (about_col, "About the Project", "nav_about"),
    ]:
        with col:
            st.button(
                PAGE_LABELS[page_name],
                key=key,
                type="primary" if st.session_state.page_choice == page_name else "secondary",
                use_container_width=True,
                on_click=go_to,
                args=(page_name,),
            )
st.markdown(f"""
<style>
 :root{{--sw-page:{page_bg};--sw-card:{card_bg};--sw-secondary:#EEF0F7;--sw-indigo-soft:#EFEEFF;--sw-cyan-soft:#E7F6F5;--sw-coral-soft:#FFF0EA;--sw-text:{main_text};--sw-muted:{muted_text};--sw-border:{border};--sw-indigo:{'#19C3AE' if dark else '#625BEE'};--sw-cyan:{'#19C3AE' if dark else '#13A8A8'};--sw-coral:{'#F28F70' if dark else '#F08C69'};--sw-midnight:#101722;--sw-slate:#182635;--sw-surface:#202D3B;--sw-teal:#19C3AE;--sw-lime:#D6FF70;--sw-ivory:#F3F0E8;--sw-steel:#8995A5;--teal:#19C3AE;--teal-dark:#117F79}}
html{{scroll-behavior:smooth}}
body,[class*="css"]{{font-family:Inter,"Aptos","Segoe UI",sans-serif}}
*{{scrollbar-color:#506272 transparent}}

.stApp,[data-testid="stAppViewContainer"]{{background:radial-gradient(ellipse at 14% 0%,{ambient},transparent 34%),{page_bg}!important;color:{main_text}!important}}
.block-container{{max-width:1360px;padding:3.35rem clamp(1rem,3.4vw,2.8rem) 4rem}}
.nav-brand{{display:flex;align-items:center;gap:10px;color:{main_text};padding:.2rem .25rem}}
.nav-logo{{width:36px;height:36px;display:inline-flex;align-items:center;justify-content:center;border-radius:12px;background:linear-gradient(145deg,#79f0dd,#19c3ae);color:#10212c;font-weight:900;font-size:1.02rem;letter-spacing:-.04em;box-shadow:0 4px 14px #19c3ae33}}
.nav-brand-name{{font-size:1.05rem;font-weight:850;letter-spacing:-.025em;white-space:nowrap}}
.nav-brand-name small{{display:block;color:{muted_text};font-size:.66rem;letter-spacing:.12em;font-weight:800;margin-top:2px}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp label,.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stWidgetLabel"] p{{color:{main_text}!important}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{{font-family:Inter,"Aptos","Segoe UI",sans-serif;letter-spacing:-.025em}}
.stApp [data-testid="stMarkdownContainer"] p{{line-height:1.65}}
.stApp [data-testid="stCaptionContainer"] p{{color:{muted_text}!important}}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="textarea"]>div{{background:{input_bg}!important;border-color:{border}!important}}
div[data-baseweb="select"] input,div[data-baseweb="input"] input{{color:{main_text}!important}}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="textarea"]>div{{transition:border-color .16s ease,box-shadow .16s ease,background-color .16s ease}}
div[data-baseweb="select"]:focus-within>div,div[data-baseweb="input"]:focus-within>div,div[data-baseweb="textarea"]:focus-within>div{{border-color:#19c3ae!important;box-shadow:0 0 0 3px #19c3ae22!important}}
div[data-testid="stForm"]{{background:{card_bg};border:1px solid {border};border-radius:20px;padding:1.4rem;box-shadow:0 12px 30px #00000012}}
.st-key-top_navigation{{position:relative;isolation:isolate;z-index:20;width:100vw!important;max-width:none!important;margin-left:calc(50% - 50vw);box-sizing:border-box;background:transparent!important;border:0!important;border-radius:0!important;padding:.65rem max(calc((100vw - 1280px)/2 + 2rem),2rem)!important;margin-bottom:1.4rem}}
.st-key-top_navigation::before{{content:"";position:absolute;z-index:-1;top:0;bottom:0;left:50%;width:100vw;max-width:none;transform:translateX(-50%);background:linear-gradient(105deg,#101722f5,#172838f5);backdrop-filter:blur(18px);border-top:1px solid #ffffff0d;border-bottom:1px solid #ffffff16;box-shadow:0 12px 34px #03071235}}
.st-key-top_navigation [data-testid="stVerticalBlock"]{{gap:.15rem}}
.st-key-top_navigation .nav-brand{{color:#f5f7ff}}
.st-key-top_navigation .nav-brand-name small{{color:#9aa9bf}}
.st-key-top_navigation .nav-logo{{border:1px solid #79f0dd;background:linear-gradient(145deg,#183b52,#10293b);color:#7de7df;box-shadow:0 0 18px #19c3ae33}}
.st-key-top_navigation button{{min-height:2.9rem!important;padding-left:.85rem!important;padding-right:.85rem!important;font-size:.9rem!important;font-weight:650!important;white-space:nowrap!important;border-radius:999px!important}}
.st-key-top_navigation button[kind="secondary"]{{background:transparent!important;border:1px solid transparent!important;color:#aab6c9!important;box-shadow:none!important}}
.st-key-top_navigation button[kind="secondary"]:hover{{background:#ffffff0b!important;border-color:#ffffff1c!important;color:#ffffff!important;transform:translateY(-1px)}}
.st-key-top_navigation button{{position:relative;letter-spacing:.01em;transition:transform .18s ease,color .18s ease,background-color .18s ease,border-color .18s ease,box-shadow .18s ease!important}}
.st-key-top_navigation button[kind="primary"]{{background:{active_nav_bg}!important;border:1px solid #79f0dd55!important;border-radius:999px!important;color:{active_nav_text}!important;box-shadow:0 4px 14px #19c3ae22!important}}
.st-key-top_navigation button[kind="primary"]::after{{content:"";position:absolute;left:28%;right:28%;bottom:-.64rem;height:2px;border-radius:3px;background:#D6FF70;box-shadow:0 0 12px #D6FF7055}}
.st-key-top_navigation button[kind="primary"]:hover{{background:#203f4b!important;border-color:#79f0dd!important;color:#ffffff!important;transform:translateY(-1px)}}
.st-key-top_navigation [data-testid="column"]:nth-child(6) button[kind="secondary"]{{background:transparent!important;border:1px solid transparent!important;color:#aab6c9!important;box-shadow:none!important}}
.st-key-top_navigation [data-testid="column"]:nth-child(6) button[kind="secondary"]:hover{{background:#ffffff0b!important;border-color:#ffffff1c!important;color:#ffffff!important;transform:translateY(-1px)}}
button[kind="primary"],div[data-testid="stFormSubmitButton"] button{{background:#19C3AE!important;border-color:#19C3AE!important;color:#10212c!important;border-radius:11px;font-weight:750;min-height:2.8rem;box-shadow:0 4px 12px #117f7922;transition:background-color .18s ease,border-color .18s ease,box-shadow .18s ease,transform .14s ease,filter .18s ease}}
button[kind="primary"]:hover,div[data-testid="stFormSubmitButton"] button:hover{{background:#0b655f!important;box-shadow:0 7px 16px #117f7935;transform:translateY(-1px);filter:brightness(1.04)}}
button[kind="primary"]:active,div[data-testid="stFormSubmitButton"] button:active{{transform:translateY(0) scale(.99);box-shadow:0 2px 6px #117f7922}}
button[kind="secondary"],.stButton>button:not([kind="primary"]){{background:{secondary_button_bg}!important;border:1px solid #19c3ae!important;color:{main_text}!important;border-radius:11px;font-weight:750;min-height:2.8rem;transition:background-color .18s ease,border-color .18s ease,color .18s ease,box-shadow .18s ease,transform .14s ease}}
button[kind="secondary"]:hover,.stButton>button:not([kind="primary"]):hover{{background:#117f79!important;border-color:#19c3ae!important;color:#ffffff!important;box-shadow:0 5px 12px #117f7924;transform:translateY(-1px)}}
button[kind="secondary"]:active,.stButton>button:not([kind="primary"]):active{{transform:translateY(0) scale(.99);box-shadow:none}}
button:disabled{{opacity:.56!important;cursor:not-allowed!important;box-shadow:none!important;transform:none!important}}
button:focus-visible,[role="radio"]:focus-visible{{outline:3px solid #19c3ae88!important;outline-offset:2px!important}}
.hero{{padding:2.7rem;border-radius:24px;color:#fff;background:radial-gradient(circle at 90% 5%,#236b68 0,transparent 34%),linear-gradient(120deg,#101722,#1f3d52);box-shadow:0 18px 46px #00000030}}
.hero h1{{color:#fff!important;font-size:clamp(2.1rem,4.5vw,3.45rem);line-height:1.08;letter-spacing:-.04em;margin:.5rem 0 1rem}}
.hero p{{color:#d1dce7!important;line-height:1.7;font-size:1rem;max-width:650px}}
.stApp [data-testid="stMarkdownContainer"] .hero h1{{color:#fff!important}}
.stApp [data-testid="stMarkdownContainer"] .hero p{{color:#d1dce7!important}}
.eyebrow{{color:#79f0dd;font-size:.72rem;font-weight:800;letter-spacing:.16em}}
.panel{{height:100%;background:{card_bg};border:1px solid {border};border-radius:18px;padding:1.25rem 1.4rem;box-shadow:0 10px 28px #00000012;transition:transform .2s cubic-bezier(.2,.7,.25,1),box-shadow .2s ease,border-color .2s ease}}
.panel:hover{{transform:translateY(-2px);box-shadow:0 14px 30px #0000001a;border-color:#19c3ae55}}
.panel h3{{margin:.2rem 0 .45rem}}
.panel p{{color:{muted_text}!important;line-height:1.6}}
.result-card{{background:linear-gradient(115deg,#117f79,#19c3ae);color:white;padding:1.6rem 1.8rem;border-radius:20px;box-shadow:0 16px 34px #117f7935;margin:.7rem 0;transition:transform .2s ease,box-shadow .2s ease}}
.result-card:hover{{transform:translateY(-2px);box-shadow:0 20px 38px #117f7940}}
.result-card-head{{display:flex;align-items:center;justify-content:space-between;gap:1rem}}
.ready-pill{{padding:.32rem .62rem;border:1px solid #d5fffa66;border-radius:999px;background:#ffffff1c;color:#fff;font-size:.72rem;font-weight:750;white-space:nowrap}}
.result-reveal{{animation:resultReveal .38s cubic-bezier(.2,.7,.25,1) both}}
@keyframes resultReveal{{from{{opacity:0;transform:translateY(10px) scale(.995)}}to{{opacity:1;transform:translateY(0) scale(1)}}}}
.result-card *{{color:#fff!important}}
.result-price{{font-size:clamp(2.4rem,5vw,3.5rem);line-height:1.1;font-weight:850;letter-spacing:-.04em;margin:.4rem 0}}
.result-label{{font-size:.76rem;font-weight:800;letter-spacing:.13em;color:#d5fffa!important}}
.result-sub{{color:#e3fffb!important;font-size:.88rem}}
.kpi-label{{font-size:.72rem;color:{muted_text};font-weight:750;letter-spacing:.06em;text-transform:uppercase}}
.kpi-value{{font-size:1.55rem;color:{main_text};font-weight:800;margin-top:.38rem}}
.section-kicker{{font-size:.72rem;color:#19c3ae;font-weight:850;letter-spacing:.15em;text-transform:uppercase}}
.home-hero{{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,.92fr);gap:clamp(1.5rem,4vw,3.5rem);align-items:center;padding:clamp(1.5rem,4vw,3rem);border:1px solid {border};border-radius:28px;background:radial-gradient(circle at 2% 0%,#117f7924,transparent 35%),linear-gradient(135deg,{card_bg},#101827);box-shadow:0 24px 60px #03071232;margin-bottom:1.1rem}}
.hero-actions{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}}
.hero-actions button{{width:100%!important}}
.st-key-home_hero>[data-testid="stVerticalBlock"]{{gap:0}}
.st-key-home_hero .stButton{{animation:heroEnter .3s .04s cubic-bezier(.2,.7,.25,1) both}}
.home-hero-copy{{padding:.5rem 0;animation:heroEnter .3s cubic-bezier(.2,.7,.25,1) both}}
.home-hero-copy h1{{max-width:700px;font-size:clamp(2.6rem,5.5vw,5.2rem);line-height:.99;letter-spacing:-.065em;font-weight:850;margin:1rem 0 1.15rem;color:{main_text}!important}}
.home-hero-copy h1 span{{color:#79f0dd}}
.home-hero-copy p{{max-width:620px;color:{muted_text}!important;font-size:1.03rem;line-height:1.75}}
.home-hero-visual{{position:relative;min-height:420px;overflow:hidden;border:1px solid #ffffff2e;border-radius:24px;background:#15283a;box-shadow:0 24px 48px #00000035;animation:heroEnter .34s .05s cubic-bezier(.2,.7,.25,1) both}}
.home-hero-image{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 55%;opacity:.82;animation:heroPhotoDrift 18s ease-in-out infinite alternate}}
.home-hero-visual:after{{content:"";position:absolute;inset:0;background:linear-gradient(180deg,rgba(7,17,30,.04) 15%,rgba(7,17,30,.68) 100%)}}
.hero-market-card{{position:absolute;z-index:1;right:1rem;bottom:1rem;width:min(340px,calc(100% - 2rem));padding:1rem 1.1rem;border:1px solid #ffffff40;border-radius:18px;background:#101827d9;color:white;backdrop-filter:blur(15px);box-shadow:0 16px 35px #00000035}}
.hero-market-title{{display:flex;justify-content:space-between;gap:.7rem;align-items:center;color:#f8fafc;font-size:.83rem;font-weight:800}}
.hero-market-title span:last-child{{color:#D6FF70;font-size:.65rem;letter-spacing:.08em;text-transform:uppercase}}
.hero-market-rows{{display:grid;gap:.5rem;margin-top:.85rem}}
.hero-market-row{{display:grid;grid-template-columns:minmax(75px,1fr) 1.5fr auto;gap:.6rem;align-items:center;font-size:.68rem;color:#dbe5ee}}
.hero-market-track{{height:5px;overflow:hidden;border-radius:99px;background:#ffffff1c}}
.hero-market-track i{{display:block;height:100%;border-radius:inherit;background:linear-gradient(90deg,#79f0dd,#60a5fa)}}
.hero-market-row b{{font-size:.68rem;color:white}}
.scroll-hint{{display:flex;justify-content:center;align-items:center;gap:.6rem;color:{muted_text};font-size:.76rem;letter-spacing:.08em;margin:.9rem 0 1.5rem}}
.scroll-hint span{{width:1px;height:24px;background:#19c3ae;display:inline-block}}
.scroll-section{{padding:2.2rem 0 1rem;scroll-margin-top:90px}}
.home-section-intro{{margin-bottom:1.25rem}}
.home-section-intro p{{max-width:680px;color:{muted_text}!important;line-height:1.7}}
.workflow-card{{height:100%;min-height:180px;padding:1.2rem 1.35rem;border-top:1px solid {border};border-radius:0;background:transparent;transition:border-color .22s ease,transform .22s ease}}
.workflow-card:hover{{transform:translateY(-2px);border-color:#19C3AE}}
.workflow-icon{{display:grid;place-items:center;width:42px;height:42px;margin-bottom:1rem;border-radius:14px;background:#19c3ae1a;color:#79f0dd;font-size:1.15rem}}
.workflow-number{{color:#19c3ae;font-size:.68rem;font-weight:850;letter-spacing:.14em}}
.workflow-card h3{{margin:.45rem 0;font-size:1.25rem}}
.workflow-card p{{color:{muted_text}!important;line-height:1.65;margin-bottom:0}}
.feature-row{{display:grid;grid-template-columns:1fr 1fr;gap:clamp(1.2rem,4vw,3.5rem);align-items:center;padding:2.6rem 0;border-bottom:1px solid {border}}}
.feature-row:last-child{{border-bottom:0}}
.feature-copy{{padding:clamp(.5rem,2vw,1.5rem)}}
.feature-copy h3{{font-size:clamp(1.8rem,3vw,2.7rem);letter-spacing:-.045em;margin:.45rem 0}}
.feature-copy p{{color:{muted_text}!important;line-height:1.75;max-width:520px}}
.feature-visual{{min-height:290px;padding:1.15rem;border:1px solid {border};border-radius:22px;background:{card_bg};box-shadow:0 14px 32px #00000012;transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease}}
.feature-visual:hover{{transform:translateY(-3px);border-color:#19c3ae88;box-shadow:0 20px 38px #0000001a}}
.feature-visual-title{{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin-bottom:1rem;color:{main_text};font-size:.8rem;font-weight:800}}
.feature-visual-title span:last-child{{color:{muted_text};font-size:.65rem;font-weight:650}}
.input-preview{{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}}
.input-preview-item{{padding:.75rem .85rem;border:1px solid {border};border-radius:13px;background:{page_bg}}}
.input-preview-item small{{display:block;color:{muted_text};font-size:.65rem;margin-bottom:.35rem}}
.input-preview-item b{{color:{main_text};font-size:.78rem}}
.feature-step-label{{margin-top:1rem;padding-top:.85rem;border-top:1px solid {border};color:{muted_text};font-size:.68rem}}
.borough-grid{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.75rem}}
div[class*="st-key-borough_preview_"]{{padding:.85rem;border:1px solid {border};border-radius:18px;background:{card_bg};transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease}}
div[class*="st-key-borough_preview_"]:hover{{transform:translateY(-3px);border-color:#19c3aeaa;box-shadow:0 12px 25px #19c3ae14}}
div[class*="st-key-borough_preview_"] button{{width:100%;min-height:2.7rem!important;border-radius:999px!important;padding:.35rem .5rem!important;font-size:.78rem!important}}
.borough-price{{margin-top:.6rem;color:{main_text};font-size:1.12rem;font-weight:820;text-align:center}}
.borough-note{{color:{muted_text};font-size:.62rem;text-align:center;margin-top:.15rem}}
.st-key-home_footer{{padding:2rem 0 1rem;border-top:1px solid {border};margin-top:3rem}}
.home-footer-brand{{color:{main_text};font-size:1rem;font-weight:850}}
.st-key-home_footer p{{max-width:500px;color:{muted_text}!important;font-size:.78rem;line-height:1.6;margin:.45rem 0}}
.st-key-home_footer button{{min-height:2.35rem!important;padding:.25rem .45rem!important;border-radius:999px!important;font-size:.72rem!important}}
.home-copyright{{padding-top:1rem;border-top:1px solid {border};color:{muted_text};font-size:.68rem}}
@keyframes heroEnter{{from{{opacity:0;transform:translateY(14px)}}to{{opacity:1;transform:translateY(0)}}}}
@keyframes heroPhotoDrift{{from{{transform:scale(1.01)}}to{{transform:scale(1.02)}}}}
.section-heading{{display:flex;justify-content:space-between;align-items:flex-end;gap:2rem;margin-bottom:1.3rem}}
.section-heading h2{{font-size:clamp(1.8rem,3.7vw,3.1rem);font-weight:780;letter-spacing:-.045em;line-height:1.08;margin:.35rem 0;color:{main_text}!important}}
.section-heading p{{max-width:450px;color:{muted_text}!important;line-height:1.7;margin-bottom:.25rem}}
.market-feature{{display:grid;grid-template-columns:.85fr 1.15fr;gap:1.2rem;align-items:stretch}}
.market-copy{{padding:clamp(1.5rem,3vw,2.5rem);border-radius:22px;background:{card_bg};border:1px solid {border};display:flex;flex-direction:column;justify-content:space-between;min-height:320px}}
.st-key-home_market_chart{{background:{card_bg};border:1px solid {border};border-radius:22px;padding:1rem;min-height:320px;box-shadow:0 12px 32px #0000000c}}
.market-copy h3{{font-size:1.65rem;letter-spacing:-.035em;line-height:1.18;margin:.8rem 0}}
.market-copy p{{color:{muted_text}!important;line-height:1.7}}
.market-chart{{padding:1rem;border-radius:22px;background:{card_bg};border:1px solid {border};min-height:320px;box-shadow:0 12px 32px #0000000c}}
.photo-story{{display:grid;grid-template-columns:1.05fr .95fr;gap:1.3rem;align-items:center;margin:2rem 0}}
.photo-story img,.photo-tile img{{width:100%;display:block;object-fit:cover}}
.photo-story-image{{position:relative;min-height:390px;overflow:hidden;border-radius:22px;background:#263748}}
.photo-story-image img{{position:absolute;inset:0;height:100%;transition:transform .32s cubic-bezier(.2,.7,.25,1)}}
.photo-story-image:hover img,.photo-tile:hover img{{transform:scale(1.035)}}
.image-caption{{position:absolute;left:1rem;bottom:1rem;padding:.45rem .7rem;border-radius:9px;background:#101722ba;color:#fff;font-size:.7rem;backdrop-filter:blur(10px)}}
.photo-story-copy{{padding:clamp(1.2rem,3vw,2.6rem)}}
.photo-story-copy h2{{font-size:clamp(2rem,4vw,3.6rem);line-height:1.04;letter-spacing:-.05em;margin:.7rem 0 1rem}}
.photo-story-copy p{{color:{muted_text}!important;line-height:1.75}}
.feature-list{{list-style:none;padding:0;margin:1.4rem 0 0}}
.feature-list li{{padding:.7rem 0;border-top:1px solid {border};color:{main_text};font-weight:650}}
.feature-list li span{{color:#19c3ae;font-size:.78rem;margin-right:.65rem}}
.photo-grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem}}
.photo-tile{{overflow:hidden;border:1px solid {border};border-radius:18px;background:{card_bg};transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease}}
.photo-tile:hover{{transform:translateY(-4px);box-shadow:0 16px 34px #0000001c;border-color:#19c3ae66}}
.photo-tile img{{height:220px;transition:transform .32s cubic-bezier(.2,.7,.25,1)}}
.photo-tile-copy{{padding:1rem 1.1rem 1.2rem}}
.photo-tile-copy h3{{margin:.1rem 0 .4rem;font-size:1.05rem}}
.photo-tile-copy p{{color:{muted_text}!important;font-size:.88rem;line-height:1.55;margin:0}}
.how-step{{height:100%;padding:1.3rem 1.4rem;border-top:1px solid {border};transition:border-color .2s ease,transform .2s ease}}
.how-step:hover{{border-color:#19c3ae;transform:translateY(-3px)}}
.how-step .step-no{{font-size:.72rem;color:#19c3ae;font-weight:850;letter-spacing:.15em}}
.editorial-note{{color:{muted_text};font-size:.72rem;line-height:1.5;margin-top:.8rem}}
.final-cta{{position:relative;overflow:hidden;margin:3rem 0 1rem;padding:clamp(2rem,5vw,4rem);border-radius:26px;background:radial-gradient(circle at 90% 10%,#287e75 0,transparent 30%),linear-gradient(115deg,#101722,#203b50);color:white}}
.final-cta h2{{max-width:720px;color:white!important;font-size:clamp(2.2rem,4.5vw,4rem);line-height:1.02;letter-spacing:-.05em;margin:.7rem 0 1rem}}
.final-cta p{{max-width:600px;color:#d6e2e9!important;line-height:1.65}}
.prediction-header{{display:flex;justify-content:space-between;align-items:flex-end;gap:1.5rem;padding:1.5rem 0 1.2rem}}
.prediction-header h1{{font-size:clamp(2rem,4vw,3rem);line-height:1.04;letter-spacing:-.045em;margin:.35rem 0 .55rem}}
.prediction-header p{{max-width:690px;color:{muted_text}!important;line-height:1.65;margin:0}}
.prediction-data-badge{{flex:none;padding:.55rem .8rem;border:1px solid {border};border-radius:999px;background:{card_bg};color:{muted_text};font-size:.72rem;font-weight:750}}
.st-key-prediction_form_panel{{background:{card_bg};border:1px solid {border};border-radius:22px;padding:1rem 1.2rem;box-shadow:0 12px 32px #00000012}}
.st-key-prediction_form_panel [data-testid="stForm"]{{padding:1rem .15rem .4rem;border:0;border-radius:0;background:transparent;box-shadow:none}}
.st-key-prediction_form_panel [data-testid="stForm"] [data-testid="stMarkdownContainer"] h4{{margin:1.2rem 0 .55rem;padding-bottom:.65rem;border-bottom:1px solid {border};font-size:1.05rem;font-weight:760;letter-spacing:-.015em;line-height:1.35}}
.st-key-prediction_form_panel [data-testid="stForm"] [data-testid="stCaptionContainer"] p{{margin:.1rem 0 .75rem;font-size:.78rem;line-height:1.55}}
.st-key-prediction_aside{{position:relative;padding:1.2rem;border:1px solid {border};border-radius:20px;background:{card_bg};box-shadow:0 10px 28px #00000010}}
.prediction-aside-kicker{{color:#19c3ae;font-size:.68rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}}
.prediction-aside h3{{margin:.55rem 0;font-size:1.1rem}}
.prediction-aside p{{color:{muted_text}!important;font-size:.82rem;line-height:1.65}}
.prediction-aside-step{{display:flex;gap:.7rem;align-items:flex-start;margin-top:.8rem;padding-top:.75rem;border-top:1px solid {border};color:{main_text};font-size:.77rem;line-height:1.5}}
.prediction-aside-step b{{display:grid;place-items:center;flex:none;width:23px;height:23px;border-radius:50%;background:#19c3ae1a;color:#19c3ae;font-size:.68rem}}
.prediction-empty{{margin-top:.9rem;padding:1rem;border-radius:15px;background:{page_bg};border:1px dashed {border}}}
.prediction-empty strong{{display:block;color:{main_text};font-size:.82rem}}
.prediction-empty span{{display:block;margin-top:.3rem;color:{muted_text};font-size:.75rem;line-height:1.5}}
.st-key-prediction_result_panel{{margin-top:1.8rem;padding-top:.2rem}}
.st-key-prediction_result_panel h3{{letter-spacing:-.025em}}
.st-key-prediction_page .result-card{{margin:.5rem 0 1rem}}
.st-key-prediction_page [data-testid="stPlotlyChart"]{{padding:.4rem;border:1px solid {border};border-radius:18px;background:{card_bg}}}
.st-key-prediction_result_panel [data-testid="stExpander"]{{margin:.9rem 0 0;border:1px solid {border}!important;border-radius:16px!important;background:linear-gradient(115deg,{card_bg},#19c3ae08)!important;overflow:hidden;transition:border-color .18s ease,box-shadow .18s ease}}
.st-key-prediction_result_panel [data-testid="stExpander"]:hover{{border-color:#19c3ae88!important;box-shadow:0 8px 22px #00000012}}
.st-key-prediction_result_panel [data-testid="stExpander"] summary{{min-height:3.4rem;padding:.15rem 1rem!important;color:{main_text}!important;font-weight:750!important;letter-spacing:-.01em}}
.st-key-prediction_result_panel [data-testid="stExpander"] summary:hover{{color:#19c3ae!important;background:#19c3ae0a!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] summary svg{{color:#19c3ae!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{padding:0 1rem 1rem!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stForm"]{{margin-top:.35rem;padding:1rem!important;border:1px solid {border};border-radius:14px;background:{page_bg};box-shadow:none}}
@media(max-width:900px){{.prediction-header{{align-items:flex-start;flex-direction:column}}.prediction-data-badge{{align-self:flex-start}}.st-key-prediction_aside{{position:static;margin-top:1rem}}}}
@media(max-width:760px){{.st-key-prediction_page,.st-key-prediction_form_panel{{width:100%;max-width:100%;min-width:0;box-sizing:border-box}}.st-key-prediction_page [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))!important;align-items:start;gap:.65rem!important;width:100%;max-width:100%;box-sizing:border-box}}.st-key-prediction_page [data-testid="column"]{{width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}.st-key-prediction_form_panel{{padding:.85rem}}.st-key-prediction_form_panel [data-testid="stForm"]{{padding:.5rem 0}}.prediction-header{{padding:1rem 0}}.st-key-prediction_result_panel .result-card{{padding:1.1rem;border-radius:17px}}}}
@media(max-width:520px){{.st-key-prediction_page [data-testid="column"]{{min-width:0!important;width:auto!important}}.st-key-prediction_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}.result-card-head{{align-items:flex-start;flex-direction:column}}}}
@media(prefers-reduced-motion:reduce){{.st-key-prediction_page *, .st-key-prediction_page *::before,.st-key-prediction_page *::after{{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important;transform:none!important}}}}

.market-header{{display:flex;justify-content:space-between;align-items:flex-end;gap:1.5rem;padding:.5rem 0 1rem}}
.market-header h1{{font-size:clamp(1.9rem,3.6vw,2.65rem);line-height:1.08;letter-spacing:-.04em;margin:.35rem 0 .5rem;color:{main_text}!important}}
.market-header p{{max-width:700px;margin:0;color:{muted_text}!important;font-size:.93rem;line-height:1.65}}
.market-header-badge{{flex:none;padding:.55rem .8rem;border:1px solid {border};border-radius:999px;background:{card_bg};color:{muted_text};font-size:.7rem;font-weight:750;white-space:nowrap}}
.st-key-market_filter_panel{{margin:.2rem 0 1.1rem;padding:1rem 1.1rem .4rem;border:1px solid {border};border-radius:18px;background:{card_bg};box-shadow:0 10px 28px #00000010}}
.st-key-market_insights_page [data-testid="stMetric"]{{min-height:102px;transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}}
.st-key-market_insights_page [data-testid="stMetric"]:hover{{transform:translateY(-2px);border-color:#19c3ae77;box-shadow:0 12px 24px #00000012}}
.market-section-title{{margin:1.15rem 0 .2rem;font-size:1.12rem;font-weight:800;letter-spacing:-.02em;color:{main_text}}}
.market-section-note{{margin:.1rem 0 .8rem;color:{muted_text};font-size:.77rem;line-height:1.55}}
.market-insight-card{{height:100%;min-height:128px;padding:1rem;border:1px solid {border};border-radius:17px;background:{card_bg};box-shadow:0 8px 22px #0000000d;transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}}
.market-insight-card:hover{{transform:translateY(-2px);border-color:#19c3ae77;box-shadow:0 13px 26px #00000012}}
.market-insight-label{{color:{muted_text};font-size:.66rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase}}
.market-insight-value{{margin:.55rem 0 .25rem;color:{main_text};font-size:1rem;font-weight:800;line-height:1.35;overflow-wrap:anywhere}}
.market-insight-detail{{color:{muted_text};font-size:.73rem;line-height:1.5}}
.st-key-market_map_card{{padding:1rem;border:1px solid {border};border-radius:20px;background:{card_bg};box-shadow:0 12px 28px #00000010}}
.st-key-market_map_card [data-testid="stDeckGlJsonChart"]{{border-radius:14px;overflow:hidden}}
.st-key-market_insights_page [data-testid="stPlotlyChart"]{{min-width:0;max-width:100%}}
.st-key-market_insights_page button[role="tab"]{{font-weight:700}}
.st-key-market_insights_page [data-testid="stRadio"] [role="radiogroup"]{{display:flex;flex-wrap:wrap;gap:.4rem}}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"]{{padding:.45rem .8rem;border:1px solid {border};border-radius:999px;background:{card_bg};color:{muted_text};font-size:.78rem;font-weight:700;transition:background-color .16s ease,border-color .16s ease,color .16s ease}}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"][aria-checked="true"]{{border-color:#19c3ae;background:#19c3ae1a;color:{main_text}}}
.st-key-market_section_tabs{{width:100%;max-width:980px;margin:.9rem auto 1.15rem!important}}
.st-key-market_insights_page [data-testid="stButton"] button{{min-height:3rem!important;padding:.55rem 1.15rem!important;border-radius:999px!important;font-size:.94rem!important;font-weight:720!important;white-space:nowrap!important;transition:transform .18s ease,box-shadow .18s ease,background .18s ease!important}}
.st-key-market_insights_page [data-testid="stButton"] button:hover{{transform:translateY(-2px)!important}}
.st-key-market_insights_page [data-testid="stButton"] button[kind="primary"]{{border:1px solid #66f2de!important;background:linear-gradient(110deg,#0ea99b,#20cdb5)!important;color:#f4fffd!important;box-shadow:0 8px 22px #04aa9830,inset 0 1px #ffffff50!important}}
.st-key-market_insights_page [data-testid="stButton"] button[kind="secondary"]{{border:1px solid #35d3bf!important;background:linear-gradient(145deg,#142437,#0e1b2a)!important;color:#c5d6e4!important;box-shadow:0 5px 15px #02070e20!important}}

@media(max-width:900px){{.market-header{{align-items:flex-start;flex-direction:column}}.market-header-badge{{align-self:flex-start}}}}
@media(max-width:760px){{.st-key-market_insights_page,.st-key-market_filter_panel{{width:100%;max-width:100%;min-width:0;box-sizing:border-box}}.st-key-market_insights_page [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr))!important;align-items:start;gap:.7rem!important;width:100%;max-width:100%;box-sizing:border-box}}.st-key-market_insights_page [data-testid="column"]{{width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}.st-key-market_filter_panel{{padding:.8rem .85rem .2rem}}.market-header{{padding:.5rem 0 .9rem}}.market-insight-card{{min-height:108px}}}}
@media(max-width:520px){{.st-key-market_insights_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}.st-key-market_insights_page [data-testid="column"]{{min-width:0!important;width:auto!important}}.market-header-badge{{white-space:normal}}.st-key-market_map_card{{padding:.55rem}}}}
@media(prefers-reduced-motion:reduce){{.st-key-market_insights_page *, .st-key-market_insights_page *::before,.st-key-market_insights_page *::after{{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important;transform:none!important}}}}

.explain-header{{position:relative;isolation:isolate;display:grid;grid-template-columns:minmax(0,1.15fr) minmax(280px,.85fr);align-items:center;gap:clamp(1.2rem,3vw,2.5rem);margin:.15rem 0 1.15rem;padding:clamp(1.25rem,2.7vw,2.1rem);border:1px solid #8bdedb31;border-radius:25px;background:radial-gradient(ellipse at 2% 0%,#19c3ae1d,transparent 38%),linear-gradient(135deg,#101e30,#0b1523 76%);box-shadow:0 20px 48px #02070e40,inset 0 1px #ffffff0a;overflow:hidden}}
.explain-header::after{{content:"";position:absolute;z-index:-1;right:26%;top:-80px;width:230px;height:230px;border-radius:50%;background:#20d7c510;filter:blur(3px);pointer-events:none}}
.explain-header h1{{font-size:clamp(2.4rem,4.2vw,3.35rem);line-height:1.02;letter-spacing:-.055em;margin:.42rem 0 .62rem;color:#f4f8ff!important}}
.explain-header p{{max-width:650px;margin:0;color:#b9cad9!important;font-size:1rem;line-height:1.65}}
.explain-header-badge{{padding:.55rem .8rem;border:1px solid {border};border-radius:999px;background:{card_bg};color:{muted_text};font-size:.7rem;font-weight:750}}
.st-key-explainable_page{{width:100%;max-width:100%;min-width:0}}
.st-key-explainable_page [data-testid="stMetric"]{{min-height:88px;transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}}
.st-key-explainable_page [data-testid="stMetric"]:hover{{transform:translateY(-2px);border-color:#19c3ae77;box-shadow:0 12px 24px #00000012}}
.st-key-explainable_page [data-testid="stPlotlyChart"]{{min-width:0;max-width:100%;padding:.3rem!important;border:1px solid #9bdbea24!important;border-radius:18px!important;background:#07111dc4!important;box-shadow:inset 0 1px #ffffff08,0 14px 34px #02070e2e!important;overflow:hidden!important}}
.explain-section-title{{margin:1.45rem 0 .25rem;font-size:1.38rem;font-weight:820;letter-spacing:-.035em;color:{main_text}}}
.explain-section-note{{margin:.1rem 0 .9rem;color:{muted_text};font-size:.92rem;line-height:1.6}}
.explain-reason-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem;margin:.85rem 0}}
.explain-reason{{position:relative;min-width:0;padding:1.15rem;border:1px solid #93d8de27;border-radius:18px;background:linear-gradient(145deg,#101f31,#0a1523);box-shadow:0 12px 28px #02070e35,inset 0 1px #ffffff08;transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease;animation:factorReveal .3s cubic-bezier(.2,.7,.25,1) both}}
.explain-reason.is-up{{border-top:2px solid #23d1b7}}
.explain-reason.is-down{{border-top:2px solid #f28f70}}
.explain-reason.is-approx{{border-top:2px solid #78bde8}}
.explain-reason:first-child{{box-shadow:0 12px 28px #02070e35,inset 0 1px #ffffff08}}
.explain-reason:nth-child(2){{animation-delay:.04s}}
.explain-reason:nth-child(3){{animation-delay:.08s}}
@keyframes factorReveal{{from{{opacity:0;transform:translateY(6px)}}to{{opacity:1;transform:translateY(0)}}}}
.explain-reason:hover{{transform:translateY(-3px);border-color:#49d8c574;box-shadow:0 18px 36px #02070e45,0 0 22px #31e6d012}}
.explain-reason-label{{display:inline-flex;align-items:center;gap:.42rem;font-size:.74rem;font-weight:820;letter-spacing:.08em;text-transform:uppercase;color:#9eb2c5}}
.explain-reason-value{{margin:.62rem 0 .32rem;font-size:1.12rem;font-weight:800;line-height:1.35;color:#edf6ff;overflow-wrap:anywhere}}
.explain-reason-detail{{font-size:.88rem;line-height:1.55;color:#a9bacb}}
.explain-empty{{display:grid;grid-template-columns:78px minmax(0,1fr);align-items:center;gap:1.15rem;max-width:930px;margin:.3rem auto .85rem;padding:clamp(1.1rem,2.5vw,1.6rem);border:1px solid #72dbd13d;border-radius:21px;background:radial-gradient(ellipse at 0% 0%,#19c3ae18,transparent 40%),linear-gradient(145deg,#112135,#0a1523);box-shadow:0 18px 42px #02070e42,inset 0 1px #ffffff0b}}
.explain-empty-icon{{display:grid;place-items:center;width:72px;height:72px;border:1px solid #45d9c466;border-radius:21px;background:linear-gradient(145deg,#183d4a,#0b2130);color:#7cf0df;box-shadow:0 0 28px #19c3ae1c,inset 0 1px #ffffff13}}
.explain-empty-icon svg{{width:36px;height:36px;fill:none;stroke:currentColor;stroke-width:1.65;stroke-linecap:round;stroke-linejoin:round}}
.explain-empty h2{{margin:.25rem 0 .38rem;color:#f2f7ff;font-size:clamp(1.2rem,2.1vw,1.55rem);line-height:1.25;letter-spacing:-.025em}}
.explain-empty p{{max-width:690px;margin:0;color:#b3c4d4;font-size:.96rem;line-height:1.6}}
.explain-empty-note{{display:inline-flex;margin-top:.62rem;padding:.3rem .55rem;border:1px solid #39ccb62e;border-radius:999px;background:#19c3ae0d;color:#82e8dc;font-size:.78rem;font-weight:680}}
.st-key-explain_empty_state{{max-width:980px;margin:0 auto 1.1rem}}
.st-key-explain_start_prediction button{{width:100%!important;min-height:3.25rem!important;border:1px solid #66f2de!important;border-radius:999px!important;background:linear-gradient(110deg,#0ea99b,#20cdb5)!important;color:#f4fffd!important;font-size:1rem!important;font-weight:780!important;box-shadow:0 10px 26px #04aa9835,inset 0 1px #ffffff50!important;transition:transform .2s ease,box-shadow .2s ease,filter .2s ease!important}}
.st-key-explain_start_prediction button:hover{{transform:translateY(-2px)!important;filter:brightness(1.08)!important;box-shadow:0 14px 32px #04aa984b,0 0 22px #28dfc522!important}}
@media(max-width:900px){{.explain-header{{grid-template-columns:minmax(0,1fr) minmax(250px,.78fr);gap:1.1rem}}.explain-reason-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:760px){{.st-key-explainable_page [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr))!important;gap:.7rem!important;max-width:100%;box-sizing:border-box}}.st-key-explainable_page [data-testid="column"]{{width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}}}
@media(max-width:760px){{.explain-header{{grid-template-columns:minmax(0,1fr);gap:1rem;padding:1.25rem}}.explain-feature-art{{width:100%;max-width:none!important}}.explain-feature-grid{{grid-template-columns:repeat(4,minmax(0,1fr))}}.explain-feature-item{{justify-content:center;flex-direction:column;gap:.35rem;text-align:center;min-height:68px}}}}
@media(max-width:520px){{.st-key-explainable_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}.st-key-explainable_page [data-testid="column"]{{min-width:0!important;width:auto!important}}.explain-header{{padding:1.1rem;border-radius:20px}}.explain-header h1{{font-size:2.25rem}}.explain-feature-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.explain-feature-item{{flex-direction:row;justify-content:flex-start;min-height:48px;text-align:left}}.explain-empty{{grid-template-columns:1fr;gap:.8rem;padding:1.1rem}}.explain-empty-icon{{width:58px;height:58px;border-radius:17px}}.explain-reason-grid{{grid-template-columns:1fr}}}}
@media(prefers-reduced-motion:reduce){{.st-key-explainable_page *, .st-key-explainable_page *::before,.st-key-explainable_page *::after{{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important;transform:none!important}}}}

.st-key-about_hero_group{{position:relative;isolation:isolate;overflow:hidden;margin:0 0 2rem;padding:clamp(1.35rem,3vw,2.6rem);border:1px solid {border};border-radius:28px;background:radial-gradient(circle at 3% 0%,#19c3ae1b,transparent 32%),linear-gradient(135deg,{card_bg},#101827);box-shadow:0 22px 55px #03071222}}
.st-key-about_hero_group [data-testid="stVerticalBlock"]{{gap:.55rem}}
.st-key-about_hero_group .about-hero{{padding:0;border:0;border-radius:0;background:transparent;box-shadow:none;overflow:visible}}
.st-key-about_hero_group [data-testid="stHorizontalBlock"]{{max-width:620px;gap:.8rem!important;margin-top:.1rem}}
.st-key-about_hero_group [data-testid="column"]{{min-width:0!important}}
.st-key-about_hero_group button{{min-height:3rem!important;border-radius:999px!important}}
.about-hero{{display:grid;grid-template-columns:minmax(0,1fr) minmax(340px,.92fr);gap:clamp(1.5rem,4vw,3.2rem);align-items:center;padding:clamp(1.5rem,4vw,3.2rem);border:1px solid {border};border-radius:28px;background:radial-gradient(circle at 3% 0%,#19c3ae1b,transparent 32%),linear-gradient(135deg,{card_bg},#101827);box-shadow:0 22px 55px #03071222;overflow:hidden}}
.about-hero-copy{{position:relative;z-index:1}}
.about-eyebrow{{display:inline-flex;align-items:center;gap:.5rem;padding:.42rem .65rem;border:1px solid #19c3ae44;border-radius:999px;background:#19c3ae11;color:#19c3ae;font-size:.67rem;font-weight:850;letter-spacing:.11em;text-transform:uppercase}}
.about-hero h1{{max-width:660px;margin:1rem 0 .85rem;font-size:clamp(2.8rem,5.6vw,5rem);font-weight:850;line-height:.98;letter-spacing:-.065em;color:{main_text}!important}}
.about-hero h1 span{{color:#79f0dd}}
.about-hero p{{max-width:610px;color:{muted_text}!important;font-size:1rem;line-height:1.75}}
.about-hero-art{{position:relative;min-width:0;padding:.6rem;border:1px solid #ffffff24;border-radius:24px;background:linear-gradient(145deg,#0e2538,#17394b);box-shadow:0 20px 42px #00000030;animation:aboutEnter .3s .04s cubic-bezier(.2,.7,.25,1) both}}
.about-hero-art img{{display:block;width:100%;height:380px;max-height:420px;object-fit:cover;border-radius:18px;transition:transform .65s cubic-bezier(.2,.7,.25,1),filter .4s ease}}
.about-hero-art:hover img{{transform:scale(1.025);filter:saturate(1.08)}}
.about-hero-art::after{{content:"";position:absolute;inset:.6rem;border-radius:18px;background:linear-gradient(180deg,#07111a00 42%,#07111a99 100%);pointer-events:none}}
.about-art-label{{position:absolute;z-index:2;right:1rem;bottom:1rem;padding:.55rem .75rem;border:1px solid #ffffff35;border-radius:12px;background:#0e1a2be8;color:#e7f7f4;font-size:.68rem;font-weight:750;backdrop-filter:blur(12px)}}
.about-hero-actions{{display:flex;flex-wrap:wrap;gap:.75rem;margin-top:1.3rem}}
.about-section{{position:relative;padding:3rem 0 .8rem;scroll-margin-top:90px}}
.about-section{{padding:2.5rem 0 .5rem;scroll-margin-top:90px}}
.about-section-head{{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;margin-bottom:1.1rem}}
.about-section-head h2{{margin:.25rem 0 .2rem;font-size:clamp(1.5rem,3vw,2.2rem);font-weight:820;line-height:1.12;letter-spacing:-.04em;color:{main_text}!important}}
.about-section-head p{{max-width:570px;margin:0;color:{muted_text}!important;font-size:.83rem;line-height:1.6}}
.about-card-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem}}
.about-card{{height:100%;padding:1.1rem 1.15rem;border:1px solid {border};border-radius:18px;background:{card_bg};box-shadow:0 8px 22px #0000000c;transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease}}
.about-card:hover{{transform:translateY(-3px);border-color:#19c3ae77;box-shadow:0 14px 28px #00000014}}
.about-card-mark{{display:grid;place-items:center;width:38px;height:38px;margin-bottom:.8rem;border:1px solid #19c3ae33;border-radius:13px;background:#19c3ae15;color:#19c3ae;font-size:.78rem;font-weight:850}}
.about-card h3{{margin:.1rem 0 .45rem;font-size:1rem;font-weight:800;letter-spacing:-.015em;color:{main_text}}}
.about-card p{{margin:0;color:{muted_text};font-size:.79rem;line-height:1.65}}
.about-solution-grid{{position:relative;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}}
.about-solution-grid::before{{content:"";position:absolute;left:16.5%;right:16.5%;top:2.35rem;height:1px;background:linear-gradient(90deg,#1fd4bb77,#8de8f555,#1fd4bb77);pointer-events:none}}
.about-solution-card{{position:relative;z-index:1;display:flex;min-height:245px;flex-direction:column;padding:1.35rem;border:1px solid #96d9e526;border-radius:22px;background:radial-gradient(ellipse at 100% 0%,#19c3ae12,transparent 50%),linear-gradient(145deg,#102034,#0b1624);box-shadow:0 14px 34px #02070e33,inset 0 1px #ffffff09;transition:transform .24s cubic-bezier(.2,.7,.25,1),border-color .24s ease,box-shadow .24s ease}}
.about-solution-card:hover{{transform:translateY(-5px);border-color:#32d9c477;box-shadow:0 22px 42px #02070e47,0 0 24px #19c3ae11}}
.about-solution-icon{{display:grid;place-items:center;width:52px;height:52px;margin:0 0 1.1rem;border:1px solid #36d9c653;border-radius:17px;background:linear-gradient(145deg,#19c3ae20,#1b9eb112);color:#77efdf;box-shadow:inset 0 1px #ffffff14,0 8px 22px #03101a55}}
.about-solution-icon svg{{width:25px;height:25px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}}
.about-solution-card h3{{margin:.35rem 0 .55rem;font-size:1.22rem;font-weight:820;color:#eff7ff}}
.about-solution-card p{{flex:1;margin:0;color:#afc2d3;font-size:.92rem;line-height:1.68}}
.about-solution-kicker{{color:#72e6d7;font-size:.74rem;font-weight:850;letter-spacing:.12em;text-transform:uppercase}}
.about-timeline{{position:relative;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.85rem;counter-reset:step;margin:.35rem 0 0}}
.about-timeline::before{{content:"";position:absolute;top:1.1rem;left:5%;right:5%;height:2px;background:linear-gradient(90deg,#20d2b8,#45bfc9,#79e7dc);opacity:.55}}
.about-step{{position:relative;min-height:205px;padding:1.1rem .95rem;border:1px solid #8cd8df24;border-top:2px solid #31d5bf;border-radius:17px;background:linear-gradient(155deg,#112237,#0a1522);box-shadow:0 13px 27px #02070e2b}}
.about-step-number{{position:relative;z-index:1;display:grid;place-items:center;width:39px;height:39px;margin:-.05rem 0 1rem;border:1px solid #3bd8c477;border-radius:50%;background:#102b38;color:#8af1e2;font-size:.7rem;font-weight:850;letter-spacing:.04em;box-shadow:0 0 0 6px #0c1927}}
.about-step h3{{margin:.3rem 0 .45rem;font-size:1rem;font-weight:800;color:#eff7ff}}
.about-step p{{margin:0;color:#a9bdcf;font-size:.84rem;line-height:1.62}}
.about-tech-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}}
.about-tech-card{{display:flex;min-height:145px;gap:.8rem;padding:1rem;border:1px solid #8cd8df27;border-radius:18px;background:radial-gradient(ellipse at 0% 0%,#19c3ae12,transparent 48%),linear-gradient(145deg,#112136,#0b1623);box-shadow:0 12px 28px #02070e2b;transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease}}
.about-tech-card:hover{{transform:translateY(-3px);border-color:#35d7c576;box-shadow:0 18px 34px #02070e44,0 0 20px #19c3ae10}}
.about-tech-icon{{display:grid;place-items:center;flex:none;width:38px;height:38px;border:1px solid #36d9c64c;border-radius:12px;background:#19c3ae13;color:#7cebdd;font-size:.77rem;font-weight:850;letter-spacing:-.04em}}
.about-tech-card h3{{margin:.08rem 0 .3rem;color:#eff7ff;font-size:.95rem;font-weight:800}}
.about-tech-card p{{margin:0;color:#a9bdcf;font-size:.79rem;line-height:1.55}}
.st-key-about_page [data-testid="stExpander"]{{margin:.75rem 0;border:1px solid {border}!important;border-radius:16px!important;background:linear-gradient(110deg,{card_bg},#19c3ae08)!important;overflow:hidden;transition:border-color .18s ease,box-shadow .18s ease}}
.st-key-about_page [data-testid="stExpander"]:hover{{border-color:#19c3ae88!important;box-shadow:0 8px 22px #00000012}}
.st-key-about_page [data-testid="stExpander"] summary{{min-height:3.35rem;padding:.15rem 1rem!important;color:{main_text}!important;font-weight:750!important;letter-spacing:-.01em}}
.st-key-about_page [data-testid="stExpander"] summary:hover{{color:#19c3ae!important;background:#19c3ae0a!important}}
.st-key-about_page [data-testid="stExpander"] summary svg{{color:#19c3ae!important}}
.st-key-about_page [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{padding:0 1rem 1rem!important}}
.about-data-band{{padding:1.35rem 1.5rem;border:1px solid #8bdedb32;border-radius:22px;background:radial-gradient(ellipse at 2% 0%,#19c3ae17,transparent 38%),linear-gradient(120deg,#112237,#0b1623);box-shadow:0 16px 38px #02070e35,inset 0 1px #ffffff09}}
.about-data-topline{{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;margin-bottom:.8rem}}
.about-data-topline h3{{margin:0;color:#eff7ff;font-size:1.25rem;font-weight:800}}
.about-data-topline p{{margin:.4rem 0 0;color:#afc2d3;font-size:.9rem;line-height:1.6}}
.about-data-source{{flex:none;padding:.5rem .72rem;border:1px solid #31d4bf40;border-radius:999px;background:#19c3ae0d;color:#75e8da;font-size:.69rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase}}
.st-key-about_page [data-testid="stMetric"]{{min-height:142px!important;padding:1.25rem!important;border:1px solid #8cd8df2c!important;border-radius:20px!important;background:radial-gradient(ellipse at 100% 0%,#19c3ae13,transparent 52%),linear-gradient(145deg,#112136,#0a1522)!important;box-shadow:0 16px 34px #02070e38,inset 0 1px #ffffff08!important;transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease!important}}
.st-key-about_page [data-testid="stMetric"]:hover{{transform:translateY(-4px)!important;border-color:#38d8c57a!important;box-shadow:0 22px 40px #02070e48,0 0 22px #19c3ae12!important}}
.st-key-about_page [data-testid="stMetricLabel"]{{color:#a9bdcf!important;font-size:.9rem!important;font-weight:700!important}}
.st-key-about_page [data-testid="stMetricValue"]{{color:#83efdf!important;font-size:clamp(1.8rem,3vw,2.5rem)!important;font-weight:850!important;line-height:1.15!important;font-variant-numeric:tabular-nums}}
.about-data-footnote{{margin:.6rem 0 1.4rem;padding:.8rem 1rem;border-left:3px solid #31d5bf;border-radius:0 12px 12px 0;background:#0b192780;color:#a9bdcf;font-size:.86rem;line-height:1.6}}
.st-key-about_page .about-tech-grid{{grid-template-columns:repeat(5,minmax(0,1fr))}}
.st-key-about_page .about-step-number{{white-space:nowrap;font-variant-numeric:tabular-nums}}
.st-key-about_hero_group [data-testid="stHorizontalBlock"]{{max-width:510px!important;gap:.9rem!important;margin-top:.35rem!important}}
.st-key-about_hero_group button{{min-height:3.25rem!important;padding:.55rem 1.1rem!important;border:1px solid #38d8c477!important;border-radius:999px!important;background:linear-gradient(145deg,#12273a,#0c1a29)!important;color:#e9f7ff!important;font-size:.95rem!important;font-weight:740!important;box-shadow:0 10px 24px #02070e38,inset 0 1px #ffffff0b!important;transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease,background .2s ease!important}}
.st-key-about_hero_group button[kind="primary"]{{border-color:#75f4e2!important;background:linear-gradient(110deg,#0ea99b,#20cdb5)!important;color:#f4fffd!important;box-shadow:0 11px 27px #04aa9835,inset 0 1px #ffffff58!important}}
.st-key-about_hero_group button:hover{{transform:translateY(-2px)!important;border-color:#7af3e2!important;box-shadow:0 16px 30px #02070e50,0 0 22px #19c3ae18!important}}
.st-key-about_page .about-section-head p{{max-width:620px!important;color:#a9bdcf!important;font-size:.92rem!important;line-height:1.65!important}}
.st-key-about_page [data-testid="stExpander"]{{margin:1rem 0!important;border:1px solid #8bd8e32e!important;border-radius:19px!important;background:linear-gradient(135deg,#101f31,#0a1522)!important;box-shadow:0 14px 34px #02070e2d!important;transition:border-color .2s ease,box-shadow .2s ease,transform .2s ease!important}}
.st-key-about_page [data-testid="stExpander"]:hover{{transform:translateY(-1px);border-color:#43d8c477!important;box-shadow:0 19px 40px #02070e40,0 0 22px #19c3ae0d!important}}
.st-key-about_page [data-testid="stExpander"] summary{{min-height:3.8rem!important;padding:.4rem 1.15rem!important;color:#eff7ff!important;font-size:1.02rem!important;font-weight:790!important}}
.st-key-about_page [data-testid="stExpander"] summary svg{{color:#71e7d9!important}}
.st-key-about_page [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{padding:.25rem 1.15rem 1.25rem!important}}
.st-key-about_footer{{margin-top:2.2rem!important;padding:1.35rem!important;border:1px solid #8bd8e32b!important;border-radius:24px!important;background:radial-gradient(ellipse at 0% 0%,#19c3ae12,transparent 38%),linear-gradient(145deg,#0f1d2e,#09131f)!important;box-shadow:0 22px 52px #02070e45,inset 0 1px #ffffff08!important}}
.st-key-about_footer [data-testid="stVerticalBlock"]{{gap:.55rem!important}}
.about-footer-shell{{display:grid;grid-template-columns:minmax(200px,auto) minmax(0,1fr);gap:.45rem 1.5rem;align-items:center;padding:.35rem .15rem .9rem}}
.about-footer-brand{{display:flex;align-items:center;gap:.8rem}}
.about-footer-mark{{display:grid;place-items:center;width:48px;height:48px;border:1px solid #5ce7d67a;border-radius:16px;background:linear-gradient(145deg,#123344,#0d2430);color:#8af2e3;font-size:1.18rem;font-weight:900;box-shadow:0 0 22px #19c3ae16,inset 0 1px #ffffff14}}
.about-footer-brand strong,.about-footer-brand span{{display:block}}
.about-footer-brand .about-footer-mark{{display:grid!important;place-items:center!important;flex:0 0 48px!important;width:48px!important;min-width:48px!important;height:48px!important;line-height:1!important;text-align:center!important;padding:0!important}}
.about-footer-brand div{{min-width:0}}
.about-footer-brand strong{{color:#f1f8ff;font-size:1.2rem;font-weight:850;letter-spacing:-.035em}}
.about-footer-brand div span{{margin-top:.13rem;color:#83a2b8;font-size:.64rem;font-weight:820;letter-spacing:.13em}}
.about-footer-shell p{{max-width:710px;min-width:0;margin:0;color:#afc2d3;font-size:.9rem;line-height:1.65;overflow-wrap:anywhere}}
.about-footer-meta{{grid-column:1/-1;display:flex;justify-content:space-between;gap:.8rem;margin-top:.65rem;padding-top:.75rem;border-top:1px solid #91d6df20;color:#829bad;font-size:.78rem}}
.st-key-about_footer [data-testid="stHorizontalBlock"]{{gap:.55rem!important}}
.st-key-about_footer button{{min-height:2.65rem!important;border:1px solid #84d4db28!important;border-radius:999px!important;background:#0b1a2a!important;color:#bed1e0!important;font-size:.86rem!important;font-weight:700!important;transition:transform .18s ease,border-color .18s ease,color .18s ease,background .18s ease!important}}
.st-key-about_footer button:hover{{transform:translateY(-2px)!important;border-color:#44d7c180!important;background:#11283a!important;color:#8af2e3!important}}
@media(max-width:1100px){{.st-key-about_page .about-tech-grid{{grid-template-columns:repeat(4,minmax(0,1fr))}}}}
@media(max-width:960px){{.about-footer-shell{{grid-template-columns:1fr}}.about-footer-meta{{grid-column:auto}}.st-key-about_page .about-tech-grid{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
@media(max-width:760px){{.about-hero-art img{{height:300px}}.about-timeline::before{{display:none}}.st-key-about_page .about-tech-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.st-key-about_footer [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr))!important;gap:.5rem!important}}.st-key-about_footer [data-testid="column"]{{width:auto!important;min-width:0!important}}}}
@media(max-width:520px){{.about-hero-art img{{height:235px}}.about-solution-grid::before{{display:none}}.st-key-about_page .about-tech-grid{{grid-template-columns:1fr}}.about-footer-meta{{flex-direction:column}}.st-key-about_footer [data-testid="stHorizontalBlock"]{{grid-template-columns:repeat(2,minmax(0,1fr))!important}}.st-key-about_footer button{{font-size:.78rem!important;padding:.35rem .3rem!important}}}}
.about-mission{{display:grid;grid-template-columns:.85fr 1.15fr;gap:1.5rem;align-items:center;margin:2.5rem 0 1rem;padding:clamp(1.4rem,3vw,2.3rem);border-radius:22px;background:linear-gradient(115deg,#0e2538,#173d50);box-shadow:0 16px 36px #03071222}}
.about-mission h2{{margin:.4rem 0;font-size:clamp(1.5rem,3vw,2.2rem);line-height:1.1;letter-spacing:-.04em;color:#f8fafc}}
.about-mission p{{margin:0;color:#d3e2eb;font-size:.88rem;line-height:1.75}}
.about-cta{{display:flex;justify-content:space-between;align-items:center;gap:1.2rem;margin:1rem 0 1.8rem;padding:clamp(1.2rem,3vw,2rem);border:1px solid {border};border-radius:21px;background:{card_bg};box-shadow:0 12px 30px #0000000d}}
.about-cta h2{{margin:0 0 .4rem;color:{main_text};font-size:clamp(1.2rem,2.5vw,1.75rem);line-height:1.2;letter-spacing:-.03em}}
.about-cta p{{margin:0;color:{muted_text};font-size:.8rem;line-height:1.6}}
.about-cta-actions{{display:flex;flex-wrap:wrap;gap:.65rem;flex:none}}
.about-reveal{{animation:aboutEnter .3s cubic-bezier(.2,.7,.25,1) both}}
@keyframes aboutEnter{{from{{opacity:0;transform:translateY(10px)}}to{{opacity:1;transform:translateY(0)}}}}
@supports(animation-timeline:view()){{.st-key-about_page .about-reveal{{animation:aboutEnter .3s cubic-bezier(.2,.7,.25,1) both;animation-timeline:view();animation-range:entry 0% entry 24%}}}}
@media(max-width:960px){{.about-hero{{grid-template-columns:1fr 1fr;padding:1.5rem}}.about-timeline{{grid-template-columns:repeat(3,minmax(0,1fr))}}.about-tech-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media(max-width:760px){{.st-key-about_page [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr))!important;gap:.7rem!important;max-width:100%;box-sizing:border-box}}.st-key-about_page [data-testid="column"]{{width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}.about-hero{{grid-template-columns:1fr;padding:1.15rem;border-radius:21px}}.about-hero-art{{max-width:560px;margin:0 auto}}.about-section{{padding-top:1.8rem}}.about-section-head{{display:block}}.about-section-head p{{margin-top:.35rem}}.about-card-grid,.about-solution-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.about-timeline{{grid-template-columns:repeat(2,minmax(0,1fr))}}.about-mission{{grid-template-columns:1fr}}.about-cta{{align-items:flex-start;flex-direction:column}}}}
@media(max-width:520px){{.st-key-about_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}.st-key-about_page [data-testid="column"]{{min-width:0!important;width:auto!important}}.about-hero h1{{font-size:clamp(2.35rem,12vw,3.3rem)}}.about-card-grid,.about-solution-grid,.about-timeline,.about-tech-grid{{grid-template-columns:1fr}}.about-step{{min-height:0}}.about-data-topline{{flex-direction:column}}.about-data-source{{align-self:flex-start}}.about-cta-actions{{width:100%}}.about-cta-actions .stButton,.about-hero-actions .stButton{{width:100%}}}}
@media(prefers-reduced-motion:reduce){{.st-key-about_page *, .st-key-about_page *::before,.st-key-about_page *::after{{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important;transform:none!important}}}}


/* Readability and warmth pass */
.stApp{{font-size:16px}}
.stApp [data-testid="stMarkdownContainer"] p{{font-size:1rem;line-height:1.72}}
.stApp [data-testid="stCaptionContainer"] p{{font-size:.9rem!important;line-height:1.6!important}}
.stApp [data-testid="stWidgetLabel"] p,.stApp label{{font-size:.96rem!important;line-height:1.45}}
.stApp input,.stApp textarea,.stApp [data-baseweb="select"]{{font-size:1rem!important}}
.stApp h1{{font-size:clamp(2.35rem,4.4vw,3.45rem)}}
.stApp h2{{font-size:clamp(1.65rem,3vw,2.35rem)}}
.stApp h3{{font-size:1.3rem}}
.section-kicker,.eyebrow,.about-eyebrow,.about-section-kicker{{font-size:.82rem!important;letter-spacing:.11em}}
.kpi-label,.result-label,.prediction-aside-kicker,.about-data-source,.about-solution-kicker{{font-size:.82rem!important}}
.ready-pill,.prediction-data-badge,.market-header-badge,.explain-header-badge,.about-art-label{{font-size:.82rem!important}}
.hero-market-title{{font-size:.95rem}}
.hero-market-title span:last-child{{font-size:.78rem}}
.hero-market-row,.hero-market-row b{{font-size:.82rem}}
.scroll-hint,.workflow-number,.feature-step-label,.borough-note,.editorial-note,.home-copyright{{font-size:.82rem!important}}
.feature-visual-title,.input-preview-item b{{font-size:.92rem}}
.feature-visual-title span:last-child,.input-preview-item small{{font-size:.82rem}}
.st-key-home_footer p,.st-key-home_footer button{{font-size:.88rem!important}}
.st-key-prediction_form_panel [data-testid="stCaptionContainer"] p,.prediction-aside p,.prediction-aside-step,
.prediction-empty strong,.prediction-empty span,.market-section-note,.market-insight-label,.market-insight-detail,
.explain-section-note,.explain-reason-label,.explain-reason-detail,.about-section-head p,.about-card p,
.about-solution-card p,.about-step p,.about-tech-group h3,.about-tech-tag,.about-data-topline p,
.about-mission p,.about-cta p{{font-size:max(.9rem, 14px)!important;line-height:1.65}}
.about-step-number,.about-card-mark{{font-size:.84rem!important}}
.st-key-top_navigation button{{font-size:.98rem!important}}
.page-header-art{{position:relative;flex:none;width:230px;height:132px;overflow:hidden;border:1px solid #ffffff35;border-radius:22px;background:#172b3b;box-shadow:0 16px 38px #03071230;animation:heroEnter .65s .12s cubic-bezier(.2,.7,.25,1) both}}
.page-header-art img{{width:100%;height:100%;display:block;object-fit:cover;opacity:.84;transition:transform .65s cubic-bezier(.2,.7,.25,1),opacity .3s ease}}
.page-header-art:hover img{{transform:scale(1.06);opacity:1}}
.page-header-art::after{{content:"";position:absolute;inset:30% 0 0;background:linear-gradient(transparent,#101722dd)}}
.page-header-art span{{position:absolute;z-index:1;left:.8rem;bottom:.65rem;color:#f3f0e8;font-size:.8rem;font-weight:800;letter-spacing:.06em;text-shadow:0 1px 7px #000}}
.explain-feature-art{{width:min(100%,310px);padding:1rem;border:1px solid {border};border-radius:22px;background:linear-gradient(145deg,{card_bg},#142437);box-shadow:0 16px 38px #03071224;animation:heroEnter .65s .12s cubic-bezier(.2,.7,.25,1) both}}
.explain-feature-art-head{{display:flex;align-items:center;gap:.55rem;margin:0 0 .8rem;color:{main_text};font-size:.8rem;font-weight:750}}
.explain-feature-art-head i{{width:8px;height:8px;border-radius:50%;background:#19c3ae;box-shadow:0 0 0 4px #19c3ae20}}
.explain-feature-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem}}
.explain-feature-item{{display:flex;align-items:center;gap:.6rem;min-height:48px;padding:.55rem .65rem;border:1px solid {border};border-radius:13px;background:{page_bg};color:{muted_text};font-size:.75rem;font-weight:650}}
.explain-feature-item svg{{width:18px;height:18px;flex:none;color:#19c3ae;stroke:currentColor;fill:none;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}}
.st-key-prediction_page,.st-key-market_insights_page,.st-key-explainable_page{{animation:pageWarmIn .3s cubic-bezier(.2,.7,.25,1) both}}
@keyframes pageWarmIn{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:translateY(0)}}}}
.stApp [data-testid="stMetric"]{{transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}}
.stApp [data-testid="stMetric"]:hover{{transform:translateY(-2px);border-color:#19c3ae88;box-shadow:0 12px 28px #19c3ae16}}
@media(max-width:900px){{.page-header-art{{width:min(100%,420px);height:150px}}}}
@media(max-width:760px){{
 .stApp [data-testid="stMarkdownContainer"] p{{font-size:.98rem}}
 .stApp [data-testid="stCaptionContainer"] p{{font-size:.88rem!important}}
 .st-key-top_navigation button{{font-size:.84rem!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(n+2):nth-child(-n+6){{flex:1 1 calc(33.333% - .3rem)!important}}
 .page-header-art{{width:100%;height:145px}}
 .home-hero-copy p{{font-size:1.05rem}}
}}
@media(prefers-reduced-motion:reduce){{.page-header-art img,.stApp [data-testid="stMetric"]{{transition:none!important}}}}

[data-testid="stMetric"]{{background:{card_bg};border:1px solid {border};border-radius:16px;padding:.9rem 1rem;box-shadow:0 8px 20px #0000000b}}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"],[data-testid="stMetricDelta"]{{color:{main_text}!important}}
[data-testid="stAlert"]{{border-radius:12px;transition:border-color .18s ease,background-color .18s ease}}
[data-testid="stSpinner"]{{color:#19c3ae}}
[data-baseweb="popover"]{{color:#101722!important}}
@media(max-width:900px){{.home-hero{{grid-template-columns:minmax(0,1fr)}}.st-key-home_hero{{padding:1.4rem}}.home-hero-visual{{min-height:360px}}.feature-row{{grid-template-columns:1fr}}.borough-grid{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
@media(max-width:820px){{.market-feature,.photo-story{{grid-template-columns:1fr}}.section-heading{{display:block}}.photo-grid{{grid-template-columns:1fr 1fr}}}}
@media(max-width:760px){{.block-container{{padding:4rem 1rem 2rem}}.hero{{padding:1.5rem}}.home-hero{{padding:1rem;border-radius:20px}}.hero-actions{{gap:.65rem}}.home-hero-copy h1{{font-size:clamp(2.5rem,11vw,4rem)}}.home-hero-visual{{min-height:320px;border-radius:18px}}.hero-market-card{{right:.7rem;bottom:.7rem;padding:.8rem}}.nav-brand-name small{{font-size:.45rem}}.st-key-top_navigation{{padding:.55rem 1rem!important}}.st-key-top_navigation [data-testid="stHorizontalBlock"]{{display:flex!important;flex-wrap:wrap!important;gap:.3rem!important}}.st-key-top_navigation [data-testid="column"]{{min-width:0!important;width:auto!important}}.st-key-top_navigation [data-testid="column"]:first-child{{flex:1 0 100%!important;width:100%!important}}.st-key-top_navigation [data-testid="column"]:nth-child(n+2):nth-child(-n+6){{flex:1 1 calc(20% - .3rem)!important}}.st-key-top_navigation [data-testid="column"]:last-child{{flex:1 0 100%!important;width:100%!important}}.st-key-top_navigation button{{font-size:.72rem!important;min-height:2.55rem!important;padding:.25rem .15rem!important;white-space:normal!important;line-height:1.15!important}}.market-feature,.photo-story,.feature-row{{grid-template-columns:1fr}}.feature-row{{padding:1.8rem 0;gap:1rem}}.feature-copy{{padding:.2rem}}.feature-visual{{min-height:260px;padding:.8rem}}.input-preview{{gap:.5rem}}.input-preview-item{{padding:.65rem}}.borough-grid{{grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem}}div[class*="st-key-borough_preview_"]{{padding:.55rem}}div[class*="st-key-borough_preview_"] button{{font-size:.68rem!important}}.photo-grid{{grid-template-columns:1fr}}.photo-tile img{{height:240px}}.photo-story-image{{min-height:290px}}}}
@supports(animation-timeline:view()){{.home-reveal{{animation:sectionReveal .3s cubic-bezier(.2,.7,.25,1) both;animation-timeline:view();animation-range:entry 0% entry 28%}}@keyframes sectionReveal{{from{{opacity:.4;transform:translateY(14px)}}to{{opacity:1;transform:translateY(0)}}}}}}
@supports(animation-timeline:view()){{
 [data-testid="stPlotlyChart"],[data-testid="stDeckGlJsonChart"]{{animation:scrollChartReveal .55s cubic-bezier(.2,.7,.25,1) both;animation-timeline:view();animation-range:entry 0% entry 32%}}
 .st-key-market_insights_page [data-testid="stMetric"],.st-key-explainable_page [data-testid="stMetric"],.st-key-prediction_result_panel [data-testid="stMetric"]{{animation:scrollCardReveal .38s cubic-bezier(.2,.7,.25,1) both;animation-timeline:view();animation-range:entry 0% entry 26%}}
 .stApp [data-testid="stMainBlockContainer"] h1,.stApp [data-testid="stMainBlockContainer"] h2,.stApp [data-testid="stMainBlockContainer"] h3{{animation:scrollHeadingReveal .32s cubic-bezier(.2,.7,.25,1) both;animation-timeline:view();animation-range:entry 0% entry 30%}}
 @keyframes scrollChartReveal{{from{{clip-path:inset(100% 0 0 0 round 12px);opacity:.2;transform:translateY(8px)}}to{{clip-path:inset(0 0 0 0 round 12px);opacity:1;transform:translateY(0)}}}}
 @keyframes scrollCardReveal{{from{{opacity:.4;transform:translateY(8px)}}to{{opacity:1;transform:translateY(0)}}}}
 @keyframes scrollHeadingReveal{{from{{opacity:.15;transform:translateY(10px)}}to{{opacity:1;transform:translateY(0)}}}}
}}
.st-key-home_sticky_story{{margin:1.5rem 0 2.5rem}}
.st-key-home_sticky_story [data-testid="stHorizontalBlock"]{{align-items:stretch!important;gap:clamp(1.2rem,3vw,2.5rem)!important}}
.st-key-home_sticky_visual{{position:sticky;top:1.2rem;align-self:flex-start;z-index:2}}
.st-key-home_sticky_visual>[data-testid="stVerticalBlock"]{{gap:.65rem;padding:1.1rem;border:1px solid {border};border-radius:20px;background:linear-gradient(145deg,{card_bg},#19c3ae0a);box-shadow:0 16px 38px #0307121c}}
.home-sticky-heading{{display:flex;justify-content:space-between;align-items:center;gap:.7rem;color:{main_text};font-size:1rem;font-weight:800}}
.home-sticky-heading span:last-child{{padding:.3rem .55rem;border:1px solid #19c3ae44;border-radius:999px;background:#19c3ae12;color:#19c3ae;font-size:.64rem;font-weight:800;letter-spacing:.06em}}
.home-sticky-note{{color:{muted_text};font-size:.78rem;line-height:1.5}}
.st-key-home_sticky_story [class*="st-key-home_story_step_"]>[data-testid="stVerticalBlock"]{{min-height:58vh;justify-content:center;padding:clamp(1.15rem,2.5vw,2rem);border:1px solid {border};border-radius:20px;background:linear-gradient(145deg,{card_bg},#19c3ae08);box-shadow:0 12px 30px #03071212}}
.home-story-step{{padding:.2rem 0 .8rem}}
.home-story-index{{color:#19c3ae;font-size:.72rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}}
.home-story-step h3{{margin:.55rem 0 .65rem;color:{main_text};font-size:clamp(1.5rem,2.4vw,2rem);line-height:1.12;letter-spacing:-.035em}}
.home-story-step p{{max-width:520px;margin:0;color:{muted_text};font-size:.95rem;line-height:1.75}}
.st-key-home_story_step_market>[data-testid="stVerticalBlock"]{{background:linear-gradient(145deg,{card_bg},#426b8a12)!important}}
.st-key-home_story_step_explain>[data-testid="stVerticalBlock"]{{background:linear-gradient(145deg,{card_bg},#19c3ae0c)!important}}
@media(max-width:900px){{.st-key-home_sticky_visual{{position:static}}.st-key-home_sticky_story [class*="st-key-home_story_step_"]>[data-testid="stVerticalBlock"]{{min-height:42vh}}}}
@media(max-width:760px){{.st-key-home_sticky_story [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important}}.st-key-home_sticky_story [data-testid="column"]{{width:auto!important;min-width:0!important}}.st-key-home_sticky_story [class*="st-key-home_story_step_"]>[data-testid="stVerticalBlock"]{{min-height:0;padding:1rem}}}}
@media(max-width:760px){{.st-key-about_hero_group{{padding:1.15rem;border-radius:22px;margin-bottom:1.6rem}}.st-key-about_hero_group [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:.65rem!important}}.st-key-about_hero_group [data-testid="column"]{{width:auto!important;min-width:0!important}}.st-key-about_hero_group button{{padding:.35rem .5rem!important;font-size:.86rem!important}}}}
@media(prefers-reduced-motion:reduce){{*,*::before,*::after{{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important;transform:none!important}}}}
@media(max-width:760px){{
 .nav-brand-name small{{font-size:.58rem!important}}
 .st-key-top_navigation button{{font-size:.82rem!important;line-height:1.2!important}}
 div[class*="st-key-borough_preview_"] button{{font-size:.82rem!important}}
 .st-key-home_footer p{{font-size:.9rem!important}}
}}

/* STAYWISE CINEMATIC SYSTEM */
:root{{--sw-night:#070d18;--sw-deep:#0b1423;--sw-glass:#101d30d9;--sw-line:#a5d8e522;--sw-cyan:#31e6d0;--sw-blue:#5ca8ff;--sw-ice:#eaf4ff;--sw-muted:#a7b8ca;--sw-gold:#e8c98c}}
html{{scroll-padding-top:100px}}
.stApp,[data-testid="stAppViewContainer"]{{background:radial-gradient(ellipse at 50% -15%,#17324a 0%,transparent 42%),radial-gradient(ellipse at 0% 55%,#0d34402a,transparent 42%),{page_bg}!important}}
.block-container{{max-width:1440px;padding:2.4rem clamp(1rem,4vw,3.5rem) 5rem}}
.st-key-top_navigation{{position:sticky!important;top:0!important;margin-bottom:1rem!important;padding-top:.72rem!important;padding-bottom:.72rem!important;z-index:80!important}}
.st-key-top_navigation::before{{background:linear-gradient(100deg,#050b15f5,#0c1828f2 55%,#08101df5)!important;border-color:#a5d8e51a!important;backdrop-filter:blur(22px)!important;box-shadow:0 14px 34px #02050b50!important}}
.st-key-top_navigation button[kind="primary"]{{background:linear-gradient(120deg,#123c4d,#183a50)!important;border-color:#31e6d066!important;box-shadow:0 0 20px #31e6d01a!important;color:#c8fff5!important}}
.st-key-top_navigation button[kind="primary"]::after{{background:linear-gradient(90deg,#31e6d0,#93fbec)!important;box-shadow:0 0 15px #31e6d088!important}}
.st-key-top_navigation button[kind="secondary"]{{color:#b8c7d8!important}}
.st-key-top_navigation button[kind="secondary"]:hover{{background:#b0f8ff0c!important;border-color:#9eeeff32!important;color:#f4fbff!important}}
.stApp h1,.stApp h2,.stApp h3{{font-family:Inter,"Aptos","Segoe UI",sans-serif;letter-spacing:-.04em}}
.stApp [data-testid="stMarkdownContainer"] p{{line-height:1.72}}
.stApp div[data-baseweb="select"]>div,.stApp div[data-baseweb="input"]>div,.stApp div[data-baseweb="textarea"]>div{{border-radius:13px!important;min-height:2.9rem;transition:border-color .2s ease,box-shadow .2s ease,background-color .2s ease}}
.stApp div[data-baseweb="select"]:focus-within>div,.stApp div[data-baseweb="input"]:focus-within>div,.stApp div[data-baseweb="textarea"]:focus-within>div{{box-shadow:0 0 0 3px #31e6d01c,0 0 18px #31e6d010!important}}
.stApp button[kind="primary"],.stApp div[data-testid="stFormSubmitButton"] button{{border-radius:999px!important;background:linear-gradient(110deg,#13bda9,#33e4d2)!important;border-color:#55f3dd!important;color:#06161c!important;box-shadow:0 10px 25px #12c8b23b,inset 0 1px #ffffff55!important;font-weight:800!important;transition:transform .22s ease,box-shadow .22s ease,filter .22s ease!important}}
.stApp button[kind="primary"]:hover,.stApp div[data-testid="stFormSubmitButton"] button:hover{{transform:translateY(-2px)!important;filter:brightness(1.06);box-shadow:0 15px 30px #12c8b256,inset 0 1px #ffffff66!important}}
.stApp button[kind="secondary"]{{border-radius:999px!important;transition:transform .2s ease,border-color .2s ease,background .2s ease!important}}
.stApp button:focus-visible{{outline:2px solid #85fff0!important;outline-offset:3px!important}}
/* Premium cinematic treatment, scoped to the Home hero only */
.st-key-home_hero_shell{{position:relative!important;isolation:isolate;width:100%;max-width:100%;padding:0!important;margin:0 0 1.25rem!important;overflow:visible!important}}
.st-key-home_hero_shell>[data-testid="stVerticalBlock"]{{position:relative;gap:0!important}}
.home-hero{{position:relative;isolation:isolate;display:flex;align-items:center;min-height:clamp(540px,calc(100svh - 205px),690px);overflow:hidden;padding:clamp(2.2rem,6.5vw,5.4rem);border:1px solid #b5eaff2b;border-radius:30px;background:radial-gradient(ellipse at 80% 10%,#2dd6c51b,transparent 33%),linear-gradient(120deg,#080f1c,#0b1a2b 70%,#0a1220);box-shadow:0 30px 90px #02060d73,inset 0 1px #ffffff0d;margin:0}}
.home-hero::before{{content:"";position:absolute;inset:0;z-index:1;pointer-events:none;opacity:.19;background-image:linear-gradient(#a8e2f20d 1px,transparent 1px),linear-gradient(90deg,#a8e2f20d 1px,transparent 1px);background-size:54px 54px;mask-image:linear-gradient(90deg,#000,transparent 82%)}}
.home-hero-copy{{position:relative;z-index:2;width:min(66%,850px);max-width:850px;padding:1rem 0 5.6rem .2rem;animation:cinematicRise .82s cubic-bezier(.18,.7,.18,1) both}}
.home-hero-copy .hero-eyebrow{{display:inline-flex;align-items:center;gap:.6rem;color:#8af4e7!important;font-size:.72rem;font-weight:850;letter-spacing:.16em;padding:.58rem .82rem;border:1px solid #5ee6d031;border-radius:999px;background:#08202a85;box-shadow:inset 0 1px #ffffff0a}}
.home-hero-copy .hero-eyebrow::before{{content:"";width:7px;height:7px;border-radius:50%;background:#45eed8;box-shadow:0 0 13px #45eed8}}
.home-hero-copy h1{{max-width:860px;color:#f2f7ff!important;font-size:clamp(3.1rem,6.2vw,5.8rem);line-height:.98;letter-spacing:-.072em;font-weight:850;margin:1.5rem 0 1.15rem;text-shadow:0 8px 42px #00000042}}
.home-hero-copy h1 .hero-line{{display:block;white-space:nowrap}}
.home-hero-copy h1 .hero-word{{display:inline-block;color:#f2f7ff;text-shadow:none;animation:heroWordReveal .68s cubic-bezier(.16,.72,.18,1) both;animation-delay:var(--word-delay,0ms)}}
.home-hero-copy h1 .hero-emphasis{{color:#43e7d1;text-shadow:0 0 36px #31e6d04a}}
.home-hero-copy h1 .hero-word:nth-child(1){{--word-delay:120ms}}
.home-hero-copy h1 .hero-word:nth-child(2){{--word-delay:210ms}}
.home-hero-copy h1 .hero-word:nth-child(3){{--word-delay:300ms}}
.home-hero-copy h1 .hero-line:nth-child(2) .hero-word:nth-child(1){{--word-delay:390ms}}
.home-hero-copy h1 .hero-line:nth-child(2) .hero-word:nth-child(2){{--word-delay:480ms}}
.home-hero-copy h1 .hero-line:nth-child(2) .hero-word:nth-child(3){{--word-delay:570ms}}
.home-hero-copy p{{max-width:600px;color:#d0dbe9!important;font-size:clamp(1rem,1.25vw,1.16rem);line-height:1.78;margin:0}}
.home-hero .section-kicker{{color:#71efdf!important}}
.home-hero-visual{{position:absolute;inset:0;z-index:0;min-height:0;border:0;border-radius:inherit;background:#08111e;box-shadow:none;animation:none}}
.home-hero-image{{object-position:center 52%;opacity:.77;transform:scale(1.04);animation:heroPhotoDrift 34s cubic-bezier(.2,.55,.25,1) infinite alternate;will-change:transform}}
.home-hero-visual:after{{content:"";position:absolute;inset:0;background:linear-gradient(90deg,#070d18f5 0%,#07111bed 30%,#07111b9c 56%,#07111b42 100%),linear-gradient(0deg,#050a13ba 0%,transparent 45%,#08111b50 100%)}}
.home-hero-visual:before{{content:"";position:absolute;inset:-15%;z-index:1;pointer-events:none;background:radial-gradient(ellipse at 71% 43%,#36edd030,transparent 34%),radial-gradient(ellipse at 12% 88%,#19c3ae12,transparent 31%);animation:heroAtmosphere 11s ease-in-out infinite alternate}}
.hero-market-card{{right:clamp(1.2rem,4vw,3.3rem);bottom:1.35rem;width:min(370px,calc(100% - 2.4rem));padding:1.1rem 1.2rem;border-color:#b6f8ff40;background:linear-gradient(145deg,#0b1626db,#08111ded);backdrop-filter:blur(20px) saturate(135%);box-shadow:0 24px 70px #00000058,0 0 38px #35d9d325,inset 0 1px #ffffff12;animation:heroCardFloat 6s ease-in-out infinite}}
.hero-market-title span:first-child{{font-size:.88rem;letter-spacing:-.01em}}
.hero-market-title span:last-child{{color:#9bf9eb}}
.hero-market-rows{{gap:.62rem;margin-top:1rem}}
.hero-market-row{{grid-template-columns:minmax(84px,1fr) 1.55fr auto;font-size:.72rem}}
.hero-market-track{{height:6px;background:#ffffff19;box-shadow:inset 0 1px 2px #00000036}}
.hero-market-track i{{width:var(--bar-width);background:linear-gradient(90deg,#12bda9,#56e9db,#91eaff);box-shadow:0 0 12px #31e6d06b;animation:heroBarGrow 1.15s cubic-bezier(.2,.72,.18,1) both;transform-origin:left center}}
.hero-market-row:nth-child(1) .hero-market-track i{{animation-delay:.25s}}
.hero-market-row:nth-child(2) .hero-market-track i{{animation-delay:.34s}}
.hero-market-row:nth-child(3) .hero-market-track i{{animation-delay:.43s}}
.hero-market-row:nth-child(4) .hero-market-track i{{animation-delay:.52s}}
.hero-market-row:nth-child(5) .hero-market-track i{{animation-delay:.61s}}
.hero-market-row b{{font-size:.72rem;color:#f4fbff}}
.st-key-home_hero_actions{{position:absolute!important;z-index:4;left:clamp(2.2rem,6.5vw,5.4rem);bottom:1.4rem;width:min(530px,calc(60% - 2rem));margin:0!important;padding:0!important}}
.st-key-home_hero_actions [data-testid="stHorizontalBlock"]{{gap:.72rem!important}}
.st-key-home_hero_actions [data-testid="column"]{{min-width:0!important}}
.st-key-home_hero_actions button{{min-height:3.35rem!important;font-size:.98rem!important;letter-spacing:.005em;border-radius:999px!important;transition:transform .24s cubic-bezier(.2,.7,.25,1),box-shadow .24s ease,border-color .24s ease,background .24s ease!important}}
.st-key-home_hero_actions button[kind="primary"]{{box-shadow:0 0 30px #18d1bc38,0 10px 28px #02080b55,inset 0 1px #ffffff65!important}}
.st-key-home_hero_actions button[kind="primary"]:hover{{transform:translateY(-3px)!important;box-shadow:0 0 40px #18d1bc59,0 16px 32px #02080b66,inset 0 1px #ffffff75!important}}
.st-key-home_hero_actions button[kind="secondary"]{{border-color:#8df8eb88!important;background:#0b1829d9!important;color:#eaf9ff!important;box-shadow:0 8px 26px #02080b4d,inset 0 1px #ffffff0c!important}}
.st-key-home_hero_actions button[kind="secondary"]:hover{{transform:translateY(-3px)!important;border-color:#8df8eb!important;background:#102638ed!important;box-shadow:0 0 27px #31e6d029,0 14px 30px #02080b60!important}}
.section-kicker{{color:#50dece!important}}
.scroll-section{{position:relative;padding:2.6rem 0 1rem}}
.home-section-intro h2{{font-size:clamp(2rem,4vw,3.1rem);letter-spacing:-.055em}}
.home-section-intro p{{color:{muted_text}!important;max-width:720px}}
.stApp .home-kpi-card{{border-radius:17px;background:linear-gradient(145deg,#101c2c,#0b1523)!important;border-color:#9cdff01e!important;box-shadow:0 16px 35px #01050b42,inset 0 1px #ffffff0b!important;transition:transform .24s ease,border-color .24s ease,box-shadow .24s ease!important}}
.stApp .home-kpi-card:hover{{transform:translateY(-4px)!important;border-color:#31e6d05c!important;box-shadow:0 21px 40px #01050b54,0 0 22px #31e6d00e!important}}
.stApp .home-kpi-label{{color:#9db0c3!important}}
.stApp .home-kpi-value{{color:#f1f7fd!important;font-size:clamp(1.65rem,2.5vw,2.1rem)!important}}
.stApp .home-kpi-icon{{color:#6ef4df!important;background:#31e6d01a!important}}
/* Scroll storytelling dashboard */
.st-key-home_sticky_story{{margin:1.6rem 0 3rem}}
.st-key-home_sticky_visual>[data-testid="stVerticalBlock"]{{border-radius:23px!important;border-color:#a0e8f022!important;background:linear-gradient(150deg,#101d30f2,#0a1321f4)!important;box-shadow:0 22px 55px #00000040,inset 0 1px #ffffff0b!important}}
.st-key-home_sticky_visual [data-testid="stPlotlyChart"]{{border:1px solid #9ddde817;border-radius:17px;background:#08111b90}}
.st-key-home_story_step_prediction>[data-testid="stVerticalBlock"],.st-key-home_story_step_market>[data-testid="stVerticalBlock"],.st-key-home_story_step_explain>[data-testid="stVerticalBlock"]{{border-radius:23px!important;border-color:#96dff01e!important;background:radial-gradient(ellipse at 95% 8%,#19c3ae0e,transparent 45%),linear-gradient(140deg,{card_bg},#0b1422)!important;box-shadow:0 20px 55px #0000002b,inset 0 1px #ffffff08!important}}
.home-story-step h3{{font-size:clamp(1.8rem,3vw,2.6rem)!important;letter-spacing:-.05em!important}}
/* Prediction: guided form, clear market context and luminous result */
.prediction-header{{position:relative;overflow:hidden;padding:1.6rem 1.8rem!important;border:1px solid #a5dcf01d;border-radius:24px;background:radial-gradient(ellipse at 88% 20%,#1b9a9b19,transparent 33%),linear-gradient(115deg,#0c1728,#101e31)!important;box-shadow:0 18px 48px #02060d4a,inset 0 1px #ffffff0a;margin:.5rem 0 1.2rem}}
.prediction-header h1,.market-header h1,.explain-header h1{{font-size:clamp(2.4rem,4.8vw,4rem)!important;letter-spacing:-.06em!important;color:#f0f6ff!important}}
.prediction-header p,.market-header p,.explain-header p{{color:#b8c9da!important;font-size:1rem!important;line-height:1.75!important}}
.page-header-art{{width:270px!important;height:160px!important;border-radius:19px!important;border-color:#9de9ed29!important;box-shadow:0 15px 42px #00000042!important}}
.page-header-art img{{transition:transform .45s cubic-bezier(.2,.7,.25,1),opacity .3s ease!important}}
.page-header-art:hover img{{transform:scale(1.025)!important}}
.st-key-prediction_form_panel{{padding:1.35rem!important;border-radius:24px!important;border-color:#98dbec22!important;background:linear-gradient(145deg,#101d2f,#0a1321)!important;box-shadow:0 22px 55px #02060d45,inset 0 1px #ffffff09!important}}
.st-key-prediction_form_panel [data-testid="stForm"]{{padding:1.2rem!important;border:1px solid #9ddde817!important;border-radius:18px!important;background:#07111b70!important}}
.st-key-prediction_form_panel [data-testid="stForm"] h4{{color:#eaf5ff!important;font-size:1.08rem!important;letter-spacing:-.025em!important}}
.st-key-prediction_form_panel [data-testid="stDeckGlJsonChart"]{{border:1px solid #9ddde81e;border-radius:17px;overflow:hidden;box-shadow:0 16px 40px #00000038}}
.st-key-prediction_aside{{position:sticky;top:100px;margin:1rem 0}}
.prediction-aside{{padding:1.3rem!important;border:1px solid #98ddeb26!important;border-radius:20px!important;background:linear-gradient(145deg,#101f31,#0b1421)!important;box-shadow:0 18px 45px #00000038!important}}
.prediction-aside h3{{color:#eff8ff!important;font-size:1.25rem!important}}
.prediction-aside p,.prediction-aside-step{{color:#b7c9db!important}}
.st-key-prediction_result_panel{{margin-top:2rem;padding:clamp(1rem,2.5vw,2rem);border:1px solid #a0e9e32b;border-radius:26px;background:radial-gradient(ellipse at 5% 0%,#15c4ad15,transparent 32%),linear-gradient(145deg,#0c1828,#101d2e);box-shadow:0 26px 70px #02060c54,inset 0 1px #ffffff0a}}
.st-key-prediction_result_panel h3{{color:#f0f6ff!important}}
.result-card{{position:relative;overflow:hidden;border:1px solid #8affee38!important;border-radius:23px!important;background:radial-gradient(ellipse at 95% 10%,#b2fff02d,transparent 33%),linear-gradient(115deg,#087e7b,#12b9a5 65%,#178fb0)!important;box-shadow:0 20px 50px #00c9b333,inset 0 1px #ffffff50!important;padding:clamp(1.5rem,4vw,2.5rem)!important}}
.result-card::after{{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(120deg,transparent 35%,#ffffff0a 50%,transparent 65%);transform:translateX(-100%);animation:resultShine 1.4s .12s ease-out both}}
.result-price{{font-size:clamp(3rem,7vw,5.2rem)!important;letter-spacing:-.07em!important}}
.st-key-prediction_result_panel [data-testid="stMetric"]{{border-radius:17px!important;background:linear-gradient(145deg,#101d2d,#0d1725)!important;border-color:#a0dcea20!important;box-shadow:0 13px 30px #00000028!important}}
/* Give prediction result cards enough breathing room at every width. */
.st-key-prediction_result_panel [data-testid="stHorizontalBlock"]{{column-gap:clamp(.75rem,1.6vw,1.15rem)!important;row-gap:.9rem!important;align-items:stretch!important}}
.st-key-prediction_result_panel [data-testid="column"]{{min-width:0!important}}
.st-key-prediction_result_panel [data-testid="stMetric"]{{height:100%;min-width:0;box-sizing:border-box;margin:0!important;padding:1rem 1.1rem!important}}
.st-key-prediction_result_panel .result-card{{margin:.65rem 0 1.2rem!important}}
@media(max-width:760px){{.st-key-prediction_result_panel [data-testid="stHorizontalBlock"]{{column-gap:.7rem!important;row-gap:.75rem!important}}}}

/* Market data studio */
.market-header{{padding:1rem 0 1.3rem!important}}
.st-key-market_filter_panel{{border-radius:21px!important;border-color:#a0dcea21!important;background:linear-gradient(145deg,#101d2f,#0b1422)!important;box-shadow:0 18px 44px #0000003b,inset 0 1px #ffffff08!important;padding:1.25rem 1.35rem .8rem!important}}
.market-section-title{{font-size:1.3rem!important;letter-spacing:-.03em!important;color:#edf7ff!important}}
.market-section-note{{color:#aabbd0!important}}
.st-key-market_insights_page [data-testid="stMetric"]{{min-height:120px;border-radius:18px!important;border-color:#9ddfed24!important;background:linear-gradient(145deg,#112034,#0c1727)!important;box-shadow:0 16px 36px #00000038,inset 0 1px #ffffff08!important}}
.st-key-market_insights_page [data-testid="stMetric"]:hover{{transform:translateY(-4px)!important;border-color:#31e6d05c!important;box-shadow:0 20px 40px #00000047,0 0 25px #31e6d015!important}}
.st-key-market_insights_page [data-testid="stPlotlyChart"]{{padding:.4rem!important;border:1px solid #9ddde819;border-radius:20px;background:linear-gradient(145deg,#0d1828,#0a1320);box-shadow:0 18px 42px #0000002b}}
.st-key-market_map_card{{border-radius:23px!important;border-color:#9ddde823!important;background:linear-gradient(145deg,#101d2f,#09121f)!important;box-shadow:0 20px 50px #00000040!important}}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"]{{border-radius:999px!important;border-color:#9ddde82b!important;background:#0d1929!important;color:#b8c9db!important;padding:.6rem 1rem!important}}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"][aria-checked="true"]{{background:linear-gradient(105deg,#0d706f,#13516b)!important;border-color:#31e6d080!important;color:#e6fffb!important;box-shadow:0 0 20px #31e6d01b}}
/* Explainable AI: compact story, clear estimate, and readable model signals. */
.explain-header{{margin:.15rem 0 1.15rem!important;padding:clamp(1.25rem,2.7vw,2.1rem)!important;border-radius:25px!important;border-color:#8bdedb31!important;background:radial-gradient(ellipse at 2% 0%,#19c3ae1d,transparent 38%),linear-gradient(135deg,#101e30,#0b1523 76%)!important;box-shadow:0 20px 48px #02070e40,inset 0 1px #ffffff0a!important}}
.explain-feature-art{{width:100%!important;max-width:360px!important;justify-self:end!important;padding:1rem!important;border-radius:21px!important;border-color:#9ddde82b!important;background:linear-gradient(145deg,#101d30,#0b1421)!important;box-shadow:0 16px 36px #00000035,inset 0 1px #ffffff0a!important}}
.explain-feature-item{{border-color:#9bdbea24!important;border-radius:13px!important;background:#07111dc4!important;color:#b8c9d8!important}}
.explain-feature-item svg{{color:#64e4d6!important}}
.explain-estimate-card{{margin:.5rem 0 1.15rem;padding:1.1rem;border:1px solid #57d6ca4a;border-radius:24px;background:radial-gradient(ellipse at 0% 0%,#19c3ae18,transparent 38%),linear-gradient(145deg,#0e1d2d,#091421);box-shadow:0 22px 52px #02070e46,inset 0 1px #ffffff0b}}
.explain-estimate-kicker{{margin:0 0 .75rem;color:#7de8dd;font-size:.78rem;font-weight:850;letter-spacing:.14em;text-transform:uppercase}}
.explain-estimate-card .result-card{{margin:0!important;border-radius:19px!important;box-shadow:0 14px 32px #02070e36,inset 0 1px #ffffff18!important}}
.explain-profile-caption{{display:flex;justify-content:flex-end;margin:-.3rem 0 .7rem;color:#93aabd;font-size:.8rem}}
.explain-kpi-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:.85rem 0 1.2rem}}
.explain-kpi{{min-width:0;padding:1rem 1.1rem;border:1px solid #8fdce02c;border-radius:17px;background:linear-gradient(145deg,#102034,#0a1523);box-shadow:0 12px 28px #02070e35,inset 0 1px #ffffff08}}
.explain-kpi:nth-child(2){{border-color:#35d3bf66;background:radial-gradient(ellipse at 100% 0%,#19c3ae17,transparent 48%),linear-gradient(145deg,#112638,#0b1826)}}
.explain-kpi-label{{color:#9fb5c7;font-size:.78rem;font-weight:760;letter-spacing:.035em}}
.explain-kpi-value{{margin:.42rem 0 .2rem;color:#f2f7ff;font-size:clamp(1.45rem,2.5vw,2rem);font-weight:850;line-height:1.12;letter-spacing:-.04em;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}}
.explain-kpi:nth-child(2) .explain-kpi-value{{color:#8af3e2}}
.explain-kpi-note{{color:#8fa7ba;font-size:.78rem;line-height:1.45}}
.explain-visual-card{{margin:.7rem 0 1.2rem;padding:1rem 1rem .65rem;border:1px solid #9bdbea24;border-radius:21px;background:linear-gradient(145deg,#0d1a29,#07111d);box-shadow:0 18px 40px #02070e36,inset 0 1px #ffffff09}}
.explain-visual-card-head{{margin:0 0 .35rem;color:#edf6ff;font-size:1.08rem;font-weight:800;letter-spacing:-.02em}}
.explain-visual-card-note{{margin:0 0 .5rem;color:#9fb3c5;font-size:.88rem;line-height:1.5}}
.st-key-explainable_page [data-testid="stMetric"]{{border-radius:16px!important;border-color:#a1dfee25!important;background:linear-gradient(145deg,#101d2e,#0b1524)!important;box-shadow:0 12px 28px #00000030!important}}
.st-key-explainable_page [data-testid="stPlotlyChart"]{{padding:.35rem!important;border:1px solid #9ddde825!important;border-radius:18px!important;background:#07111dc4!important;box-shadow:inset 0 1px #ffffff08,0 13px 30px #02070e30!important}}
.st-key-explain_global_card{{margin:.8rem 0 1.35rem;padding:clamp(1rem,2.2vw,1.5rem);border:1px solid #9bdbea27;border-radius:23px;background:radial-gradient(ellipse at 0% 0%,#19c3ae12,transparent 38%),linear-gradient(145deg,#101f31,#091421);box-shadow:0 20px 46px #02070e3d,inset 0 1px #ffffff09}}
.explain-global-eyebrow{{color:#6fe2d5;font-size:.75rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}}
.explain-global-title{{margin:.32rem 0 .3rem;color:#f1f7ff;font-size:1.24rem;font-weight:820;letter-spacing:-.025em}}
.explain-global-note{{max-width:850px;margin:0 0 .45rem;color:#a9bdce;font-size:.9rem;line-height:1.55}}
.st-key-explain_model_transparency [data-testid="stExpander"]{{margin:1rem 0 1.5rem;border:1px solid #9bdbea29!important;border-radius:20px!important;background:linear-gradient(145deg,#0f1e30,#091421)!important;box-shadow:0 16px 36px #02070e34;overflow:hidden}}
.st-key-explain_model_transparency [data-testid="stExpander"] summary{{min-height:3.55rem;padding:.35rem 1.1rem!important;color:#eef6ff!important;font-size:1rem;font-weight:780!important}}
.st-key-explain_model_transparency [data-testid="stExpander"] summary:hover{{background:#19c3ae0c!important;color:#8af3e2!important}}
.st-key-explain_model_transparency [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{padding:0 1.1rem 1.15rem!important}}
.explain-limitations{{margin:.8rem 0;padding:1rem 1.1rem;border:1px solid #9bdbea23;border-left:3px solid #27c8b6;border-radius:12px;background:#07111d;color:#b5c6d5;font-size:.9rem;line-height:1.65}}
.explain-inputs-title{{margin:1rem 0 .35rem;color:#edf5fc;font-size:.97rem;font-weight:780}}
@media(max-width:760px){{.explain-kpi-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}.explain-kpi:last-child{{grid-column:1/-1}}.explain-estimate-card{{padding:.8rem;border-radius:20px}}.explain-visual-card{{padding:.7rem .65rem .5rem}}}}
@media(max-width:520px){{.explain-kpi-grid{{grid-template-columns:1fr}}.explain-kpi:last-child{{grid-column:auto}}.explain-kpi{{padding:.9rem}}}}
/* Project page */
.st-key-about_hero_group{{border-radius:28px!important;border-color:#9cdef022!important;background:radial-gradient(ellipse at 100% 0%,#16c3ae15,transparent 36%),linear-gradient(140deg,#0d192b,#101c2c)!important;box-shadow:0 26px 70px #02060d4f,inset 0 1px #ffffff09!important}}
.about-hero h1{{color:#f0f6ff!important}}
.about-solution-card,.about-tech-group{{border-radius:19px!important;border-color:#9cdef020!important;background:linear-gradient(145deg,#101d30,#0b1422)!important;box-shadow:0 15px 35px #00000030!important;transition:transform .24s ease,border-color .24s ease,box-shadow .24s ease!important}}
.about-solution-card:hover,.about-tech-group:hover{{transform:translateY(-4px)!important;border-color:#31e6d056!important;box-shadow:0 22px 45px #0000003f,0 0 24px #31e6d010!important}}
.about-section{{position:relative}}
.about-data-band{{border-radius:20px!important;border-color:#9cdef021!important;background:linear-gradient(120deg,#101d2f,#0b1625)!important;box-shadow:0 16px 36px #00000030!important}}
/* Scroll and motion system */
@keyframes cinematicRise{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:translateY(0)}}}}
@keyframes heroWordReveal{{from{{opacity:0;transform:translate3d(0,.46em,0);filter:blur(7px)}}to{{opacity:1;transform:translate3d(0,0,0);filter:blur(0)}}}}
@keyframes heroPhotoDrift{{from{{transform:scale(1.04)}}to{{transform:scale(1.12)}}}}
@keyframes heroAtmosphere{{from{{opacity:.55;transform:translate3d(-1.2%,.2%,0) scale(.98)}}to{{opacity:1;transform:translate3d(1.2%,-.8%,0) scale(1.04)}}}}
@keyframes heroCardFloat{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-6px)}}}}
@keyframes heroBarGrow{{from{{transform:scaleX(.02);filter:brightness(.7)}}to{{transform:scaleX(1);filter:brightness(1)}}}}
@keyframes ambientLight{{from{{opacity:.45;transform:translate3d(-1%,0,0)}}to{{opacity:.95;transform:translate3d(1%,1%,0)}}}}
@keyframes resultShine{{to{{transform:translateX(110%)}}}}
@media(max-width:1000px){{
 .home-hero{{min-height:clamp(590px,calc(100svh - 190px),680px)}}
 .home-hero-copy{{width:min(76%,760px);padding-bottom:6rem}}
 .home-hero-copy h1{{font-size:clamp(3rem,6.4vw,4.5rem)}}
 .hero-market-card{{right:1.25rem;width:min(340px,calc(44% - 1.5rem))}}
 .st-key-home_hero_actions{{left:clamp(2rem,5vw,3.2rem);width:min(480px,57%);bottom:1.3rem}}
}}
@media(max-width:760px){{
 html,body,#root,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{{width:100%!important;max-width:100vw!important;overflow-x:hidden!important}}
 .block-container{{width:100%!important;max-width:100%!important;padding-top:1.2rem!important;padding-left:.8rem!important;padding-right:.8rem!important;box-sizing:border-box!important}}
 .st-key-top_navigation{{position:relative!important;top:auto!important;width:100%!important;max-width:100%!important;margin-left:0!important;padding:.55rem .5rem!important;box-sizing:border-box!important}}
 .st-key-top_navigation::before{{left:0!important;width:100%!important;transform:none!important}}
 .st-key-top_navigation [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:.28rem .4rem!important;width:100%!important;max-width:100%!important;box-sizing:border-box!important}}
 .st-key-top_navigation [data-testid="column"]{{width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}
 .st-key-top_navigation [data-testid="column"]:first-child{{grid-column:1!important;grid-row:1!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(n+2):nth-child(-n+6){{grid-row:2 / span 3!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(2){{grid-column:1!important;grid-row:2!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(3){{grid-column:2!important;grid-row:2!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(4){{grid-column:1!important;grid-row:3!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(5){{grid-column:2!important;grid-row:3!important}}
 .st-key-top_navigation [data-testid="column"]:nth-child(6){{grid-column:1 / -1!important;grid-row:4!important}}
 .st-key-top_navigation button{{width:100%!important;min-width:0!important;white-space:normal!important;font-size:.78rem!important;padding:.4rem .35rem!important}}
 .st-key-top_navigation .nav-brand-name{{font-size:.94rem!important}}
 .st-key-home_sticky_story,[class*="st-key-home_story_step_"],[class*="st-key-home_sticky_visual"]{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
 .st-key-home_sticky_story [data-testid="stHorizontalBlock"]{{width:100%!important;max-width:100%!important}}
 .st-key-home_sticky_story [data-testid="column"]{{min-width:0!important;max-width:100%!important}}
 .st-key-market_insights_page,.st-key-prediction_page,.st-key-explainable_page,.st-key-about_page{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
 .stPlotlyChart,[data-testid="stPlotlyChart"],[data-testid="stDeckGlJsonChart"]{{max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
 .block-container{{padding-top:1.2rem!important}}
 .st-key-top_navigation{{position:relative!important;top:auto!important}}
 .st-key-home_hero_shell{{margin:.35rem 0 1rem!important}}
 .home-hero{{min-height:clamp(620px,calc(100svh - 165px),690px)!important;align-items:flex-start!important;padding:2rem 1.35rem!important;border-radius:23px!important}}
 .home-hero-copy{{width:100%!important;max-width:100%!important;padding:.45rem 0 15rem!important}}
 .home-hero-copy .hero-eyebrow{{font-size:.62rem;padding:.5rem .68rem;letter-spacing:.12em}}
 .home-hero-copy h1{{font-size:clamp(2rem,7.8vw,3.35rem)!important;line-height:1.03!important;letter-spacing:-.065em!important;margin:1.1rem 0 .9rem!important}}
 .home-hero-copy h1 .hero-line{{white-space:normal!important}}
 .home-hero-copy p{{font-size:.96rem!important;line-height:1.65!important;max-width:100%}}
 .home-hero-image{{object-position:58% center!important;opacity:.67!important}}
 .home-hero-visual:after{{background:linear-gradient(180deg,#070d18dc 0%,#07111b9c 45%,#050a13d6 100%)!important}}
 .hero-market-card{{left:.9rem!important;right:.9rem!important;bottom:.85rem!important;width:auto!important;max-width:none!important;padding:.78rem .9rem!important}}
 .hero-market-rows{{gap:.38rem!important;margin-top:.7rem!important}}
 .hero-market-row{{grid-template-columns:minmax(78px,1fr) 1.35fr auto!important;gap:.5rem!important;font-size:.67rem!important}}
 .hero-market-track{{height:5px!important}}
 .st-key-home_hero_actions{{left:1.35rem!important;bottom:clamp(178px,25vw,202px)!important;width:calc(100% - 2.7rem)!important;max-width:none!important;margin:0!important}}
 .st-key-home_hero_actions [data-testid="stHorizontalBlock"]{{gap:.55rem!important}}
 .st-key-home_hero_actions button{{min-height:3rem!important;font-size:.85rem!important;padding:.45rem .55rem!important}}
 .hero-market-card{{animation:none!important}}
 .home-hero-copy h1 .hero-word{{animation-duration:.56s!important}}
 .home-hero-image,.home-hero-visual:before{{animation-duration:40s!important}}
 .st-key-home_sticky_visual{{position:static!important;top:auto!important}}
 .st-key-home_story_step_prediction,.st-key-home_story_step_market,.st-key-home_story_step_explain{{min-height:0!important}}
 .st-key-prediction_form_panel{{padding:.8rem!important}}
 .st-key-prediction_result_panel{{padding:1rem!important}}
 .prediction-header,.market-header,.explain-header{{align-items:flex-start!important}}
 .st-key-market_insights_page [data-testid="stPlotlyChart"],.st-key-explainable_page [data-testid="stPlotlyChart"]{{padding:.25rem!important}}
}}
@media(max-width:520px){{
 .home-hero{{min-height:clamp(610px,calc(100svh - 145px),670px)!important}}
 .home-hero-copy{{padding-bottom:14rem!important}}
 .home-hero-copy h1{{font-size:clamp(1.9rem,7.4vw,2.75rem)!important}}
 .hero-market-card{{padding:.72rem .8rem!important}}
 .hero-market-title span:first-child{{font-size:.8rem!important}}
 .hero-market-row{{grid-template-columns:minmax(72px,1fr) 1.15fr auto!important;font-size:.62rem!important}}
 .hero-market-row b{{font-size:.65rem!important}}
 .st-key-home_hero_actions{{bottom:clamp(168px,27vw,190px)!important}}
 .home-story-step p{{font-size:.91rem!important}}
 .st-key-top_navigation button{{font-size:.76rem!important}}
}}
/* Explore the Platform: readable, equal-size feature cards */
.st-key-home_platform_section{{width:100%;max-width:100%;min-width:0;box-sizing:border-box;overflow:visible!important;padding-top:.35rem}}
.st-key-home_platform_section>[data-testid="stVerticalBlock"]{{width:100%;max-width:100%;min-width:0;gap:1.1rem!important}}
.home-platform-heading{{padding:.3rem .1rem .1rem;scroll-margin-top:100px}}
.home-platform-heading h2{{margin:.45rem 0 .3rem!important;color:#f2f7ff!important;font-size:clamp(1.95rem,3.6vw,2.7rem)!important;line-height:1.08!important;letter-spacing:-.055em!important}}
.home-platform-heading p{{max-width:710px!important;margin:0!important;color:#b6c6d7!important;font-size:1rem;line-height:1.65!important}}
.st-key-home_platform_cards{{width:100%;max-width:100%;min-width:0;box-sizing:border-box}}
.st-key-home_platform_cards>[data-testid="stVerticalBlock"]{{width:100%;max-width:100%;min-width:0}}
.st-key-home_platform_cards [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr))!important;align-items:stretch!important;column-gap:clamp(.85rem,1.6vw,1.35rem)!important;row-gap:1rem!important;width:100%;max-width:100%;min-width:0}}
.st-key-home_platform_cards [data-testid="column"]{{display:flex!important;flex-direction:column!important;width:auto!important;min-width:0!important;max-width:100%!important;flex:none!important}}
.st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{position:relative;isolation:isolate;display:flex!important;flex:1 1 auto!important;width:100%!important;height:580px!important;min-height:580px!important;max-height:580px!important;box-sizing:border-box;padding:1.25rem!important;border:1px solid #a3d9ed28;border-radius:23px;background:radial-gradient(ellipse at 92% 0%,#19c3ae13,transparent 40%),linear-gradient(145deg,#122034f5,#0b1523f8)!important;box-shadow:0 18px 46px #02060d38,inset 0 1px #ffffff09;overflow:hidden;transition:transform .28s cubic-bezier(.2,.7,.25,1),border-color .28s ease,box-shadow .28s ease}}
.st-key-home_feature_prediction::before,.st-key-home_feature_market::before,.st-key-home_feature_explain::before{{content:"";position:absolute;z-index:-1;inset:0;pointer-events:none;background:radial-gradient(ellipse at 100% 100%,#19c3ae0b,transparent 50%)}}
.st-key-home_feature_prediction:hover,.st-key-home_feature_market:hover,.st-key-home_feature_explain:hover{{transform:translateY(-4px);border-color:#45e6d067;box-shadow:0 25px 52px #02060d50,0 0 30px #21d9c512,inset 0 1px #ffffff0c}}
.st-key-home_feature_prediction>[data-testid="stVerticalBlock"],.st-key-home_feature_market>[data-testid="stVerticalBlock"],.st-key-home_feature_explain>[data-testid="stVerticalBlock"]{{display:grid!important;grid-template-rows:auto minmax(0,1fr) auto!important;align-content:stretch!important;width:100%;height:100%;min-width:0;gap:.75rem!important;padding:0!important}}
.platform-feature-overline{{display:flex;align-items:center;gap:.62rem;color:#96afc3;font-size:.82rem;font-weight:850;letter-spacing:.13em;line-height:1.25}}
.platform-feature-overline span:first-child{{display:grid;place-items:center;flex:none;width:32px;height:32px;border:1px solid #4ee8d044;border-radius:50%;background:#19c3ae13;color:#75f0df;font-size:.78rem;letter-spacing:.02em;box-shadow:0 0 18px #23dfc711}}
.platform-feature-title{{margin:.2rem 0 .35rem!important;color:#f1f7ff!important;font-size:clamp(1.75rem,2vw,2rem)!important;line-height:1.16!important;letter-spacing:-.04em!important;overflow-wrap:anywhere}}
.platform-feature-description{{margin:0!important;color:#c2cfdd!important;font-size:1rem!important;line-height:1.52!important}}
.platform-feature-footnote{{margin-top:.65rem;padding-top:.65rem;border-top:1px solid #9ddde817;color:#8ea8bd;font-size:.82rem;line-height:1.45}}
.st-key-home_prediction_preview{{display:flex;flex-direction:column;width:100%;height:100%;max-height:100%;max-width:100%;min-width:0;box-sizing:border-box;margin:0!important;padding:.75rem .75rem .5rem;border:1px solid #a5e3ee24;border-radius:17px;background:radial-gradient(ellipse at 88% 12%,#16bdaa13,transparent 42%),linear-gradient(145deg,#0b1625,#09121f)!important;box-shadow:inset 0 1px #ffffff0a,0 10px 24px #03091230;overflow:hidden}}
.st-key-home_prediction_preview>[data-testid="stVerticalBlock"]{{display:flex;flex:1;flex-direction:column;min-width:0;gap:.25rem!important}}
.platform-preview-heading{{display:flex;align-items:center;justify-content:space-between;gap:.6rem;min-width:0;margin-bottom:.05rem}}
.platform-preview-heading>div{{display:grid;min-width:0;gap:.22rem}}
.platform-preview-kicker{{color:#70e8d9;font-size:.76rem;font-weight:850;letter-spacing:.12em;line-height:1.25}}
.platform-preview-heading strong{{color:#eaf3fc;font-size:.98rem;line-height:1.28;letter-spacing:-.02em}}
.platform-preview-period{{flex:none;padding:.34rem .5rem;border:1px solid #55dfd344;border-radius:999px;background:#31e6d012;color:#9bf9eb;font-size:.72rem;font-weight:850;letter-spacing:.08em;line-height:1.2}}
.st-key-home_prediction_preview [data-testid="stPlotlyChart"]{{display:block;flex:1;width:100%!important;height:200px!important;max-height:200px!important;max-width:100%!important;min-width:0!important;border:0!important;background:transparent!important;box-shadow:none!important;padding:0!important;overflow:hidden}}
.st-key-home_prediction_preview [data-testid="stPlotlyChart"] iframe,.st-key-home_prediction_preview [data-testid="stPlotlyChart"]>div{{max-width:100%!important}}
.platform-chart-caption{{padding:.12rem 0 .18rem;color:#9aafc2;font-size:.78rem;line-height:1.4}}
.st-key-home_feature_prediction button,.st-key-home_feature_market button,.st-key-home_feature_explain button{{width:100%;min-height:3rem!important;margin-top:0!important;border-radius:999px!important;font-size:.96rem!important;font-weight:750!important;transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease!important}}
.st-key-home_feature_prediction [data-testid="stElementContainer"]:has(button),.st-key-home_feature_market [data-testid="stElementContainer"]:has(button),.st-key-home_feature_explain [data-testid="stElementContainer"]:has(button){{align-self:end;width:100%;margin-top:.1rem}}
.st-key-home_feature_prediction button[kind="primary"]{{box-shadow:0 0 22px #18d1bc26,0 8px 20px #02080b44,inset 0 1px #ffffff55!important}}
.st-key-home_feature_prediction button[kind="primary"]:hover{{transform:translateY(-2px)!important;box-shadow:0 0 30px #18d1bc46,0 12px 26px #02080b55!important}}
.st-key-home_feature_market{{background:radial-gradient(ellipse at 100% 0%,#328cdd15,transparent 42%),linear-gradient(145deg,#112034f5,#0b1523)!important}}
.st-key-home_feature_explain{{background:radial-gradient(ellipse at 100% 0%,#1ad0b513,transparent 42%),linear-gradient(145deg,#112034f5,#0b1523)!important}}
.platform-data-preview,.platform-impact-preview{{display:flex;flex-direction:column;justify-content:center;width:100%;height:100%;max-height:100%;max-width:100%;min-width:0;box-sizing:border-box;margin:0!important;padding:.9rem .9rem .8rem;border:1px solid #9bdbea22;border-radius:16px;background:#07111dc4;box-shadow:inset 0 1px #ffffff08}}
.platform-data-rows,.platform-impact-rows{{display:grid;gap:.72rem;margin-top:.95rem}}
.platform-data-row,.platform-impact-row{{display:grid;grid-template-columns:minmax(0,1fr) minmax(54px,1.1fr) auto;align-items:center;gap:.55rem;min-width:0;color:#d0dce8;font-size:.84rem;line-height:1.3;font-variant-numeric:tabular-nums}}
.platform-impact-row{{grid-template-columns:minmax(0,1.45fr) minmax(54px,.9fr) auto;font-size:.8rem}}
.platform-impact-row>span:first-child{{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;line-height:1.28;overflow-wrap:anywhere}}
.platform-data-row b,.platform-impact-row b{{color:#f0f7ff;font-size:.84rem;font-weight:780;font-variant-numeric:tabular-nums;white-space:nowrap}}
.platform-data-track,.platform-impact-track{{height:7px;min-width:0;overflow:hidden;border-radius:999px;background:#ffffff18;box-shadow:inset 0 1px 2px #00000030}}
.platform-data-track i,.platform-impact-track i{{display:block;width:var(--preview-width);height:100%;border-radius:inherit;background:linear-gradient(90deg,#169f9f,#48e6d2 62%,#73c9f4);box-shadow:0 0 11px #31e6d062;transform-origin:left center;animation:platformBarReveal .85s cubic-bezier(.2,.7,.2,1) both}}
.platform-data-row:nth-child(2) i,.platform-impact-row:nth-child(2) i{{animation-delay:.07s}}
.platform-data-row:nth-child(3) i,.platform-impact-row:nth-child(3) i{{animation-delay:.14s}}
.platform-data-row:nth-child(4) i,.platform-impact-row:nth-child(4) i{{animation-delay:.21s}}
.platform-data-row:nth-child(5) i{{animation-delay:.28s}}
@keyframes platformCardReveal{{from{{opacity:0;transform:translateY(16px)}}to{{opacity:1;transform:translateY(0)}}}}
@keyframes platformBarReveal{{from{{transform:scaleX(.04);filter:brightness(.7)}}to{{transform:scaleX(1);filter:brightness(1)}}}}
@supports(animation-timeline:view()){{
 .st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{animation:platformCardReveal .65s cubic-bezier(.18,.7,.18,1) both;animation-timeline:view();animation-range:entry 0% entry 28%}}
 .st-key-home_prediction_preview,.platform-data-preview,.platform-impact-preview{{animation:platformCardReveal .55s cubic-bezier(.18,.7,.18,1) both;animation-timeline:view();animation-range:entry 0% entry 35%}}
}}
@media(max-width:1100px){{
 .st-key-home_platform_section{{padding:1.1rem!important}}
 .st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{height:auto!important;min-height:0!important;max-height:none!important;padding:1rem!important}}
 .st-key-home_platform_cards [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important;gap:.9rem!important}}
 .st-key-home_feature_prediction>[data-testid="stVerticalBlock"],.st-key-home_feature_market>[data-testid="stVerticalBlock"],.st-key-home_feature_explain>[data-testid="stVerticalBlock"]{{display:flex!important;gap:.75rem!important}}
 .st-key-home_prediction_preview,.platform-data-preview,.platform-impact-preview{{height:auto!important;max-height:none!important;margin-top:.15rem!important}}
 .st-key-home_prediction_preview [data-testid="stPlotlyChart"]{{height:220px!important;max-height:220px!important;flex:none!important}}
 .platform-data-row{{grid-template-columns:minmax(140px,1fr) minmax(120px,1.5fr) auto;font-size:.9rem}}
 .platform-impact-row{{grid-template-columns:minmax(180px,1.3fr) minmax(110px,1fr) auto;font-size:.87rem}}
 .platform-data-row b,.platform-impact-row b{{font-size:.9rem}}
}}
@media(max-width:760px){{
 .st-key-home_platform_section{{margin:.4rem 0 0;padding:.85rem!important;border-radius:20px}}
 .home-platform-heading{{padding:.15rem .1rem .2rem}}
 .home-platform-heading h2{{font-size:clamp(1.8rem,7vw,2.35rem)!important}}
 .home-platform-heading p{{font-size:.98rem!important}}
 .st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{padding:1.05rem!important;border-radius:19px}}
 .st-key-home_prediction_preview{{padding:.85rem!important}}
 .platform-data-preview,.platform-impact-preview{{padding:.9rem .85rem .8rem}}
 .platform-data-row{{grid-template-columns:minmax(120px,1fr) minmax(95px,1.1fr) auto}}
 .platform-impact-row{{grid-template-columns:minmax(160px,1.25fr) minmax(80px,.9fr) auto}}
}}
@media(max-width:420px){{
 .st-key-home_platform_section{{padding:.7rem!important}}
 .platform-feature-overline{{font-size:.75rem;letter-spacing:.1em}}
 .platform-feature-title{{font-size:1.8rem!important}}
 .platform-feature-description{{font-size:.96rem!important}}
 .platform-data-row{{grid-template-columns:minmax(102px,1fr) minmax(70px,1.1fr) auto;gap:.42rem;font-size:.78rem}}
 .platform-impact-row{{grid-template-columns:minmax(132px,1.25fr) minmax(62px,.9fr) auto;gap:.42rem;font-size:.74rem}}
 .platform-data-row b,.platform-impact-row b{{font-size:.76rem!important}}
 .platform-preview-heading strong{{font-size:.9rem}}
}}
/* StayWise footer: refined identity and compact navigation */
.st-key-home_footer{{position:relative;margin:3rem 0 0!important;padding:2rem clamp(1.25rem,3vw,2.4rem) 1rem!important;border:1px solid #9bdbea20!important;border-radius:25px!important;background:radial-gradient(ellipse at 3% 0%,#16bdaa12,transparent 35%),radial-gradient(ellipse at 100% 0%,#287e7512,transparent 40%),linear-gradient(145deg,#0d1828,#08111d)!important;box-shadow:0 22px 55px #02060c38,inset 0 1px #ffffff08!important}}
.st-key-home_footer>[data-testid="stVerticalBlock"]{{gap:1.5rem!important}}
.st-key-home_footer>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]{{align-items:start!important;column-gap:clamp(1.5rem,4vw,3.5rem)!important;row-gap:1rem!important}}
.st-key-home_footer [data-testid="column"]{{min-width:0!important}}
.home-footer-identity{{display:flex;align-items:center;gap:.95rem}}
.home-footer-mark{{display:grid;place-items:center;width:54px;height:54px;border:1px solid #62e4d385;border-radius:17px;background:linear-gradient(145deg,#15364b,#0b1b2c);color:#8cf7e9;font-size:1.45rem;font-weight:900;box-shadow:0 0 27px #19c3ae25,inset 0 1px #ffffff12}}
.home-footer-brand{{color:#f1f7ff!important;font-size:1.4rem!important;font-weight:850!important;letter-spacing:-.035em}}
.home-footer-brand small{{display:block;margin-top:.18rem;color:#8fa7bb;font-size:.68rem;font-weight:800;letter-spacing:.14em}}
.st-key-home_footer .home-footer-description{{max-width:480px!important;color:#c1cfdd!important;font-size:.96rem!important;line-height:1.65!important;margin:.95rem 0 0!important}}
.st-key-home_footer .home-footer-disclaimer{{max-width:490px!important;margin:.9rem 0 0!important;padding:.75rem .9rem!important;border:1px solid #39cbb935!important;border-left:3px solid #3bd9c4!important;border-radius:0 12px 12px 0!important;background:linear-gradient(100deg,#19c3ae12,#19c3ae04)!important;color:#a9c0d1!important;font-size:.84rem!important;line-height:1.55!important}}
.home-footer-nav-title{{margin:.1rem 0 .6rem;color:#75e6d8;font-size:.83rem;font-weight:850;letter-spacing:.14em;text-transform:uppercase}}
.st-key-home_footer [data-testid="column"]:last-child [data-testid="stHorizontalBlock"]{{align-items:center!important;column-gap:.55rem!important;row-gap:.5rem!important}}
.st-key-home_footer button{{width:100%;min-height:2.55rem!important;padding:.45rem .68rem!important;border:1px solid transparent!important;border-radius:10px!important;background:transparent!important;color:#b9c9d8!important;font-size:.9rem!important;font-weight:680!important;text-align:left!important;box-shadow:none!important;transition:transform .18s ease,border-color .18s ease,background .18s ease,color .18s ease!important}}
.st-key-home_footer button:hover{{transform:translateX(2px)!important;border-color:#6ce9d52b!important;background:#31e6d00d!important;color:#ecfffb!important;box-shadow:0 0 20px #31e6d00e!important}}
.st-key-home_footer button[kind="primary"]{{background:#123341!important;border-color:#38d8c365!important;color:#c9fff4!important}}
.home-footer-bottom{{display:flex;justify-content:space-between;align-items:center;gap:1rem;padding-top:1rem;border-top:1px solid #a7dbe51b;color:#9aabbd;font-size:.8rem;line-height:1.5}}
@keyframes platformCardReveal{{from{{opacity:0;transform:translateY(22px) scale(.99);filter:blur(5px)}}to{{opacity:1;transform:translateY(0) scale(1);filter:blur(0)}}}}
@keyframes platformBarReveal{{from{{transform:scaleX(.02);filter:brightness(.65)}}to{{transform:scaleX(1);filter:brightness(1)}}}}
@supports(animation-timeline:view()){{
 .st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{animation:platformCardReveal .75s cubic-bezier(.18,.7,.18,1) both;animation-timeline:view();animation-range:entry 0% entry 34%}}
 .st-key-home_prediction_preview,.platform-data-preview,.platform-impact-preview{{animation:platformCardReveal .7s cubic-bezier(.18,.7,.18,1) both;animation-timeline:view();animation-range:entry 0% entry 42%}}
}}
@media(max-width:1000px){{
 .platform-data-row{{font-size:.9rem!important}}
 .platform-impact-row{{font-size:.87rem!important}}
 .platform-data-row b,.platform-impact-row b{{font-size:.9rem!important}}
 .st-key-home_footer button{{font-size:.88rem!important;padding:.42rem .55rem!important}}
}}
@media(max-width:1100px){{
 .st-key-home_platform_section{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;overflow:visible!important;padding:1.1rem!important}}
 .st-key-home_platform_section>[data-testid="stVerticalBlock"]{{width:100%!important;max-width:100%!important;min-width:0!important}}
 .st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
 .st-key-home_feature_prediction [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;max-width:100%!important;min-width:0!important;gap:1rem!important}}
 .st-key-home_feature_prediction [data-testid="column"]{{width:100%!important;max-width:100%!important;min-width:0!important;flex:none!important}}
 .st-key-home_platform_cards [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;max-width:100%!important;min-width:0!important;gap:.9rem!important}}
 .st-key-home_platform_cards [data-testid="column"]{{width:100%!important;max-width:100%!important;min-width:0!important;flex:none!important}}
 .st-key-home_prediction_preview{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;overflow:hidden!important}}
 .st-key-home_prediction_preview [data-testid="stPlotlyChart"],.st-key-home_prediction_preview [data-testid="stElementContainer"]{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
 .platform-preview-heading,.platform-data-row,.platform-impact-row{{min-width:0!important;max-width:100%!important}}
 .platform-data-row{{grid-template-columns:minmax(90px,1fr) minmax(90px,1.5fr) auto}}
 .platform-impact-row{{grid-template-columns:minmax(125px,1.2fr) minmax(80px,1fr) auto}}
 .st-key-home_footer>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;max-width:100%!important;gap:1.15rem!important}}
 .st-key-home_footer [data-testid="column"]{{width:100%!important;max-width:100%!important;min-width:0!important}}
 .st-key-home_footer [data-testid="column"]:last-child [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr))!important;width:100%!important;max-width:100%!important;gap:.5rem!important}}
 .home-footer-bottom{{flex-wrap:wrap}}
}}
@media(max-width:760px){{
 .st-key-home_platform_section{{margin:.4rem 0 0;padding:1rem;border-radius:21px;overflow:hidden}}
 .home-platform-heading{{padding:.2rem .15rem .25rem}}
 .home-platform-heading h2{{font-size:clamp(1.8rem,8vw,2.55rem)!important}}
 .home-platform-heading p{{font-size:.92rem!important}}
 .st-key-home_platform_section>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;gap:.9rem!important}}
 .st-key-home_platform_section>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]>[data-testid="column"]{{width:100%!important;max-width:100%!important;min-width:0!important}}
 .st-key-home_feature_prediction>[data-testid="stVerticalBlock"],.st-key-home_feature_market>[data-testid="stVerticalBlock"],.st-key-home_feature_explain>[data-testid="stVerticalBlock"]{{display:flex!important;height:auto!important;padding:0!important;gap:.85rem!important}}
 .st-key-home_feature_prediction{{padding:1rem!important}}
 .st-key-home_feature_prediction [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;gap:.5rem!important}}
 .st-key-home_feature_prediction [data-testid="column"]{{width:100%!important;max-width:100%!important}}
 .st-key-home_prediction_preview{{padding:.8rem .8rem .45rem}}
 .st-key-home_feature_market,.st-key-home_feature_explain{{padding:1rem!important}}
 .platform-data-preview,.platform-impact-preview{{padding:.85rem .8rem .65rem}}
 .platform-data-row{{grid-template-columns:minmax(76px,1fr) minmax(65px,1.3fr) auto}}
 .platform-impact-row{{grid-template-columns:minmax(96px,1.25fr) minmax(60px,1fr) auto}}
 .st-key-home_footer{{margin-top:2.2rem!important;padding-top:1.4rem!important}}
 .st-key-home_footer>[data-testid="stVerticalBlock"]>[data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:minmax(0,1fr)!important;width:100%!important;gap:1.1rem!important}}
 .st-key-home_footer [data-testid="column"]{{width:100%!important;max-width:100%!important}}
 .st-key-home_footer [data-testid="column"]:last-child [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr))!important;width:100%!important;gap:.45rem!important}}
 .home-footer-bottom{{align-items:flex-start;flex-direction:column;gap:.45rem}}
}}
@media(max-width:420px){{
 .st-key-home_platform_section{{padding:.8rem}}
 .platform-data-row{{grid-template-columns:75px minmax(45px,1fr) auto;gap:.4rem;font-size:.75rem!important}}
 .platform-impact-row{{grid-template-columns:90px minmax(44px,1fr) auto;gap:.38rem;font-size:.73rem!important}}
 .platform-preview-heading strong{{font-size:.92rem}}
 .st-key-home_footer [data-testid="column"]:last-child [data-testid="stHorizontalBlock"]{{grid-template-columns:repeat(2,minmax(0,1fr))!important}}
 .st-key-home_footer{{padding:1.3rem .95rem .85rem!important;border-radius:20px!important}}
 .home-footer-mark{{width:48px;height:48px}}
 .home-footer-brand{{font-size:1.25rem!important}}
 .st-key-home_footer .home-footer-description{{font-size:.92rem!important}}
 .st-key-home_footer .home-footer-disclaimer{{font-size:.8rem!important}}
 .st-key-home_footer button{{min-height:2.45rem!important;font-size:.83rem!important;padding:.4rem .5rem!important}}
}}
@media(prefers-reduced-motion:reduce){{
 .home-hero-image,.home-hero-visual:before,.hero-market-card,.home-hero-copy h1 .hero-word,.hero-market-track i,.result-card::after{{animation:none!important;filter:none!important}}
 .home-hero-copy h1 .hero-word{{opacity:1!important;transform:none!important}}
 *,*::before,*::after{{scroll-behavior:auto!important;transition-duration:.01ms!important;animation-duration:.01ms!important;animation-iteration-count:1!important}}
}}

/* Keep the Explore feature columns evenly sized across Streamlit layouts. */
.st-key-home_platform_cards [data-testid="stHorizontalBlock"]{{
 display:flex!important;flex-flow:row nowrap!important;align-items:stretch!important;
 gap:clamp(.85rem,1.6vw,1.35rem)!important;width:100%!important;max-width:100%!important;min-width:0!important;
}}
.st-key-home_platform_cards [data-testid="column"]{{
 display:flex!important;flex:1 1 0!important;width:0!important;min-width:0!important;max-width:none!important;
}}
.st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{{
 width:100%!important;min-width:0!important;box-sizing:border-box!important;
}}
.platform-feature-title{{overflow-wrap:normal!important;word-break:normal!important;}}
#root{{overflow-x:clip;}}
@media(max-width:1100px){{
 .st-key-home_platform_cards [data-testid="stHorizontalBlock"]{{flex-direction:column!important;}}
 .st-key-home_platform_cards [data-testid="column"]{{flex:1 1 auto!important;width:100%!important;max-width:100%!important;}}
}}

/* Match the prediction preview to the other analytical preview cards. */
.st-key-home_feature_prediction>[data-testid="stVerticalBlock"],
.st-key-home_feature_market>[data-testid="stVerticalBlock"],
.st-key-home_feature_explain>[data-testid="stVerticalBlock"]{{
 display:flex!important;flex-direction:column!important;align-items:stretch!important;gap:.8rem!important;
}}
.st-key-home_feature_prediction [data-testid="stElementContainer"]:has(.platform-price-preview),
.st-key-home_feature_market [data-testid="stElementContainer"]:has(.platform-data-preview),
.st-key-home_feature_explain [data-testid="stElementContainer"]:has(.platform-impact-preview){{
 display:flex!important;flex:1 1 auto!important;min-height:260px!important;width:100%!important;
}}
.platform-price-preview,.platform-data-preview,.platform-impact-preview{{
 flex:1 1 auto!important;min-height:260px!important;height:auto!important;max-height:none!important;
 justify-content:center!important;
}}
.st-key-home_feature_prediction [data-testid="stElementContainer"]:has(button),
.st-key-home_feature_market [data-testid="stElementContainer"]:has(button),
.st-key-home_feature_explain [data-testid="stElementContainer"]:has(button){{
 flex:none!important;width:100%!important;margin-top:1rem!important;
}}
.st-key-home_feature_prediction button,.st-key-home_feature_market button,.st-key-home_feature_explain button{{
 width:100%!important;min-height:3rem!important;border:1px solid #66f2de!important;
 border-radius:999px!important;background:linear-gradient(110deg,#0ea99b,#20cdb5)!important;
 color:#f4fffd!important;font-size:.98rem!important;font-weight:760!important;
 box-shadow:0 8px 22px #04aa9830,inset 0 1px #ffffff50!important;
 transition:transform .2s ease,box-shadow .2s ease,filter .2s ease!important;
}}
.st-key-home_feature_prediction button:hover,.st-key-home_feature_market button:hover,.st-key-home_feature_explain button:hover{{
 transform:translateY(-2px)!important;filter:brightness(1.08)!important;
 box-shadow:0 11px 28px #04aa9845,0 0 22px #28dfc51e,inset 0 1px #ffffff66!important;
}}

/* StayWise Predict page polish. Scoped so the other sections keep their layout. */
body:has(.st-key-prediction_page) .st-key-top_navigation{{
 min-height:4.3rem!important;margin-bottom:1.1rem!important;padding-top:.58rem!important;padding-bottom:.58rem!important;
}}
body:has(.st-key-prediction_page) .st-key-top_navigation [data-testid="stHorizontalBlock"]{{
 align-items:center!important;gap:clamp(.25rem,.7vw,.7rem)!important;
}}
body:has(.st-key-prediction_page) .st-key-top_navigation button{{
 min-height:2.8rem!important;padding-inline:clamp(.55rem,1vw,.95rem)!important;font-size:.92rem!important;
}}
body:has(.st-key-prediction_page) .st-key-top_navigation button[kind="primary"]{{
 background:linear-gradient(120deg,#123d4a,#145465)!important;border-color:#50e3d174!important;
 color:#d8fff8!important;box-shadow:0 0 22px #21d8c21c,inset 0 1px #ffffff15!important;
}}
body:has(.st-key-prediction_page) .st-key-top_navigation button[kind="primary"]::after{{
 bottom:-.53rem!important;height:3px!important;background:linear-gradient(90deg,#23cdb9,#83f7e7)!important;
 box-shadow:0 0 13px #40e8d477!important;
}}
.st-key-prediction_page{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;overflow:visible!important}}
.prediction-header{{
 display:grid!important;grid-template-columns:minmax(0,1.4fr) minmax(240px,.6fr)!important;align-items:center!important;
 gap:clamp(1.25rem,3vw,2.5rem)!important;min-height:230px;padding:clamp(1.5rem,3vw,2.4rem)!important;
 margin:.4rem 0 1.4rem!important;border-radius:26px!important;
 background:radial-gradient(ellipse at 82% 18%,#21d6c22d,transparent 35%),linear-gradient(118deg,#0c1727,#12253a 65%,#0b1828)!important;
 box-shadow:0 24px 60px #01060d55,inset 0 1px #ffffff0c!important;animation:predictHeroIn .65s cubic-bezier(.2,.7,.25,1) both;
}}
.prediction-header h1{{font-size:clamp(2.65rem,4.1vw,3.5rem)!important;line-height:1.04!important;letter-spacing:-.055em!important;margin:.6rem 0 .75rem!important}}
.prediction-header p{{max-width:690px!important;font-size:1.05rem!important;line-height:1.7!important;color:#c6d5e3!important}}
.prediction-header .section-kicker{{font-size:.82rem!important;letter-spacing:.16em!important;color:#75eddd!important}}
.page-header-art{{position:relative!important;justify-self:end!important;width:min(100%,330px)!important;height:180px!important;border:1px solid #8cebe742!important;border-radius:21px!important;overflow:hidden!important;background:#091522!important;box-shadow:0 20px 48px #02060d62,0 0 30px #1cd6c61c!important}}
.page-header-art::after{{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(0deg,#06111bd9,transparent 58%),linear-gradient(115deg,#24dfc41c,transparent 55%)}}
.page-header-art img{{width:100%!important;height:100%!important;object-fit:cover!important;object-position:center 54%!important;opacity:.84!important}}
.page-header-art span{{position:absolute!important;z-index:1!important;left:1rem!important;bottom:.85rem!important;color:#d9fff9!important;font-size:.74rem!important;font-weight:850!important;letter-spacing:.14em!important}}
.st-key-prediction_form_panel{{padding:clamp(1rem,2vw,1.6rem)!important;border-radius:25px!important;border-color:#9bdeed2b!important;background:radial-gradient(ellipse at 5% 0%,#18c6b414,transparent 32%),linear-gradient(145deg,#101e30,#0b1523)!important;box-shadow:0 23px 58px #02070f46,inset 0 1px #ffffff0a!important;min-width:0!important}}
.st-key-prediction_form_panel [data-testid="stForm"]{{padding:1.15rem!important;border:1px solid #98ddeb1b!important;border-radius:20px!important;background:linear-gradient(145deg,#091523b8,#0c1928c9)!important;box-shadow:inset 0 1px #ffffff07!important}}
.st-key-prediction_form_panel [data-testid="stMarkdownContainer"] h4{{margin:1.15rem 0 .6rem!important;padding:0 0 .7rem!important;border-bottom:1px solid #a2d8e51d!important;color:#eef8ff!important;font-size:1.38rem!important;font-weight:760!important;letter-spacing:-.035em!important;line-height:1.25!important}}
.st-key-prediction_form_panel [data-testid="stMarkdownContainer"] h4:first-child{{margin-top:.15rem!important}}
.st-key-prediction_form_panel [data-testid="stCaptionContainer"] p{{margin:.18rem 0 .85rem!important;color:#9fb4c8!important;font-size:.9rem!important;line-height:1.55!important}}
.st-key-prediction_form_panel [data-testid="stWidgetLabel"] p,.st-key-prediction_form_panel label{{color:#dce9f5!important;font-size:.98rem!important;font-weight:650!important;line-height:1.4!important}}
.st-key-prediction_form_panel div[data-baseweb="select"]>div,
.st-key-prediction_form_panel div[data-baseweb="input"]>div,
.st-key-prediction_form_panel div[data-baseweb="textarea"]>div{{
 min-height:3rem!important;border:1px solid #8daabd35!important;border-radius:12px!important;
 background:linear-gradient(145deg,#101d2d,#0b1725)!important;box-shadow:inset 0 1px #ffffff08!important;
}}
.st-key-prediction_form_panel div[data-baseweb="select"]>div:hover,
.st-key-prediction_form_panel div[data-baseweb="input"]>div:hover{{border-color:#64dcca79!important}}
.st-key-prediction_form_panel div[data-baseweb="select"] input,
.st-key-prediction_form_panel div[data-baseweb="input"] input,
.st-key-prediction_form_panel div[data-baseweb="select"] [role="combobox"]{{color:#f0f7ff!important;font-size:1rem!important}}
.st-key-prediction_form_panel [data-testid="stNumberInput"] button{{
 min-height:2.8rem!important;border-color:#8daabd35!important;background:#122237!important;color:#bdeee7!important;
 transition:background .18s ease,border-color .18s ease,transform .18s ease!important;
}}
.st-key-prediction_form_panel [data-testid="stNumberInput"] button:hover{{background:#17404b!important;border-color:#53d9c878!important}}
.st-key-prediction_form_panel [data-testid="stSlider"]{{padding:.2rem .15rem .45rem}}
.st-key-prediction_form_panel [data-testid="stSlider"] [role="slider"]{{border:2px solid #e8fffb!important;background:#22c7b3!important;box-shadow:0 0 0 5px #27d7c324,0 0 18px #26d7c264!important}}
.st-key-prediction_form_panel [data-testid="stSlider"] [data-testid="stTickBar"]{{background:#ffffff14!important}}
.st-key-prediction_form_panel [data-testid="stSlider"] [data-testid="stTickBar"]>div{{background:linear-gradient(90deg,#12a99d,#3ae6d0)!important}}
.st-key-prediction_form_panel [data-testid="stSlider"] [data-testid="stMarkdownContainer"]{{color:#91a8bb!important;font-size:.84rem!important}}
.st-key-prediction_form_panel [data-testid="stDeckGlJsonChart"]{{width:100%!important;max-width:100%!important;height:245px!important;border:1px solid #75d9dc40!important;border-radius:19px!important;overflow:hidden!important;background:#081421!important;box-shadow:0 18px 38px #02070d40,inset 0 1px #ffffff0a!important}}
.st-key-prediction_form_panel [data-testid="stDeckGlJsonChart"] canvas{{max-width:100%!important}}
.st-key-prediction_form_panel [data-testid="stFormSubmitButton"]{{margin-top:1rem!important}}
.st-key-prediction_form_panel [data-testid="stFormSubmitButton"] button{{
 min-height:3.25rem!important;border:1px solid #66f2de!important;border-radius:999px!important;
 background:linear-gradient(110deg,#0ea99b,#20cdb5)!important;color:#f4fffd!important;
 font-size:1rem!important;font-weight:780!important;letter-spacing:.01em!important;
 box-shadow:0 10px 25px #04aa9830,inset 0 1px #ffffff50!important;
 transition:transform .2s ease,box-shadow .2s ease,filter .2s ease!important;
}}
.st-key-prediction_form_panel [data-testid="stFormSubmitButton"] button:hover{{transform:translateY(-2px)!important;filter:brightness(1.08)!important;box-shadow:0 14px 30px #04aa984b,0 0 20px #28dfc522!important}}
.st-key-prediction_aside{{position:relative!important;top:auto!important;margin:1.2rem 0 1.7rem!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important}}
.prediction-aside{{padding:clamp(1.2rem,2vw,1.7rem)!important;border:1px solid #83dfe138!important;border-radius:23px!important;background:radial-gradient(ellipse at 95% 0%,#18c7b31c,transparent 35%),linear-gradient(145deg,#112238,#0b1625)!important;box-shadow:0 20px 50px #02060d42,inset 0 1px #ffffff0c!important}}
.prediction-aside-kicker{{font-size:.82rem!important;letter-spacing:.16em!important;color:#72ebdc!important}}
.prediction-aside h3{{margin:.65rem 0!important;font-size:1.7rem!important;line-height:1.2!important;letter-spacing:-.035em!important;color:#f1f8ff!important}}
.prediction-aside p{{font-size:1rem!important;color:#b9cbd9!important}}
.prediction-aside-step{{margin-top:.8rem!important;padding-top:.8rem!important;border-color:#a1ddea20!important;font-size:.95rem!important;line-height:1.55!important;color:#d0dfeb!important}}
.prediction-aside-step b{{width:30px!important;height:30px!important;border:1px solid #37d8c345!important;background:#19c3ae16!important;color:#78efdf!important;font-size:.92rem!important}}
.st-key-prediction_page [data-testid="stPlotlyChart"]{{max-width:100%!important;min-width:0!important;overflow:hidden!important}}
.st-key-prediction_result_panel{{margin:1.5rem 0 2rem!important;padding:clamp(1rem,2.4vw,2rem)!important;border-radius:25px!important}}
.prediction-page-footer{{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin:2.5rem 0 .3rem;padding:1.15rem .2rem .25rem;border-top:1px solid #9bdbea22;color:#9eb1c3;font-size:.86rem;line-height:1.5}}
.prediction-page-footer-brand{{display:flex;align-items:center;gap:.7rem;color:#eaf4fd;font-weight:780}}
.prediction-page-footer-mark{{display:grid;place-items:center;width:35px;height:35px;border:1px solid #50dbc98a;border-radius:12px;background:linear-gradient(145deg,#17364a,#0c1a2b);color:#83f1e1;font-size:1rem;font-weight:900}}
.prediction-page-footer small{{display:block;color:#8098ac;font-size:.74rem;font-weight:650;letter-spacing:.1em}}
@keyframes predictHeroIn{{from{{opacity:0;transform:translateY(13px)}}to{{opacity:1;transform:translateY(0)}}}}
@media(max-width:900px){{
 .prediction-header{{grid-template-columns:minmax(0,1fr) minmax(205px,.72fr)!important;min-height:205px!important}}
 .page-header-art{{width:100%!important;max-width:290px!important;height:155px!important}}
 .st-key-prediction_aside{{position:relative!important;top:auto!important}}
}}
@media(max-width:760px){{
 .st-key-prediction_page{{overflow:visible!important}}
 .prediction-header{{grid-template-columns:minmax(0,1fr)!important;gap:1.1rem!important;padding:1.35rem!important}}
 .prediction-header h1{{font-size:clamp(2.2rem,8vw,3rem)!important}}
 .prediction-header p{{font-size:1rem!important}}
 .page-header-art{{justify-self:stretch!important;width:100%!important;max-width:none!important;height:clamp(155px,40vw,220px)!important}}
 .st-key-prediction_form_panel{{padding:1rem!important}}
 .st-key-prediction_form_panel [data-testid="stForm"]{{padding:.8rem!important}}
 .st-key-prediction_form_panel [data-testid="stDeckGlJsonChart"]{{height:230px!important}}
 .prediction-page-footer{{align-items:flex-start;flex-direction:column;gap:.65rem}}
}}
@media(max-width:520px){{
 .prediction-header{{padding:1.1rem!important;border-radius:20px!important}}
 .prediction-header h1{{font-size:2.2rem!important}}
 .st-key-prediction_form_panel{{padding:.8rem!important;border-radius:20px!important}}
 .st-key-prediction_form_panel [data-testid="stForm"]{{padding:.55rem!important}}
 .st-key-prediction_form_panel [data-testid="stMarkdownContainer"] h4{{font-size:1.18rem!important}}
 .st-key-prediction_form_panel [data-testid="stDeckGlJsonChart"]{{height:210px!important;border-radius:15px!important}}
 .prediction-aside h3{{font-size:1.4rem!important}}
 .st-key-prediction_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}
 .st-key-prediction_page [data-testid="column"]{{width:100%!important;max-width:100%!important}}
}}
@media(prefers-reduced-motion:reduce){{
 .prediction-header{{animation:none!important}}
 .st-key-prediction_page *,body:has(.st-key-prediction_page) .st-key-top_navigation *{{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}
}}

/* Prediction results: price first, then market context and comparison tools. */
.st-key-prediction_result_panel{{
 position:relative!important;isolation:isolate!important;overflow:hidden!important;
 border:1px solid #7ce2d32d!important;
 background:radial-gradient(ellipse at 8% 0%,#13c4b51b,transparent 34%),linear-gradient(145deg,#0a1421,#0e1b2b 56%,#0a1523)!important;
 box-shadow:0 26px 72px #02070d5c,inset 0 1px #ffffff09!important;
}}
.st-key-prediction_result_panel h3{{color:#f0f7ff!important;font-size:1.55rem!important;line-height:1.25!important}}
.st-key-prediction_result_panel .result-card{{
 position:relative!important;isolation:isolate!important;overflow:hidden!important;min-height:210px!important;
 margin:.75rem 0 1.2rem!important;padding:clamp(1.45rem,3vw,2.2rem)!important;
 border:1px solid #55dece67!important;border-radius:24px!important;
 background:radial-gradient(ellipse at 88% 8%,#39dfcb22,transparent 36%),linear-gradient(115deg,#10253a 0%,#0e4c56 54%,#087d79 100%)!important;
 box-shadow:0 22px 50px #02121970,0 0 34px #19cbb51c,inset 0 1px #e0fffb20!important;
}}
.st-key-prediction_result_panel .result-card::before{{
 content:"";position:absolute;z-index:-1;inset:0;pointer-events:none;
 background:linear-gradient(120deg,transparent 22%,#b9fff10a 48%,transparent 70%),radial-gradient(ellipse at 5% 100%,#26d5c318,transparent 44%);
}}
.st-key-prediction_result_panel .result-card::after{{animation-duration:1.05s!important;opacity:.7!important}}
.result-card-head{{align-items:center!important;margin-bottom:.42rem!important}}
.result-label{{color:#c7f9f1!important;font-size:.88rem!important;font-weight:820!important;letter-spacing:.14em!important;line-height:1.4!important}}
.ready-pill{{padding:.42rem .75rem!important;border:1px solid #a1f3e35a!important;background:#0a283899!important;color:#d7fff8!important;font-size:.82rem!important;box-shadow:inset 0 1px #ffffff13!important}}
.result-price{{display:flex!important;align-items:baseline!important;gap:.02em!important;margin:.15rem 0 .55rem!important;color:#f4fffc!important;font-size:clamp(4rem,6.2vw,4.75rem)!important;font-weight:850!important;line-height:1.02!important;letter-spacing:-.065em!important;font-variant-numeric:tabular-nums}}
.result-price .price-currency{{margin-right:.04em;font-size:.65em!important;font-weight:760!important;letter-spacing:-.04em!important;color:#b8fff2!important}}
.result-price .price-number{{color:#fbfffe!important}}
.result-price .price-unit{{margin-left:.3rem;font-size:1rem!important;font-weight:650!important;letter-spacing:0!important;color:#c4eee9!important;white-space:nowrap}}
.result-sub{{color:#d6fff6!important;font-size:1rem!important;font-weight:580!important;line-height:1.5!important}}
.st-key-prediction_result_panel [data-testid="stHorizontalBlock"]{{
 display:flex!important;align-items:stretch!important;gap:clamp(.65rem,1.4vw,1rem)!important;width:100%!important;min-width:0!important;
}}
.st-key-prediction_result_panel [data-testid="column"]{{display:flex!important;flex:1 1 0!important;width:0!important;min-width:0!important;max-width:none!important}}
.st-key-prediction_result_panel [data-testid="stMetric"]{{
 display:flex!important;flex:1 1 auto!important;flex-direction:column!important;justify-content:center!important;
 min-height:132px!important;height:100%!important;padding:1.1rem 1.2rem!important;
 border:1px solid #91d9e82b!important;border-radius:18px!important;
 background:radial-gradient(ellipse at 100% 0%,#1cc8b00e,transparent 43%),linear-gradient(145deg,#102035,#0b1624)!important;
 box-shadow:0 14px 32px #02070e38,inset 0 1px #ffffff09!important;
 transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease!important;
}}
.st-key-prediction_result_panel [data-testid="stMetric"]:hover{{transform:translateY(-3px)!important;border-color:#46d9c46a!important;box-shadow:0 18px 36px #02070e48,0 0 22px #23d8c510!important}}
.st-key-prediction_result_panel [data-testid="stMetricLabel"]{{color:#aabed0!important;font-size:.9rem!important;font-weight:650!important;line-height:1.4!important}}
.st-key-prediction_result_panel [data-testid="stMetricValue"]{{color:#f1f8ff!important;font-size:clamp(1.35rem,2vw,1.8rem)!important;font-weight:780!important;line-height:1.2!important;overflow-wrap:anywhere}}
.st-key-prediction_result_panel [data-testid="stMetricDelta"]{{font-size:.82rem!important}}
.st-key-prediction_result_panel [data-testid="stMarkdownContainer"] h4{{margin:1.45rem 0 .7rem!important;color:#edf7ff!important;font-size:1.42rem!important;line-height:1.3!important;letter-spacing:-.03em!important}}
.st-key-prediction_result_panel [data-testid="stPlotlyChart"]{{
 width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;
 padding:.7rem!important;border:1px solid #8bd9e22a!important;border-radius:20px!important;
 background:linear-gradient(145deg,#0a1422,#0c1827)!important;box-shadow:0 16px 38px #02070e42,inset 0 1px #ffffff07!important;overflow:hidden!important;
}}
.similar-group-note{{display:flex;align-items:flex-start;gap:.7rem;margin:.75rem 0 1.1rem!important;padding:.8rem .95rem!important;border:1px solid #8ed7e21c!important;border-radius:14px!important;background:#0b1928c9!important;color:#b8cad9!important;font-size:.9rem!important;line-height:1.58!important}}
.similar-group-icon{{display:grid;place-items:center;flex:none;width:23px;height:23px;border:1px solid #51d8c847;border-radius:50%;background:#20cdb412;color:#8ff2e3;font-size:.78rem;font-weight:850}}
.error-range-card{{display:flex;align-items:flex-start;gap:.9rem;margin:1.1rem 0!important;padding:1rem 1.1rem!important;border:1px solid #6cadd034!important;border-radius:17px!important;background:radial-gradient(ellipse at 0% 0%,#31c5c415,transparent 42%),linear-gradient(120deg,#10243a,#0c1929)!important;box-shadow:inset 0 1px #ffffff08!important}}
.error-range-icon{{display:grid;place-items:center;flex:none;width:34px;height:34px;border:1px solid #45d8cb55;border-radius:12px;background:#16b8a91a;color:#83f3e5;font-size:1.1rem;font-weight:850}}
.error-range-title{{margin:0 0 .22rem;color:#e9f6ff;font-size:1rem;font-weight:760;line-height:1.4}}
.error-range-card p{{margin:0!important;color:#afc2d2!important;font-size:.92rem!important;line-height:1.6!important}}
.error-range-card strong{{color:#7ff0df!important;font-size:1.02rem!important;font-weight:800!important;white-space:normal}}
.st-key-prediction_result_panel [data-testid="stExpander"]{{
 margin:1.2rem 0 .3rem!important;border:1px solid #75d4d53d!important;border-radius:19px!important;
 background:linear-gradient(140deg,#102238,#0b1726)!important;box-shadow:0 16px 38px #02070e35,inset 0 1px #ffffff08!important;
 transition:border-color .2s ease,box-shadow .2s ease,transform .2s ease!important;
}}
.st-key-prediction_result_panel [data-testid="stExpander"]:hover{{border-color:#41d9c579!important;box-shadow:0 20px 42px #02070e45,0 0 22px #1ad3c411!important;transform:translateY(-1px)}}
.st-key-prediction_result_panel [data-testid="stExpander"] summary{{min-height:3.8rem!important;padding:.45rem 1.1rem!important;color:#eaf6ff!important;font-size:1.05rem!important;font-weight:760!important;letter-spacing:-.01em!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] summary svg{{color:#6fe9d8!important;transition:transform .2s ease!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] details[open] summary svg{{transform:rotate(90deg)}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{padding:.35rem 1.1rem 1.2rem!important;animation:compareDetailsIn .24s ease-out both}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stForm"]{{padding:1rem!important;border:1px solid #84dce320!important;border-radius:15px!important;background:#071321bd!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stWidgetLabel"] p{{color:#d6e5f1!important;font-size:.94rem!important;font-weight:620!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] div[data-baseweb="select"]>div,
.st-key-prediction_result_panel [data-testid="stExpander"] div[data-baseweb="input"]>div{{background:#101e2e!important;border-color:#88b9cf3c!important;border-radius:11px!important}}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stFormSubmitButton"] button{{min-height:3rem!important;border-radius:999px!important}}
@keyframes compareDetailsIn{{from{{opacity:0;transform:translateY(-5px)}}to{{opacity:1;transform:translateY(0)}}}}
@media(max-width:760px){{
 .st-key-prediction_result_panel [data-testid="stHorizontalBlock"]{{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:.7rem!important}}
 .st-key-prediction_result_panel [data-testid="column"]{{width:auto!important;max-width:100%!important}}
 .st-key-prediction_result_panel [data-testid="stMetric"]{{min-height:118px!important;padding:.9rem!important}}
 .result-price{{font-size:clamp(3.5rem,12vw,4.4rem)!important}}
}}
@media(max-width:520px){{
 .st-key-prediction_result_panel{{padding:.85rem!important;border-radius:20px!important}}
 .st-key-prediction_result_panel [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important}}
 .st-key-prediction_result_panel [data-testid="stMetric"]{{min-height:96px!important}}
 .result-card-head{{align-items:flex-start!important;flex-direction:column!important;gap:.65rem!important}}
 .result-price{{font-size:clamp(3.35rem,17vw,4.1rem)!important}}
 .result-price .price-unit{{font-size:.85rem!important}}
 .result-sub{{font-size:.9rem!important}}
 .st-key-prediction_result_panel [data-testid="stMarkdownContainer"] h4{{font-size:1.22rem!important}}
 .st-key-prediction_result_panel [data-testid="stPlotlyChart"]{{padding:.25rem!important;border-radius:15px!important}}
 .similar-group-note,.error-range-card{{padding:.8rem!important;font-size:.85rem!important}}
 .st-key-prediction_result_panel [data-testid="stExpander"] summary{{font-size:.95rem!important;padding-inline:.8rem!important}}
}}
@media(prefers-reduced-motion:reduce){{
 .st-key-prediction_result_panel .result-card::after{{animation:none!important}}
 .st-key-prediction_result_panel [data-testid="stMetric"]{{transition:none!important}}
 .st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stExpanderDetails"]{{animation:none!important}}
}}

/* Market Insights: real chart cards sized to the Plotly canvas.  A previous
   overflow:visible + custom modebar CSS fought Plotly's intrinsic SVG sizing,
   creating nested scrollbars and hiding its SVG toolbar icons. */
.st-key-market_insights_page{{width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important}}
.st-key-market_insights_page .market-section-title{{margin-top:1.35rem!important;font-size:1.38rem!important;line-height:1.3!important}}
.st-key-market_insights_page .market-section-note{{max-width:940px!important;font-size:.92rem!important;line-height:1.6!important}}
.st-key-market_insights_page [data-testid="stHorizontalBlock"]{{align-items:stretch!important;gap:1.2rem!important}}
.st-key-market_insights_page [data-testid="stMarkdownContainer"] h4{{margin:1.15rem 0 .7rem!important;color:#edf7ff!important;font-size:1.25rem!important;line-height:1.35!important;letter-spacing:-.025em!important}}
.st-key-market_insights_page [data-testid="stPlotlyChart"]{{
 width:100%!important;height:416px!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;
 padding:7px!important;overflow:hidden!important;border:1px solid #9bdbea22!important;border-radius:16px!important;
 background:#07111dc4!important;box-shadow:inset 0 1px #ffffff08!important;
 transition:border-color .2s ease,box-shadow .2s ease,transform .2s ease!important;
}}
.st-key-market_insights_page [data-testid="stPlotlyChart"]:hover{{border-color:#48d6c577!important;box-shadow:0 12px 28px #02070e32,0 0 18px #31e6d00e,inset 0 1px #ffffff0b!important;transform:translateY(-2px)}}
.st-key-market_insights_page [data-testid="stPlotlyChart"] > div,
.st-key-market_insights_page [data-testid="stPlotlyChart"] .js-plotly-plot,
.st-key-market_insights_page [data-testid="stPlotlyChart"] .plot-container,
.st-key-market_insights_page [data-testid="stPlotlyChart"] .svg-container{{
 width:100%!important;height:400px!important;max-width:100%!important;min-width:0!important;overflow:hidden!important;box-sizing:border-box!important;
}}
.st-key-market_price_distribution_card{{
 width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;
 margin:1.25rem 0 .7rem!important;padding:0!important;
 border:0!important;border-radius:0!important;background:transparent!important;box-shadow:none!important;
}}
.st-key-market_price_distribution_card [data-testid="stPlotlyChart"]{{background:#07111dc4!important}}
.st-key-market_insights_page [data-testid="stPlotlyChart"] g.hovertext rect{{fill:#101d2d!important;stroke:#39cdbb!important;stroke-width:1px!important}}
.st-key-market_insights_page [data-testid="stPlotlyChart"] g.hovertext text{{fill:#eaf4fc!important;font-family:Inter,Aptos,"Segoe UI",sans-serif!important;font-size:13px!important}}
@media(max-width:760px){{
 .st-key-market_insights_page [data-testid="stHorizontalBlock"]{{grid-template-columns:minmax(0,1fr)!important;gap:.45rem!important}}
 .st-key-market_insights_page [data-testid="stPlotlyChart"]{{padding:5px!important}}
 .st-key-market_price_distribution_card{{padding:0!important}}
}}
@media(prefers-reduced-motion:reduce){{.st-key-market_insights_page [data-testid="stPlotlyChart"]{{transition:none!important;transform:none!important}}}}

</style>
""", unsafe_allow_html=True)

if not dark:
    st.markdown("""
<style>
:root{color-scheme:light;--sw-page:#F7F8FC;--sw-card:#FFFFFF;--sw-secondary:#EEF0F7;--sw-indigo-soft:#EFEEFF;--sw-cyan-soft:#E7F6F5;--sw-coral-soft:#FFF0EA;--sw-text:#20243A;--sw-secondary-text:#626981;--sw-muted:#858BA0;--sw-indigo:#625BEE;--sw-indigo-hover:#5149D8;--sw-indigo-light:#8179F5;--sw-cyan:#13A8A8;--sw-coral:#F08C69;--sw-purple:#8B7CF6;--sw-sky:#42B8D5;--sw-amber:#E5A84B;--sw-slate-blue:#8493AD;--sw-border:#E5E8F0;--sw-border-strong:#D6DAE7;--sw-shadow:0 8px 24px rgba(32,36,58,.07)}
.stApp,[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 14% 0%,#625BEE12,transparent 36%),var(--sw-page)!important;color:var(--sw-text)!important}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp label,.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stCaptionContainer"] p{color:var(--sw-text)!important}
.stApp [data-testid="stCaptionContainer"] p,.stApp small{color:var(--sw-muted)!important}
.stApp [data-testid="stMetric"],.stApp [data-testid="stForm"],.stApp [data-testid="stExpander"],.stApp [data-testid="stDataFrame"],.stApp [data-testid="stTable"]{background:var(--sw-card)!important;border-color:var(--sw-border)!important;color:var(--sw-text)!important;box-shadow:var(--sw-shadow)!important}
.stApp [data-testid="stMetricLabel"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stMetricDelta"]{color:var(--sw-text)!important}
.stApp div[data-baseweb="select"]>div,.stApp div[data-baseweb="input"]>div,.stApp div[data-baseweb="textarea"]>div{background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-text)!important}
.stApp div[data-baseweb="select"] input,.stApp div[data-baseweb="input"] input,.stApp textarea,.stApp [data-testid="stWidgetLabel"]{color:var(--sw-text)!important}
[data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"]{background:var(--sw-card)!important;color:var(--sw-text)!important}
[role="option"],[data-baseweb="menu"] li{color:var(--sw-text)!important}
.stApp button[kind="secondary"],.stApp .stDownloadButton button{background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-indigo)!important;box-shadow:0 3px 9px #20243A0A!important}
.stApp button[kind="secondary"]:hover,.stApp .stDownloadButton button:hover{background:var(--sw-indigo-soft)!important;border-color:var(--sw-indigo)!important;color:var(--sw-indigo-hover)!important}
.stApp button[kind="primary"],.stApp [data-testid="stFormSubmitButton"] button{background:var(--sw-indigo)!important;border-color:var(--sw-indigo)!important;color:#FFFFFF!important}
.stApp button[kind="primary"]:hover,.stApp [data-testid="stFormSubmitButton"] button:hover{background:var(--sw-indigo-hover)!important;border-color:var(--sw-indigo-hover)!important;color:#FFFFFF!important}
.stApp [data-testid="stRadio"] [role="radio"],.stApp button[role="tab"]{color:#334455!important}
.stApp [data-testid="stAlert"]{color:#172331!important}

/* Matching top navigation and optional expanded sidebar */
.st-key-top_navigation::before{background:linear-gradient(105deg,#FFFFFFFA,#F7F8FCFA)!important;border-color:var(--sw-border)!important;box-shadow:0 8px 24px #20243A0D!important}
.st-key-top_navigation .nav-brand,.st-key-top_navigation .nav-brand-name{color:var(--sw-text)!important}
.st-key-top_navigation .nav-brand-name small{color:var(--sw-secondary-text)!important}
.st-key-top_navigation .nav-logo{background:var(--sw-indigo-soft)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-indigo)!important;box-shadow:0 4px 12px #625BEE20!important}
.st-key-top_navigation button[kind="secondary"]{background:transparent!important;border-color:transparent!important;color:var(--sw-secondary-text)!important;box-shadow:none!important}
.st-key-top_navigation button[kind="secondary"]:hover{background:var(--sw-indigo-soft)!important;border-color:#625BEE55!important;color:var(--sw-indigo)!important}
.st-key-top_navigation button[kind="primary"]{background:var(--sw-indigo)!important;border-color:var(--sw-indigo)!important;color:#FFFFFF!important;box-shadow:0 5px 16px #625BEE32!important}
.st-key-top_navigation button[kind="primary"]:hover{background:var(--sw-indigo-hover)!important;border-color:var(--sw-indigo-hover)!important;color:#FFFFFF!important}
.st-key-top_navigation button[kind="primary"]::after{background:var(--sw-cyan)!important;box-shadow:0 0 12px #13A8A855!important}
.st-key-top_navigation [data-testid="column"]:nth-child(7) button{color:var(--sw-indigo)!important;background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important}
.stSidebar,[data-testid="stSidebar"]{background:var(--sw-card)!important;border-right:1px solid var(--sw-border)!important}
[data-testid="stSidebar"] *{color:var(--sw-text)!important}
[data-testid="stSidebar"] button[aria-current="page"]{background:var(--sw-indigo-soft)!important;color:var(--sw-indigo)!important}

/* Home: bright reading surface while retaining the cinematic photo panel. */
.home-hero{border-color:var(--sw-border)!important;background:radial-gradient(circle at 2% 0%,#625BEE12,transparent 38%),linear-gradient(135deg,var(--sw-card),var(--sw-secondary))!important;box-shadow:0 20px 50px #20243A12!important}
.home-hero-copy h1,.home-hero-copy h1 span{color:var(--sw-text)!important}
.home-hero-copy h1 .hero-emphasis{color:var(--sw-indigo)!important;text-shadow:none!important}
.home-hero-copy p,.home-section-intro p,.home-platform-heading p{color:var(--sw-secondary-text)!important}
.home-platform-heading h2{color:var(--sw-text)!important}
.st-key-home_feature_prediction,.st-key-home_feature_market,.st-key-home_feature_explain{border-color:var(--sw-border)!important;background:linear-gradient(145deg,var(--sw-card),#F9FAFD)!important;box-shadow:var(--sw-shadow)!important}
.platform-feature-overline{color:var(--sw-secondary-text)!important}
.platform-feature-title{color:var(--sw-text)!important}
.platform-feature-description{color:var(--sw-secondary-text)!important}
.platform-data-preview,.platform-impact-preview,.st-key-home_prediction_preview{border-color:var(--sw-border)!important;background:var(--sw-card)!important;box-shadow:inset 0 1px #fff,0 8px 20px #20243A0A!important}
.platform-preview-heading strong,.platform-data-row,.platform-impact-row,.platform-chart-caption{color:var(--sw-secondary-text)!important}
.platform-preview-kicker{color:var(--sw-indigo)!important}
.platform-preview-period{background:var(--sw-indigo-soft)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-indigo)!important}
.platform-data-track,.platform-impact-track{background:var(--sw-secondary)!important;box-shadow:inset 0 1px 2px #20243A12!important}
.platform-data-track i,.platform-impact-track i{background:linear-gradient(90deg,var(--sw-indigo),var(--sw-cyan))!important;box-shadow:none!important}
.st-key-home_footer{border-color:var(--sw-border)!important;background:linear-gradient(145deg,var(--sw-card),var(--sw-secondary))!important;box-shadow:var(--sw-shadow)!important}
.home-footer-brand,.home-footer-nav-title{color:var(--sw-text)!important}
.st-key-home_footer p,.st-key-home_footer .home-footer-description{color:var(--sw-secondary-text)!important}
.st-key-home_footer .home-footer-disclaimer{background:var(--sw-cyan-soft)!important;border-color:#13A8A855!important;color:var(--sw-secondary-text)!important}

/* Shared light cards for Prediction, Insights, Explain AI, and About. */
.prediction-header,.market-header,.explain-header,.st-key-about_hero_group{border-color:var(--sw-border)!important;background:linear-gradient(135deg,var(--sw-card),var(--sw-secondary))!important;box-shadow:var(--sw-shadow)!important}
.prediction-header h1,.market-header h1,.explain-header h1,.about-hero h1{color:var(--sw-text)!important}
.prediction-header p,.market-header p,.explain-header p,.about-hero p{color:var(--sw-secondary-text)!important}
.st-key-prediction_form_panel,.st-key-market_filter_panel,.st-key-market_map_card,.st-key-explain_global_card,.about-solution-card,.about-tech-group,.about-data-band,.about-footer-shell{border-color:var(--sw-border)!important;background:linear-gradient(145deg,var(--sw-card),#F9FAFD)!important;box-shadow:var(--sw-shadow)!important}
.st-key-prediction_form_panel [data-testid="stForm"],.st-key-prediction_result_panel [data-testid="stExpander"],.st-key-explain_model_transparency [data-testid="stExpander"]{background:var(--sw-card)!important;border-color:var(--sw-border)!important;color:var(--sw-text)!important}
.prediction-aside,.market-insight-card,.explain-feature-art,.explain-feature-item,.explain-estimate-card,.explain-kpi,.explain-visual-card,.explain-limitations,.about-data-band,.about-step,.about-tech-card{border-color:var(--sw-border)!important;background:var(--sw-card)!important;box-shadow:0 7px 20px #20243A0A!important}
.prediction-aside h3,.prediction-aside-step,.market-section-title,.market-insight-value,.explain-visual-card-head,.explain-global-title,.explain-inputs-title,.explain-kpi-value,.explain-feature-item,.st-key-explain_model_transparency [data-testid="stExpander"] summary,.about-solution-card h3,.about-tech-group h3,.about-data-band h3,.about-step h3,.about-tech-card h3{color:var(--sw-text)!important}
.prediction-aside p,.prediction-aside-step,.market-section-note,.market-insight-detail,.explain-feature-item,.explain-profile-caption,.explain-kpi-note,.explain-visual-card-note,.explain-global-note,.explain-limitations,.about-solution-card p,.about-tech-group p,.about-data-band p,.about-step p,.about-tech-card p{color:var(--sw-secondary-text)!important}
.explain-kpi-label,.explain-estimate-kicker,.explain-global-eyebrow{color:var(--sw-indigo)!important}
.explain-kpi:nth-child(2){background:var(--sw-indigo-soft)!important;border-color:#625BEE45!important}
.explain-section-title,.explain-empty h2{color:var(--sw-text)!important}
.explain-section-note,.explain-empty p{color:var(--sw-secondary-text)!important}
.explain-empty{border-color:var(--sw-border)!important;background:linear-gradient(145deg,var(--sw-card),var(--sw-cyan-soft))!important;box-shadow:var(--sw-shadow)!important}
.explain-empty-note{background:var(--sw-indigo-soft)!important;color:var(--sw-indigo)!important;border-color:#625BEE35!important}
.explain-feature-item{background:var(--sw-secondary)!important}
.explain-reason{background:var(--sw-card)!important;border-color:var(--sw-border)!important}
.explain-reason-value{color:var(--sw-text)!important}
.explain-reason-detail{color:var(--sw-secondary-text)!important}
.st-key-explainable_page [data-testid="stMetric"],.st-key-market_insights_page [data-testid="stMetric"],.st-key-prediction_result_panel [data-testid="stMetric"]{background:var(--sw-card)!important;border-color:var(--sw-border)!important;box-shadow:var(--sw-shadow)!important}
.st-key-explainable_page [data-testid="stMetricLabel"],.st-key-explainable_page [data-testid="stMetricValue"],.st-key-market_insights_page [data-testid="stMetricLabel"],.st-key-market_insights_page [data-testid="stMetricValue"],.st-key-prediction_result_panel [data-testid="stMetricLabel"],.st-key-prediction_result_panel [data-testid="stMetricValue"]{color:var(--sw-text)!important}
.st-key-market_insights_page [data-testid="stPlotlyChart"],.st-key-explainable_page [data-testid="stPlotlyChart"],.st-key-prediction_result_panel [data-testid="stPlotlyChart"]{background:var(--sw-card)!important;border-color:var(--sw-border)!important;box-shadow:0 5px 16px #20243A08!important}
.st-key-market_insights_page [data-testid="stMarkdownContainer"] h4,.st-key-explainable_page [data-testid="stMarkdownContainer"] h4,.st-key-explain_model_transparency [data-testid="stExpander"] summary{color:var(--sw-text)!important}
.explain-limitations,.similar-group-note,.error-range-card{background:var(--sw-secondary)!important;border-color:var(--sw-border)!important;color:var(--sw-secondary-text)!important}
.similar-group-note strong,.error-range-title{color:var(--sw-text)!important}
.st-key-prediction_result_panel{border-color:var(--sw-border)!important;background:linear-gradient(145deg,var(--sw-card),var(--sw-secondary))!important;box-shadow:0 12px 32px #20243A10!important}
.st-key-prediction_result_panel h3,.st-key-prediction_result_panel [data-testid="stMarkdownContainer"] h4{color:var(--sw-text)!important}
.st-key-prediction_result_panel .result-card{border:1px solid #625BEE35!important;background:linear-gradient(125deg,var(--sw-indigo-soft),#FFFFFF)!important;box-shadow:0 8px 22px #625BEE16!important}
.st-key-prediction_result_panel .result-label,.st-key-prediction_result_panel .result-sub{color:var(--sw-secondary-text)!important}
.st-key-prediction_result_panel .result-price,.st-key-prediction_result_panel .price-number,.st-key-prediction_result_panel .price-currency{color:var(--sw-indigo)!important}
.st-key-prediction_result_panel .ready-pill{background:var(--sw-cyan-soft)!important;border-color:#13A8A855!important;color:#087A7A!important}
.st-key-prediction_result_panel [data-testid="stExpander"] summary,.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stWidgetLabel"] p{color:var(--sw-text)!important}
.st-key-prediction_result_panel [data-testid="stExpander"] [data-testid="stForm"]{background:#F9FAFD!important;border-color:var(--sw-border)!important}
.st-key-prediction_result_panel div[data-baseweb="select"]>div,.st-key-prediction_result_panel div[data-baseweb="input"]>div,.st-key-prediction_form_panel div[data-baseweb="select"] [role="combobox"]{background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-text)!important}
.st-key-prediction_form_panel div[data-baseweb="select"] [role="combobox"],.st-key-prediction_form_panel div[data-baseweb="input"] input,.st-key-prediction_form_panel [data-testid="stWidgetLabel"] p{color:var(--sw-text)!important}
.st-key-prediction_form_panel [data-testid="stSlider"] [data-testid="stTickBar"]{background:var(--sw-secondary)!important}
.st-key-prediction_form_panel [data-testid="stSlider"] [data-testid="stTickBar"]>div{background:linear-gradient(90deg,var(--sw-indigo),var(--sw-cyan))!important}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"]{background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-secondary-text)!important}
.st-key-market_insights_page [data-testid="stRadio"] [role="radio"][aria-checked="true"]{background:var(--sw-indigo-soft)!important;border-color:var(--sw-indigo)!important;color:var(--sw-indigo)!important;box-shadow:0 0 0 2px #625BEE18!important}
.about-step-number,.about-tech-icon{background:var(--sw-cyan-soft)!important;color:var(--sw-cyan)!important;border-color:#13A8A855!important;box-shadow:none!important}
.prediction-page-footer,.prediction-page-footer-brand,.prediction-page-footer small,.about-footer-meta,.about-footer-shell p{color:var(--sw-secondary-text)!important}
.prediction-page-footer-mark{background:var(--sw-indigo-soft)!important;color:var(--sw-indigo)!important;border-color:var(--sw-border-strong)!important}
.about-section h2,.about-section h3,.about-section p,.about-workflow-step h3,.about-workflow-step p,.about-tech-card h3,.about-tech-card p{color:var(--sw-text)!important}
/* Final contrast pass: older component rules are dark-theme specific. */
.stApp .section-kicker,.stApp .about-eyebrow,.stApp .about-solution-kicker,
.stApp .platform-feature-overline,.stApp .home-hero-copy .hero-eyebrow,
.stApp .home-hero .section-kicker,.stApp .prediction-header .section-kicker,
.stApp .market-header .section-kicker,.stApp .explain-header .section-kicker{color:var(--sw-indigo)!important}
.stApp .home-hero-copy h1,.stApp .home-hero-copy h1 span,.stApp .home-hero-copy h1 .hero-emphasis{color:var(--sw-text)!important;text-shadow:none!important}
.stApp .home-hero-copy h1 .hero-emphasis{color:var(--sw-indigo)!important}
.stApp .home-platform-heading .section-kicker,.stApp .about-section .section-kicker{color:var(--sw-indigo)!important}
.stApp .about-solution-icon,.stApp .about-card-mark,.stApp .home-kpi-icon{background:var(--sw-indigo-soft)!important;border-color:#625BEE35!important;color:var(--sw-indigo)!important;box-shadow:none!important}
.stApp .about-solution-card h3,.stApp .about-solution-card p,.stApp .about-solution-kicker,
.stApp .about-tech-card h3,.stApp .about-tech-card p,.stApp .about-step h3,.stApp .about-step p{color:var(--sw-text)!important}
.stApp .about-solution-card p,.stApp .about-tech-card p,.stApp .about-step p{color:var(--sw-secondary-text)!important}
.stApp .about-solution-kicker{color:var(--sw-indigo)!important}
.stApp .about-data-band,.stApp .about-footer-shell,.stApp .st-key-about_footer{background:var(--sw-card)!important;border-color:var(--sw-border)!important;box-shadow:var(--sw-shadow)!important}
.stApp .about-data-topline h3,.stApp .about-data-topline p,.stApp .about-data-source,
.stApp .about-footer-brand strong,.stApp .about-footer-brand div span,.stApp .about-footer-shell p,.stApp .about-footer-meta{color:var(--sw-text)!important}
.stApp .about-data-topline p,.stApp .about-footer-shell p,.stApp .about-footer-meta{color:var(--sw-secondary-text)!important}
.stApp .about-data-source{background:var(--sw-cyan-soft)!important;border-color:#13A8A855!important;color:#087A7A!important}
.stApp .about-data-footnote,.stApp .st-key-home_footer .home-footer-disclaimer{background:var(--sw-cyan-soft)!important;border:1px solid #13A8A855!important;border-left:3px solid var(--sw-cyan)!important;color:var(--sw-secondary-text)!important}
.stApp .about-footer-mark,.stApp .home-footer-mark,.stApp .prediction-page-footer-mark{background:var(--sw-indigo-soft)!important;border-color:#625BEE45!important;color:var(--sw-indigo)!important;box-shadow:none!important}
.stApp .st-key-about_footer button,.stApp .st-key-home_footer button{background:var(--sw-card)!important;border:1px solid var(--sw-border)!important;color:var(--sw-indigo)!important}
.stApp .st-key-about_footer button:hover,.stApp .st-key-home_footer button:hover{background:var(--sw-indigo-soft)!important;border-color:var(--sw-indigo)!important;color:var(--sw-indigo)!important}
.stApp .st-key-prediction_form_panel [data-testid="stMarkdownContainer"] h4{color:var(--sw-text)!important;border-color:var(--sw-border)!important}
.stApp .st-key-prediction_form_panel .prediction-aside-kicker,.stApp .st-key-prediction_form_panel .prediction-aside h3,
.stApp .st-key-prediction_form_panel .prediction-aside p,.stApp .st-key-prediction_form_panel .prediction-aside-step{color:var(--sw-text)!important}
.stApp .st-key-prediction_form_panel .prediction-aside p,.stApp .st-key-prediction_form_panel .prediction-aside-step{color:var(--sw-secondary-text)!important}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"]>div,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"]>div,
.stApp [data-testid="stTextInput"] [data-baseweb="input"]>div,
.stApp [data-testid="stNumberInput"] [data-baseweb="input"]>div,
.stApp [data-testid="stTextArea"] [data-baseweb="textarea"]>div{background:var(--sw-card)!important;border:1px solid var(--sw-border-strong)!important;color:var(--sw-text)!important;box-shadow:none!important}
.stApp [data-testid="stSelectbox"] input,.stApp [data-testid="stMultiSelect"] input,
.stApp [data-testid="stTextInput"] input,.stApp [data-testid="stNumberInput"] input,
.stApp [data-testid="stTextArea"] textarea,.stApp [data-baseweb="select"] [role="combobox"]{color:var(--sw-text)!important;-webkit-text-fill-color:var(--sw-text)!important}
.stApp [data-baseweb="popover"],.stApp [data-baseweb="menu"],.stApp [role="listbox"]{background:var(--sw-card)!important;color:var(--sw-text)!important;border-color:var(--sw-border)!important}
.stApp [role="option"],.stApp [data-baseweb="menu"] li{color:var(--sw-text)!important}
.stApp [data-testid="stSlider"] [role="slider"]{background:var(--sw-indigo)!important;border-color:#FFFFFF!important;box-shadow:0 0 0 3px #625BEE22!important}
.stApp [data-testid="stSlider"] [data-testid="stTickBar"]>div{background:var(--sw-indigo)!important}
.stApp [data-testid="stSlider"] [data-testid="stMarkdownContainer"]{color:var(--sw-secondary-text)!important}
.stApp .st-key-market_filter_panel button,.stApp .st-key-market_section_tabs button,
.stApp .st-key-top_navigation button{transition:background-color .18s ease,border-color .18s ease,color .18s ease,box-shadow .18s ease,transform .18s ease!important}
.stApp button[kind="primary"],.stApp button[kind="primary"] *,
.stApp [data-testid="stBaseButton-primary"],.stApp [data-testid="stBaseButton-primary"] *,
.stApp [data-testid="stFormSubmitButton"] button,.stApp [data-testid="stFormSubmitButton"] button *{color:#FFFFFF!important;-webkit-text-fill-color:#FFFFFF!important}
.stApp button[kind="primary"],.stApp [data-testid="stBaseButton-primary"],.stApp [data-testid="stFormSubmitButton"] button{background:var(--sw-indigo)!important;border-color:var(--sw-indigo)!important}
.stApp button[kind="primary"]:hover,.stApp [data-testid="stBaseButton-primary"]:hover,.stApp [data-testid="stFormSubmitButton"] button:hover{background:#5149D8!important;border-color:#5149D8!important}
.stApp .st-key-market_insights_page [data-testid="stMetricDelta"]{color:var(--sw-cyan)!important}
.stApp .st-key-market_section_tabs [data-testid="stBaseButton-primary"]{background:var(--sw-indigo)!important;border-color:var(--sw-indigo)!important;color:#FFFFFF!important}
.stApp .st-key-market_section_tabs [data-testid="stBaseButton-secondary"]{background:var(--sw-card)!important;border-color:var(--sw-border-strong)!important;color:var(--sw-indigo)!important}
@media(prefers-reduced-motion:reduce){.stApp *{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}
@media(max-width:760px){.home-hero{background:linear-gradient(135deg,#fff,#edf5f6)!important}}
</style>
""", unsafe_allow_html=True)

page_changed = page != st.session_state.get("last_rendered_page")
if page_changed:
    st.markdown("""
    <style>
    @keyframes pageEnter { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:translateY(0); } }
    [data-testid="stMainBlockContainer"] .prediction-header,
    [data-testid="stMainBlockContainer"] .market-header,
    [data-testid="stMainBlockContainer"] .explain-header,
    [data-testid="stMainBlockContainer"] .about-hero { animation:pageEnter .26s cubic-bezier(.2,.7,.25,1) both; }
    </style>
    """, unsafe_allow_html=True)
    st.session_state.last_rendered_page = page
show_result_reveal = st.session_state.pop("prediction_reveal", False)


# Load only the real data required for the selected page. The Home page does not
# import SHAP or load the trained pipeline, so its first render stays lightweight.
required_files = [DATA_FILE, IMPORTANCE_FILE]
if page in ("Price Prediction", "Explainable AI", "About the Project"):
    required_files.append(MODEL_FILE)
if page == "Price Prediction":
    required_files.extend([BACKGROUND_FILE, ERROR_BAND_FILE])
missing_files = [path.name for path in required_files if not path.exists()]
if missing_files:
    st.error("Missing project files: " + ", ".join(missing_files))
    st.info("Run Notebook.ipynb from top to bottom to create the model and explanation artifacts.")
    st.stop()

try:
    with st.spinner("Loading NYC market data…"):
        listings = load_listings()
        global_importance = load_global_importance()
    model = None
    feature_names = None
    explainer = None
    background = None
    error_band = None
    test_metrics = None
    if page in ("Price Prediction", "Explainable AI", "About the Project"):
        with st.spinner("Loading the trained price model…"):
            model = load_model()
            feature_names = model.named_steps["preprocessing"].get_feature_names_out()
    if page == "Price Prediction":
        error_band = load_error_band()
    if page == "About the Project":
        with st.spinner("Calculating held-out model metrics…"):
            test_metrics = load_test_metrics()
except Exception as error:
    st.error(f"Project files could not be loaded: {error}")
    st.stop()

if page == "Home":
    borough_order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    borough_medians = listings.groupby("neighbourhood_group")["price"].median().sort_values(ascending=False)
    available_boroughs = set(listings["neighbourhood_group"].dropna().unique())
    boroughs = [name for name in borough_order if name in available_boroughs]
    max_median = float(borough_medians.max()) if not borough_medians.empty else 1.0
    borough_bars = "".join(
        f'<div class="hero-market-row"><span>{html.escape(name)}</span>'
        f'<span class="hero-market-track"><i style="--bar-width:{borough_medians[name] / max_median * 100:.1f}%"></i></span>'
        f'<b>${borough_medians[name]:,.0f}</b></div>'
        for name in boroughs
    )
    hero_photo = photo_url(APARTMENT_PHOTO, 1100, 76)
    hero_srcset = (
        f'{photo_url(APARTMENT_PHOTO, 480, 70)} 480w, '
        f'{photo_url(APARTMENT_PHOTO, 760, 72)} 760w, {hero_photo} 1100w'
    )

    with st.container(key="home_hero_shell"):
        st.markdown(f"""
    <section class="home-hero">
      <div class="home-hero-copy">
        <div class="section-kicker hero-eyebrow">STAYWISE · NYC AIRBNB INTELLIGENCE</div>
        <h1 aria-label="Discover the Value Behind Every Stay.">
          <span class="hero-line"><span class="hero-word">Discover</span> <span class="hero-word">the</span> <span class="hero-word hero-emphasis">Value</span></span>
          <span class="hero-line"><span class="hero-word">Behind</span> <span class="hero-word">Every</span> <span class="hero-word">Stay.</span></span>
        </h1>
        <p>Explore NYC Airbnb market trends, predict listing prices, and uncover the factors that shape rental value with data-driven insights.</p>
      </div>
      <div class="home-hero-visual home-reveal">
        <img class="home-hero-image" src="{hero_photo}" srcset="{hero_srcset}"
             sizes="(max-width: 900px) 100vw, 44vw" width="1100" height="760"
             alt="Bright furnished apartment with large windows" fetchpriority="high" decoding="async">
        <div class="hero-market-card">
          <div class="hero-market-title"><span>NYC market snapshot</span><span>2019 · median</span></div>
          <div class="hero-market-rows">{borough_bars}</div>
        </div>
      </div>
    </section>
        """, unsafe_allow_html=True)
        with st.container(key="home_hero_actions"):
            hero_actions = st.columns(2, gap="medium")
            with hero_actions[0]:
                st.button("Predict a Price  ↗", type="primary", width="stretch",
                          on_click=go_to, args=("Price Prediction",), key="home_predict_cta")
            with hero_actions[1]:
                st.button("Explore Market", width="stretch",
                          on_click=open_market_for_borough, args=("All boroughs",), key="home_market_cta")

    st.markdown("""
    <section class="scroll-section home-reveal home-section-intro">
      <div class="section-kicker">MARKET SNAPSHOT</div>
      <h2>New York, in real numbers.</h2>
      <p>Quick facts from the cleaned NYC Airbnb listings used in this project. This is a historical 2019 snapshot.</p>
    </section>
    """, unsafe_allow_html=True)
    market_stats = [
        ("Listings analyzed", len(listings), "integer", "▦"),
        ("NYC boroughs", listings["neighbourhood_group"].nunique(), "integer", "⌖"),
        ("Room types", listings["room_type"].nunique(), "integer", "⌂"),
        ("Price prediction", "ML", "text", "$"),
    ]
    animate_kpis = not st.session_state.get("home_kpis_animated", False)
    show_home_kpis(market_stats, dark, animate_kpis)
    st.session_state.home_kpis_animated = True

    with st.container(key="home_platform_section"):
        st.markdown("""
        <section class="home-platform-heading home-reveal">
          <div class="section-kicker">EXPLORE THE PLATFORM</div>
          <h2>Useful tools, all in one place.</h2>
          <p>Move from a property estimate to market context and a clearer view of the model.</p>
        </section>
        """, unsafe_allow_html=True)

        market_counts = listings.groupby("neighbourhood_group").size().sort_values(ascending=False)
        max_count = float(market_counts.max()) if not market_counts.empty else 1.0
        market_preview_rows = "".join(
            f'<div class="platform-data-row"><span>{html.escape(str(name))}</span>'
            f'<span class="platform-data-track"><i style="--preview-width:{count / max_count * 100:.1f}%"></i></span>'
            f'<b>{int(count):,}</b></div>'
            for name, count in market_counts.items()
        )
        max_borough_price = float(borough_medians.max()) if not borough_medians.empty else 1.0
        price_preview_rows = "".join(
            f'<div class="platform-data-row"><span>{html.escape(str(name))}</span>'
            f'<span class="platform-data-track"><i style="--preview-width:{float(value) / max_borough_price * 100:.1f}%"></i></span>'
            f'<b>${float(value):,.2f}</b></div>'
            for name, value in borough_medians.items()
        )
        top_global = global_importance.nlargest(4, "Mean Absolute SHAP").copy()
        max_impact = float(top_global["Mean Absolute SHAP"].max()) if not top_global.empty else 1.0
        explain_preview_rows = "".join(
            f'<div class="platform-impact-row"><span title="{html.escape(readable_feature_name(row["Feature"]))}">{html.escape(readable_feature_name(row["Feature"]))}</span>'
            f'<span class="platform-impact-track"><i style="--preview-width:{float(row["Mean Absolute SHAP"]) / max_impact * 100:.1f}%"></i></span>'
            f'<b>${float(row["Mean Absolute SHAP"]):.0f}</b></div>'
            for _, row in top_global.iterrows()
        )

        with st.container(key="home_platform_cards"):
            prediction_col, market_col, explain_col = st.columns(3, gap="medium", vertical_alignment="top")
            with prediction_col:
                with st.container(key="home_feature_prediction"):
                    st.markdown("""
                    <div class="platform-feature-overline"><span>01</span><span>PRICE PREDICTION</span></div>
                    <h3 class="platform-feature-title">Price Prediction</h3>
                    <p class="platform-feature-description">Choose a New York neighbourhood and enter the listing details. StayWise estimates a nightly asking price from the trained model.</p>
                    """, unsafe_allow_html=True)
                    st.markdown(
                        '<div class="platform-data-preview platform-price-preview">'
                        '<div class="platform-preview-heading"><div><span class="platform-preview-kicker">NYC MARKET DASHBOARD</span>'
                        '<strong>Median nightly asking price</strong></div><span class="platform-preview-period">2019 DATA</span></div>'
                        f'<div class="platform-data-rows">{price_preview_rows}</div>'
                        '<div class="platform-chart-caption">Median asking price · historical 2019 listings</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.button("Open price prediction", type="primary", on_click=go_to,
                              args=("Price Prediction",), key="feature_prediction_cta")

            with market_col:
                with st.container(key="home_feature_market"):
                    st.markdown("""
                    <div class="platform-feature-overline"><span>02</span><span>MARKET INSIGHTS</span></div>
                    <h3 class="platform-feature-title">Market Insights</h3>
                    <p class="platform-feature-description">Compare boroughs, room types, and nearby listings to see how the estimate relates to the historical 2019 market.</p>
                    """, unsafe_allow_html=True)
                    st.markdown(
                        '<div class="platform-data-preview">'
                        '<div class="platform-preview-heading"><div><span class="platform-preview-kicker">LISTING LANDSCAPE</span>'
                        '<strong>Listings by borough</strong></div><span class="platform-preview-period">2019</span></div>'
                        f'<div class="platform-data-rows">{market_preview_rows}</div>'
                        '<div class="platform-chart-caption">Counts from the cleaned NYC Airbnb dataset</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.button("Explore market insights", on_click=open_market_for_borough,
                              args=("All boroughs",), key="feature_market_cta")

            with explain_col:
                with st.container(key="home_feature_explain"):
                    st.markdown("""
                    <div class="platform-feature-overline"><span>03</span><span>EXPLAINABLE AI</span></div>
                    <h3 class="platform-feature-title">Explainable AI</h3>
                    <p class="platform-feature-description">Review the strongest feature contributions and understand how the model arrived at its estimate.</p>
                    """, unsafe_allow_html=True)
                    st.markdown(
                        '<div class="platform-impact-preview">'
                        '<div class="platform-preview-heading"><div><span class="platform-preview-kicker">GLOBAL MODEL EXPLANATION</span>'
                        '<strong>Mean absolute SHAP impact</strong></div><span class="platform-preview-period">USD</span></div>'
                        f'<div class="platform-impact-rows">{explain_preview_rows}</div>'
                        '<div class="platform-chart-caption">Average contribution magnitude · saved model analysis</div></div>',
                        unsafe_allow_html=True,
                    )
                    st.button("Explore Explainable AI", on_click=go_to,
                              args=("Explainable AI",), key="feature_explain_cta")

    with st.container(key="home_footer"):
        brand_col, footer_nav_col = st.columns([1.05, 1.35], gap="large", vertical_alignment="top")
        with brand_col:
            st.markdown(
                '<div class="home-footer-identity"><span class="home-footer-mark">S</span>'
                '<span class="home-footer-brand">StayWise<small>NYC PRICE INTELLIGENCE</small></span></div>'
                '<p class="home-footer-description">Turning NYC Airbnb listing data into clear market context, price estimates, and model explanations.</p>'
                '<p class="home-footer-disclaimer">StayWise is a student machine-learning project. Training data is a historical 2019 snapshot; estimates are exploratory, not live market quotes.</p>',
                unsafe_allow_html=True,
            )
        with footer_nav_col:
            st.markdown('<div class="home-footer-nav-title">Explore StayWise</div>', unsafe_allow_html=True)
            footer_destinations = [
                ("Home", "Home", "footer_home"),
                ("Predict", "Price Prediction", "footer_predict"),
                ("Insights", "Market Insights", "footer_insights"),
                ("Explain AI", "Explainable AI", "footer_explain"),
                ("About", "About the Project", "footer_about"),
            ]
            for link_row in (footer_destinations[:3], footer_destinations[3:]):
                footer_links = st.columns(3, gap="small")
                for col, (label, destination, key) in zip(footer_links, link_row):
                    with col:
                        if destination == "Market Insights":
                            st.button(label, key=key, on_click=open_market_for_borough,
                                      args=("All boroughs",), width="stretch")
                        else:
                            st.button(label, key=key, on_click=go_to,
                                      args=(destination,), width="stretch")
        st.markdown(
            '<div class="home-footer-bottom"><span>© 2026 StayWise · Student project</span>'
            '<span>NYC Airbnb Historical Dataset · 2019</span></div>',
            unsafe_allow_html=True,
        )

elif page == "Price Prediction":
    with st.container(key="prediction_page"):
        boroughs = sorted(listings["neighbourhood_group"].dropna().unique())
        room_types = sorted(listings["room_type"].dropna().unique())
        saved = st.session_state.get("prediction_result")
        preview_ready = st.session_state.get("property_preview_ready", False)
        preview_requested = False
        st.markdown(f"""
        <header class="prediction-header">
          <div><div class="section-kicker">SMART PRICE ESTIMATE</div>
          <h1>Predict Your Airbnb Price</h1>
          <p>Share a few details about the property and location to estimate a nightly asking price with our trained NYC model.</p></div>
          <div class="page-header-art"><img src="{photo_url(APARTMENT_PHOTO, 520, 72)}" alt="Airbnb apartment interior in New York" loading="lazy" decoding="async"><span>PROPERTY ESTIMATE</span></div>
        </header>
        """, unsafe_allow_html=True)

        with st.container(key="prediction_form_panel"):
            st.markdown("#### 01 · Choose a location")
            st.caption("Select a neighbourhood from the list or click a point on the map.")

            if "borough_input" not in st.session_state or st.session_state.borough_input not in boroughs:
                st.session_state.borough_input = boroughs[0]
            borough = st.selectbox("Borough", boroughs, key="borough_input")
            borough_neighbourhoods = sorted(
                listings.loc[listings.neighbourhood_group == borough, "neighbourhood"].dropna().unique()
            )
            if ("neighbourhood_input" not in st.session_state
                    or st.session_state.neighbourhood_input not in borough_neighbourhoods):
                if saved and saved["row"].iloc[0]["neighbourhood"] in borough_neighbourhoods:
                    st.session_state.neighbourhood_input = saved["row"].iloc[0]["neighbourhood"]
                else:
                    st.session_state.neighbourhood_input = borough_neighbourhoods[0]
            neighbourhood = st.selectbox(
                "Neighbourhood", borough_neighbourhoods, key="neighbourhood_input"
            )

            map_points = listings.groupby(
                ["neighbourhood_group", "neighbourhood"], as_index=False
            ).agg(latitude=("latitude", "median"), longitude=("longitude", "median"),
                  listings=("price", "size"))
            map_points["color"] = [
                [25, 195, 174, 230] if item.neighbourhood_group == borough
                and item.neighbourhood == neighbourhood else [78, 113, 137, 190]
                for item in map_points.itertuples()
            ]
            prediction_map_layer = pdk.Layer(
                "ScatterplotLayer", id="prediction_neighbourhoods", data=map_points,
                get_position="[longitude, latitude]", get_radius=150,
                radius_min_pixels=4, radius_max_pixels=11,
                get_fill_color="color", get_line_color=[235, 244, 248, 180],
                line_width_min_pixels=1, pickable=True, auto_highlight=True,
            )
            area = listings[
                (listings.neighbourhood_group == borough)
                & (listings.neighbourhood == neighbourhood)
            ]
            latitude = float(area["latitude"].median())
            longitude = float(area["longitude"].median())
            location_map = pdk.Deck(
                layers=[prediction_map_layer],
                initial_view_state=pdk.ViewState(
                    latitude=40.72, longitude=-73.94, zoom=9.2, pitch=0
                ),
                map_style=(
                    "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
                    if dark else "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
                ),
                tooltip={"html": "<b>{neighbourhood}</b>, {neighbourhood_group}<br/>{listings} historical listings",
                         "style": {"backgroundColor": "#101722", "color": "#f3f0e8",
                                   "border": "1px solid #19c3ae"}},
            )
            st.pydeck_chart(
                location_map, width="stretch", height=245,
                selection_mode="single-object", on_select=select_prediction_location,
                key="prediction_location_map", alt="Choose an NYC neighbourhood from the map",
            )
            st.caption(
                f"{neighbourhood}, {borough} · coordinates use the neighbourhood median "
                f"({latitude:.4f}, {longitude:.4f})."
            )

            if not preview_ready:
                with st.form("property_form"):
                    st.markdown("#### 02 · Property details")
                    prop1, prop2 = st.columns(2)
                    with prop1:
                        room = st.selectbox("Room type", room_types, key="room_input")
                    with prop2:
                        minimum_nights = st.number_input(
                            "Minimum nights", min_value=1, max_value=1250, value=1,
                            key="minimum_nights_input",
                        )

                    st.markdown("#### 03 · Host & booking details")
                    host1, host2, host3 = st.columns(3)
                    with host1:
                        host_count = st.number_input(
                            "Listings managed by host", min_value=1, max_value=327,
                            value=1, key="host_count_input",
                        )
                    with host2:
                        reviews = st.number_input("Number of reviews", min_value=0, max_value=629,
                                                  value=0, key="reviews_input")
                        reviews_month = st.number_input(
                            "Reviews per month", min_value=0.0, max_value=58.5,
                            value=0.0, step=0.1, key="reviews_month_input",
                        )
                    with host3:
                        availability = st.slider(
                            "Availability in next 365 days", min_value=0, max_value=365,
                            value=180, key="availability_input",
                        )
                    preview_requested = st.form_submit_button(
                        "Review property details", type="primary", width="stretch"
                    )

        preview_ready = st.session_state.get("property_preview_ready", False)
        if preview_ready:
            room = st.session_state.get("room_input", room_types[0])
            minimum_nights = int(st.session_state.get("minimum_nights_input", 1))
            host_count = int(st.session_state.get("host_count_input", 1))
            reviews = int(st.session_state.get("reviews_input", 0))
            reviews_month = float(st.session_state.get("reviews_month_input", 0.0))
            availability = int(st.session_state.get("availability_input", 180))

        if preview_requested:
            st.session_state.property_preview_ready = True
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("comparison_result", None)
            st.rerun()

        with st.container(key="prediction_aside"):
            st.markdown(
                f'<div class="prediction-aside"><div class="prediction-aside-kicker">Location summary</div>'
                f'<h3>{html.escape(neighbourhood)}, {html.escape(borough)}</h3>'
                f'<p>{len(area):,} historical listings · {html.escape(str(room))}</p>'
                f'<div class="prediction-aside-step"><b>$</b><span>Median asking price: '
                f'{chr(36)}{area["price"].median():,.0f} per night (2019).</span></div>'
                f'<div class="prediction-aside-step"><b>⌖</b><span>Coordinates come from this area’s median listing location.</span></div></div>',
                unsafe_allow_html=True,
            )

        submitted = False
        if preview_ready:
            preview_level = pd.cut(
                [availability], [-1, 100, 200, 365], labels=["Low", "Medium", "High"]
            )[0]
            st.markdown("### Review your property")
            preview_items = [
                ("Location", f"{neighbourhood}, {borough}"),
                ("Room type", str(room)),
                ("Minimum stay", f"{minimum_nights} nights"),
                ("Host listings", f"{host_count:,}"),
                ("Reviews", f"{reviews:,} · {reviews_month:.1f}/month"),
                ("Availability", f"{availability} of 365 days · {preview_level}"),
            ]
            for first in (0, 3):
                summary_cols = st.columns(3, gap="medium")
                for col, (label, value) in zip(summary_cols, preview_items[first:first + 3]):
                    col.metric(label, value)
            st.caption(
                f"Coordinates use the neighbourhood median ({latitude:.4f}, {longitude:.4f}). "
                "Edit the details if needed, then continue to the estimate."
            )
            edit_col, predict_col = st.columns([1, 1.35], gap="small")
            edit_col.button("Edit details", on_click=edit_prediction_details, key="edit_prediction_details")
            submitted = predict_col.button(
                "Predict Nightly Price", type="primary", width="stretch",
                key="confirm_prediction",
            )
            if submitted:
                st.session_state.property_preview_ready = False

        if submitted:
            level = pd.cut([availability], [-1, 100, 200, 365], labels=["Low", "Medium", "High"])[0]
            row = pd.DataFrame([{
                "neighbourhood_group": borough, "neighbourhood": neighbourhood,
                "latitude": latitude, "longitude": longitude, "room_type": room,
                "minimum_nights": minimum_nights, "number_of_reviews": reviews,
                "reviews_per_month": reviews_month,
                "calculated_host_listings_count": host_count,
                "availability_365": availability, "availability_level": level,
            }])
            expected = list(model.named_steps["preprocessing"].feature_names_in_)
            if list(row.columns) != expected:
                st.error("The form fields do not match this model's expected input schema.")
            else:
                try:
                    with st.spinner("Analyzing your property…"):
                        st.caption("Please wait · evaluating location, property type, and market data.")
                        explainer, feature_names, background = load_explanation_assets()
                        from scipy import sparse

                        prediction = float(model.predict(row)[0])
                        processed = model.named_steps["preprocessing"].transform(row)
                        if sparse.issparse(processed):
                            processed = processed.toarray()
                        shap_values = None
                        shap_base_value = None
                        shap_additive = False
                        if explainer is not None:
                            explanation = explainer(processed)
                            impacts = np.asarray(explanation.values).reshape(-1)
                            shap_base_value = float(np.asarray(explanation.base_values).reshape(-1)[0])
                            if len(impacts) == len(feature_names):
                                shap_values = pd.DataFrame({"Feature": feature_names, "Impact ($)": impacts})
                                shap_additive = abs(shap_base_value + float(impacts.sum()) - prediction) <= max(.05, abs(prediction) * 1e-5)
                                local = shap_values.reindex(
                                    shap_values["Impact ($)"].abs().sort_values(ascending=False).index
                                ).head(8)
                            else:
                                shap_base_value = None
                                local = local_fallback_explanation(model, processed, background, feature_names, 8)
                                explanation_method = "Approximate one-feature sensitivity fallback"
                            if shap_values is not None:
                                explanation_method = "SHAP"
                        else:
                            local = local_fallback_explanation(model, processed, background, feature_names, 8)
                            explanation_method = "Approximate one-feature sensitivity fallback"
                    st.session_state.pop("comparison_result", None)
                    st.session_state.prediction_result = {
                        "price": prediction, "row": row, "local": local,
                        "method": explanation_method,
                        "shap_values": shap_values,
                        "shap_base_value": shap_base_value,
                        "shap_additive": shap_additive,
                    }
                    st.session_state.prediction_reveal = True
                    st.rerun()
                except Exception as error:
                    st.error(f"The model could not create this prediction: {error}")

        result = st.session_state.get("prediction_result")
        if result:
            with st.container(key="prediction_result_panel"):
                row = result["row"].iloc[0]
                title_col, action_col = st.columns([5, 1.3], vertical_alignment="center")
                with title_col:
                    st.markdown("### Your property estimate")
                with action_col:
                    st.button("↻ New prediction", on_click=reset_prediction,
                              width="stretch", key="new_prediction_button")
                reveal_class = "result-reveal" if show_result_reveal else ""
                st.markdown(f"""
                <div class="result-card {reveal_class}">
                  <div class="result-card-head"><div class="result-label">ESTIMATED NIGHTLY PRICE · USD</div>
                  <span class="ready-pill">✓ Estimate ready</span></div>
                  <div class="result-price"><span class="price-currency">{chr(36)}</span><span class="price-number">{result['price']:,.0f}</span> <span class="price-unit">/ night</span></div>
                  <div class="result-sub">{row['neighbourhood']}, {row['neighbourhood_group']} · {row['room_type']}</div>
                </div>
                """, unsafe_allow_html=True)
                compare = listings.loc[
                    (listings.neighbourhood_group == row["neighbourhood_group"])
                    & (listings.neighbourhood == row["neighbourhood"])
                    & (listings.room_type == row["room_type"]), "price"
                ]
                area_median = float(compare.median()) if len(compare) else np.nan
                similar_q25 = float(compare.quantile(.25)) if len(compare) else np.nan
                similar_q75 = float(compare.quantile(.75)) if len(compare) else np.nan
                res1, res2, res3 = st.columns(3, gap="medium")
                model_name = type(model.named_steps["model"]).__name__
                model_labels = {"GradientBoostingRegressor": "Gradient Boosting",
                    "RandomForestRegressor": "Random Forest", "LinearRegression": "Linear Regression"}
                res1.metric("Fitted model", model_labels.get(model_name, model_name))
                res2.metric("Similar listings · median",
                    f"{chr(36)}{area_median:,.0f}" if np.isfinite(area_median) else "Not available")
                if np.isfinite(area_median):
                    difference = result["price"] - area_median
                    difference_label = f"{'+' if difference >= 0 else '−'}{chr(36)}{abs(difference):,.0f}"
                    res3.metric("Difference from average", difference_label)
                    st.markdown("#### Estimate compared with the selected market segment")
                    comparison = pd.DataFrame({
                        "Measure": ["Your estimate", "Similar listings · median"],
                        "Nightly price (USD)": [result["price"], area_median],
                    })
                    fig = px.bar(comparison, x="Nightly price (USD)", y="Measure", orientation="h",
                        color="Measure", text_auto="$,.0f",
        color_discrete_map={"Your estimate": "#25cdb9" if dark else "#625BEE",
                            "Similar listings · median": "#7895ad" if dark else "#13A8A8"})
                    chart_theme(fig, dark)
                    fig.update_layout(showlegend=False, height=260,
                        margin=dict(l=12, r=26, t=14, b=14), bargap=.58,
                        paper_bgcolor="#0a1422" if dark else "#ffffff",
                        plot_bgcolor="#0a1422" if dark else "#ffffff",
                        font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=14,
                                  color="#e7f1fb" if dark else "#172331"))
                    fig.update_traces(textposition="outside",
                                      textfont=dict(size=14, color="#eaf7ff" if dark else "#172331"),
                        cliponaxis=False, marker_line_width=0,
                        hovertemplate="%{y}<br>$%{x:,.0f} per night<extra></extra>")
                    fig.update_xaxes(title_text=None, tickprefix="$", showgrid=True,
                        gridcolor="rgba(150, 184, 205, .16)", zerolinecolor="rgba(150, 184, 205, .22)",
                        tickfont=dict(size=13, color="#b9c9d8" if dark else "#526273"), automargin=True)
                    fig.update_yaxes(title_text=None, automargin=True,
                        tickfont=dict(size=14, color="#e5eef7" if dark else "#334657"), showgrid=False)
                    st.plotly_chart(fig, width="stretch",
                        config={"displayModeBar": "hover", "displaylogo": False, "responsive": True})
                    st.markdown(
                        f'<div class="similar-group-note"><span class="similar-group-icon">i</span>'
                        f'<span>Similar group: {len(compare):,} listings in {html.escape(str(row["neighbourhood"]))} '
                        f'with {html.escape(str(row["room_type"]))} rooms. Median {chr(36)}{area_median:,.0f}; '
                        f'middle half {chr(36)}{similar_q25:,.0f}–{chr(36)}{similar_q75:,.0f} (2019).</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    res3.metric("Difference from similar listings", "Not available")
                band_low = max(0, result["price"] - error_band)
                band_high = result["price"] + error_band
                st.markdown(
                    f'<div class="error-range-card"><span class="error-range-icon">↔</span>'
                    f'<div><div class="error-range-title">Historical model error range</div>'
                    f'<p>Approximate range from the model’s 90th-percentile cross-validation error: '
                    f'<strong>{chr(36)}{band_low:,.0f}–{chr(36)}{band_high:,.0f} per night</strong>. '
                    'This historical error guide is not a guarantee or a property-specific confidence interval.</p></div></div>',
                    unsafe_allow_html=True,
                )

                with st.expander("⇄  Compare two properties", expanded=False):
                    st.caption("Keep the current estimate as Property A and enter Property B using the same fitted model.")
                    location_rows = listings.groupby(
                        ["neighbourhood_group", "neighbourhood"], as_index=False
                    ).agg(latitude=("latitude", "median"), longitude=("longitude", "median"))
                    location_options = [
                        f"{item.neighbourhood} — {item.neighbourhood_group}"
                        for item in location_rows.itertuples()
                    ]
                    location_lookup = {
                        f"{item.neighbourhood} — {item.neighbourhood_group}": item
                        for item in location_rows.itertuples()
                    }
                    current_location = f"{row['neighbourhood']} — {row['neighbourhood_group']}"
                    with st.form("compare_property_form"):
                        location_b = st.selectbox(
                            "Property B location", location_options,
                            index=location_options.index(current_location), key="compare_location_b",
                        )
                        room_b = st.selectbox(
                            "Property B room type", room_types,
                            index=room_types.index(row["room_type"]), key="compare_room_b",
                        )
                        compare_cols = st.columns(3)
                        minimum_b = compare_cols[0].number_input(
                            "Minimum nights", min_value=1, max_value=1250,
                            value=int(row["minimum_nights"]), key="compare_minimum_b",
                        )
                        host_count_b = compare_cols[1].number_input(
                            "Host listings", min_value=1, max_value=327,
                            value=int(row["calculated_host_listings_count"]), key="compare_host_b",
                        )
                        availability_b = compare_cols[2].slider(
                            "Days available", min_value=0, max_value=365,
                            value=int(row["availability_365"]), key="compare_availability_b",
                        )
                        review_cols = st.columns(2)
                        reviews_b = review_cols[0].number_input(
                            "Reviews", min_value=0, max_value=629,
                            value=int(row["number_of_reviews"]), key="compare_reviews_b",
                        )
                        reviews_month_b = review_cols[1].number_input(
                            "Reviews per month", min_value=0.0, max_value=58.5,
                            value=float(row["reviews_per_month"]), step=.1, key="compare_reviews_month_b",
                        )
                        compare_submitted = st.form_submit_button(
                            "Compare properties", type="primary", width="stretch"
                        )
                    if compare_submitted:
                        selected_location = location_lookup[location_b]
                        level_b = pd.cut(
                            [availability_b], [-1, 100, 200, 365],
                            labels=["Low", "Medium", "High"],
                        )[0]
                        row_b = pd.DataFrame([{
                            "neighbourhood_group": selected_location.neighbourhood_group,
                            "neighbourhood": selected_location.neighbourhood,
                            "latitude": selected_location.latitude,
                            "longitude": selected_location.longitude,
                            "room_type": room_b, "minimum_nights": minimum_b,
                            "number_of_reviews": reviews_b,
                            "reviews_per_month": reviews_month_b,
                            "calculated_host_listings_count": host_count_b,
                            "availability_365": availability_b,
                            "availability_level": level_b,
                        }])
                        try:
                            price_b = float(model.predict(row_b)[0])
                            st.session_state.comparison_result = {
                                "row": row_b, "price": price_b,
                            }
                        except Exception as error:
                            st.error(f"Property B could not be estimated: {error}")
                    comparison_result = st.session_state.get("comparison_result")
                    if comparison_result:
                        price_b = comparison_result["price"]
                        difference = price_b - result["price"]
                        compare_metrics = st.columns(3)
                        compare_metrics[0].metric(
                            "Property A", f"{chr(36)}{result['price']:,.0f}",
                            f"{row['neighbourhood']}, {row['neighbourhood_group']}",
                        )
                        compare_metrics[1].metric(
                            "Property B", f"{chr(36)}{price_b:,.0f}",
                            f"{comparison_result['row'].iloc[0]['neighbourhood']}, "
                            f"{comparison_result['row'].iloc[0]['neighbourhood_group']}",
                        )
                        compare_metrics[2].metric(
                            "B vs A", f"{'+' if difference >= 0 else '−'}{chr(36)}{abs(difference):,.0f}"
                        )
                    st.caption("Both estimates use historical 2019 listings; they are model outputs, not current offers.")

        st.markdown(
            '<footer class="prediction-page-footer">'
            '<div class="prediction-page-footer-brand"><span class="prediction-page-footer-mark">S</span>'
            '<span>StayWise<small>NYC PRICE INTELLIGENCE</small></span></div>'
            '<span>Estimates use the NYC Airbnb historical dataset · 2019.</span>'
            '<span>© 2026 StayWise · Student project</span></footer>',
            unsafe_allow_html=True,
        )

elif page == "Market Insights":
    with st.container(key="market_insights_page"):
        borough_values = sorted(listings["neighbourhood_group"].dropna().unique())
        room_values = sorted(listings["room_type"].dropna().unique())
        price_limit = int(np.ceil(listings["price"].max() / 100) * 100)
        all_boroughs = ["All boroughs"] + borough_values
        all_rooms = ["All room types"] + room_values
        if "insights_price_range" not in st.session_state:
            st.session_state.insights_price_range = (0, price_limit)

        st.markdown(f"""
        <header class="market-header">
          <div><div class="section-kicker">NYC · MARKET ANALYTICS</div>
          <h1>Market Insights</h1>
          <p>Explore Airbnb asking prices, listing mix, and neighbourhood patterns across New York City using the project’s historical 2019 listings.</p></div>
          <div class="page-header-art"><img src="{photo_url(NYC_BUILDING_PHOTO, 520, 72)}" alt="New York City residential buildings" loading="lazy" decoding="async"><span>NYC · 2019 MARKET</span></div>
        </header>
        """, unsafe_allow_html=True)

        with st.container(key="market_filter_panel"):
            st.markdown('<div class="market-section-title">Explore the market</div>'
                        '<div class="market-section-note">Filters update the summary, charts, findings, and map together.</div>',
                        unsafe_allow_html=True)
            filters = st.columns([1, 1.15, 2, .75], vertical_alignment="bottom")
            selected_borough = filters[0].selectbox("Borough", all_boroughs, key="insights_borough")
            selected_room = filters[1].selectbox("Room type", all_rooms, key="insights_room")
            selected_price = filters[2].slider(
                "Nightly asking price (USD)", min_value=0, max_value=price_limit,
                step=10, format="$%d", key="insights_price_range",
            )
            filters[3].button("Reset filters", on_click=reset_market_filters,
                              args=(price_limit,), width="stretch", key="reset_market_filters")

        filtered = listings
        if selected_borough != "All boroughs":
            filtered = filtered[filtered["neighbourhood_group"] == selected_borough]
        if selected_room != "All room types":
            filtered = filtered[filtered["room_type"] == selected_room]
        filtered = filtered[filtered["price"].between(selected_price[0], selected_price[1], inclusive="both")].copy()

        st.markdown(
            f'<div class="market-section-title">Three quick insights</div>'
            f'<div class="market-section-note">{len(filtered):,} listings match these filters · historical 2019 data.</div>',
            unsafe_allow_html=True,
        )
        if filtered.empty:
            st.info("No listings match these filters. Widen the price range or reset the filters.")
        else:
            borough_stats_for_summary = filtered.groupby("neighbourhood_group").agg(
                median_price=("price", "median"), listings=("price", "size")
            )
            top_borough = borough_stats_for_summary["median_price"].idxmax()
            busiest_borough = borough_stats_for_summary["listings"].idxmax()
            top_room_type = filtered["room_type"].value_counts().idxmax()
            insight_cols = st.columns(3, gap="small")
            insight_cols[0].metric(
                "Highest borough median", top_borough,
                f"{chr(36)}{borough_stats_for_summary.loc[top_borough, 'median_price']:,.0f} / night",
            )
            insight_cols[1].metric(
                "Most listings", busiest_borough,
                f"{int(borough_stats_for_summary.loc[busiest_borough, 'listings']):,} listings",
            )
            insight_cols[2].metric(
                "Most common room", top_room_type,
                f"{filtered['room_type'].value_counts(normalize=True).loc[top_room_type]:.0%} of results",
            )

            section_options = ["Price analysis", "Listing mix", "Neighbourhoods & map"]
            active_section = st.session_state.get("insights_section", section_options[0])
            with st.container(
                key="market_section_tabs", horizontal=True, horizontal_alignment="center",
                vertical_alignment="center", gap="medium", wrap=True,
            ):
                for section_name in section_options:
                    st.button(
                        section_name,
                        type="primary" if active_section == section_name else "secondary",
                        width="content",
                        on_click=select_market_section,
                        args=(section_name,),
                        key=f"market_section_{section_name.lower().replace(' ', '_').replace('&', 'and')}",
                    )
            if active_section == "Price analysis":
                st.markdown('<div class="market-section-title">Price analysis</div>'
                            '<div class="market-section-note">Compare average and median asking prices. The distribution uses geometrically spaced price bands so listing counts remain readable across the market’s wide price range.</div>',
                            unsafe_allow_html=True)
                borough_stats = filtered.groupby("neighbourhood_group", as_index=False).agg(
                    average_price=("price", "mean"), median_price=("price", "median"),
                    listings=("price", "size"),
                ).sort_values("average_price", ascending=False)
                room_stats = filtered.groupby("room_type", as_index=False).agg(
                    average_price=("price", "mean"), median_price=("price", "median"),
                    listings=("price", "size"),
                ).sort_values("average_price", ascending=False)

                left, right = st.columns(2, gap="large")
                with left:
                    st.markdown("#### Average price by borough")
                    fig = px.bar(
                        borough_stats, x="neighbourhood_group", y="average_price",
                        color="neighbourhood_group", custom_data=["median_price", "listings"],
                        labels={"neighbourhood_group": "Borough", "average_price": "Average nightly price (USD)"},
                        color_discrete_sequence=( ["#19c3ae", "#60a5fa", "#a78bfa", "#f59e0b", "#f472b6"]
                            if dark else ["#625BEE", "#13A8A8", "#8B7CF6", "#42B8D5", "#8493AD"] ),
                    )
                    fig.update_traces(
                        hovertemplate="%{x}<br>Average: $%{y:,.0f}<br>Median: $%{customdata[0]:,.0f}<br>Listings: %{customdata[1]:,}<extra></extra>",
                        showlegend=False,
                    )
                    fig.update_layout(height=360, margin=dict(l=14, r=18, t=16, b=18),
                        font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13,
                                  color="#e7f1fb" if dark else "#172331"))
                    fig.update_xaxes(title_text=None, tickfont=dict(size=13))
                    fig.update_yaxes(title_text="Average nightly price (USD)", tickprefix="$",
                        tickfont=dict(size=12), gridcolor="#8eb5c326", zerolinecolor="#8eb5c33b")
                    st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                    config=market_plotly_config())
                with right:
                    st.markdown("#### Price by room type")
                    long_rooms = room_stats.melt(
                        id_vars=["room_type", "listings"],
                        value_vars=["average_price", "median_price"],
                        var_name="measure", value_name="nightly_price",
                    )
                    long_rooms["measure"] = long_rooms["measure"].map(
                        {"average_price": "Average", "median_price": "Median"}
                    )
                    fig = px.bar(
                        long_rooms, x="room_type", y="nightly_price", color="measure",
                        barmode="group", custom_data=["listings"],
                        labels={"room_type": "Room type", "nightly_price": "Nightly price (USD)", "measure": "Measure"},
                        color_discrete_map={"Average": "#19c3ae" if dark else "#625BEE",
                                            "Median": "#60a5fa" if dark else "#13A8A8"},
                        category_orders={"room_type": room_stats["room_type"].tolist()},
                    )
                    fig.update_traces(hovertemplate="%{x}<br>%{legendgroup}: $%{y:,.0f}<br>Listings: %{customdata[0]:,}<extra></extra>")
                    fig.update_layout(height=360, margin=dict(l=14, r=18, t=18, b=24), legend_title_text=None,
                        font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13,
                                  color="#e7f1fb" if dark else "#172331"))
                    fig.update_xaxes(title_text=None, tickangle=-8, tickfont=dict(size=13))
                    fig.update_yaxes(title_text="Nightly price (USD)", tickprefix="$",
                        tickfont=dict(size=12), gridcolor="#8eb5c326", zerolinecolor="#8eb5c33b")
                    st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                    config=market_plotly_config())

                with st.container(key="market_price_distribution_card"):
                    st.markdown("#### Nightly price distribution")
                    positive_prices = filtered.loc[
                        filtered["price"] > 0, ["price", "room_type"]
                    ].copy()
                    if positive_prices.empty:
                        st.info("No positive nightly prices match the current filters.")
                    else:
                        price_min = float(positive_prices["price"].min())
                        price_max = float(positive_prices["price"].max())
                        if price_min == price_max:
                            bin_edges = np.geomspace(max(price_min / 1.5, 1e-6), price_max * 1.5, 29)
                        else:
                            bin_edges = np.geomspace(price_min, price_max, 29)

                        bin_labels = []
                        for bin_index, (bin_start, bin_end) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
                            decimals = 2 if bin_end - bin_start < 1 else (1 if bin_end - bin_start < 10 else 0)
                            bin_labels.append(
                                f"${bin_start:,.{decimals}f}–${bin_end:,.{decimals}f}"
                            )

                        histogram_rows = []
                        room_palette = (["#19c3ae", "#60a5fa", "#a78bfa"] if dark
                                        else ["#625BEE", "#13A8A8", "#8B7CF6"])
                        room_color_map = {
                            room_name: room_palette[index % len(room_palette)]
                            for index, room_name in enumerate(sorted(positive_prices["room_type"].unique()))
                        }
                        for room_name in sorted(positive_prices["room_type"].unique()):
                            room_prices = positive_prices.loc[
                                positive_prices["room_type"] == room_name, "price"
                            ].to_numpy(dtype=float)
                            bin_counts, _ = np.histogram(room_prices, bins=bin_edges)
                            for bin_index, count in enumerate(bin_counts):
                                histogram_rows.append({
                                    "price_band": bin_labels[bin_index],
                                    "room_type": room_name,
                                    "listings": int(count),
                                    "bin_start": float(bin_edges[bin_index]),
                                    "bin_end": float(bin_edges[bin_index + 1]),
                                })
                        histogram_data = pd.DataFrame(histogram_rows)
                        fig = px.bar(
                            histogram_data, x="price_band", y="listings", color="room_type",
                            barmode="stack", custom_data=["bin_start", "bin_end"],
                            labels={"price_band": "Nightly price band (USD · logarithmic bins)",
                                    "listings": "Listings", "room_type": "Room type"},
                            category_orders={"price_band": bin_labels,
                                             "room_type": sorted(positive_prices["room_type"].unique())},
                            color_discrete_map=room_color_map,
                        )
                        fig.update_traces(
                            hovertemplate=("%{fullData.name}<br>Price band: "
                                           "$%{customdata[0]:,.2f}–$%{customdata[1]:,.2f}"
                                           "<br>Listings: %{y:,}<extra></extra>"),
                            marker_line_width=0,
                        )
                        visible_ticks = list(range(0, len(bin_labels), 3))
                        fig.update_layout(
                            height=420, margin=dict(l=18, r=18, t=16, b=82),
                            bargap=.08, legend_title_text="Room type",
                            font=dict(family="Inter, Aptos, Segoe UI, sans-serif", size=13,
                                      color="#e7f1fb" if dark else "#172331"),
                        )
                        fig.update_xaxes(
                            title_text="Nightly price band (USD · logarithmic bins)",
                            tickmode="array", tickvals=[bin_labels[index] for index in visible_ticks],
                            ticktext=[bin_labels[index] for index in visible_ticks],
                            tickangle=-25, tickfont=dict(size=12), automargin=True, showgrid=False,
                        )
                        fig.update_yaxes(
                            title_text="Number of listings", tickformat=",d", rangemode="tozero",
                            tickfont=dict(size=13), gridcolor="#8eb5c326", zerolinecolor="#8eb5c33b",
                        )
                        st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                            config=market_plotly_config())

            if active_section == "Listing mix":
                st.markdown('<div class="market-section-title">How the listings are composed</div>'
                            '<div class="market-section-note">Compare room type and borough representation in the selected market.</div>',
                            unsafe_allow_html=True)
                left, right = st.columns(2, gap="large")
                room_counts = filtered.groupby("room_type", as_index=False).size().rename(columns={"size": "listings"})
                with left:
                    st.markdown("#### Room type share")
                    fig = px.pie(
                        room_counts, names="room_type", values="listings", hole=.66,
                        color="room_type", color_discrete_sequence=(
                            ["#19c3ae", "#60a5fa", "#a78bfa"] if dark
                            else ["#625BEE", "#13A8A8", "#8B7CF6"]),
                    )
                    fig.update_traces(textposition="inside", textinfo="percent+label",
                                      hovertemplate="%{label}<br>%{value:,} listings · %{percent}<extra></extra>")
                    fig.update_layout(height=350, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
                    st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                    config=market_plotly_config())
                with right:
                    st.markdown("#### Listings by borough and room")
                    borough_mix = filtered.groupby(
                        ["neighbourhood_group", "room_type"], as_index=False
                    ).size().rename(columns={"size": "listings"})
                    fig = px.bar(
                        borough_mix, x="neighbourhood_group", y="listings", color="room_type",
                        barmode="stack", labels={"neighbourhood_group": "Borough",
                        "listings": "Listings", "room_type": "Room type"},
                        color_discrete_sequence=( ["#19c3ae", "#60a5fa", "#a78bfa"] if dark
                            else ["#625BEE", "#13A8A8", "#8B7CF6"] ),
                    )
                    fig.update_traces(hovertemplate="%{x}<br>%{legendgroup}: %{y:,} listings<extra></extra>")
                    fig.update_layout(height=350, margin=dict(l=8, r=8, t=10, b=8), legend_title_text="Room type")
                    fig.update_xaxes(title_text=None)
                    fig.update_yaxes(title_text="Listings", gridcolor="#64748b33")
                    st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                    config=market_plotly_config())

                with st.container():
                    st.markdown("#### Availability by room type")
                    fig = px.box(
                        filtered, x="room_type", y="availability_365", color="room_type",
                        points=False, labels={"room_type": "Room type", "availability_365": "Days available (next 365)"},
                        color_discrete_sequence=( ["#19c3ae", "#60a5fa", "#a78bfa"] if dark
                            else ["#625BEE", "#13A8A8", "#8B7CF6"] ),
                    )
                    fig.update_layout(height=320, margin=dict(l=8, r=8, t=12, b=8), showlegend=False)
                    fig.update_xaxes(title_text=None)
                    fig.update_yaxes(title_text="Available days", gridcolor="#64748b33")
                    st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                    config=market_plotly_config())

            if active_section == "Neighbourhoods & map":
                st.markdown('<div class="market-section-title">Neighbourhood price comparison</div>'
                            '<div class="market-section-note">Only neighbourhoods with at least 30 filtered listings are included, reducing the effect of very small samples.</div>',
                            unsafe_allow_html=True)
                hood_stats = filtered.groupby(
                    ["neighbourhood_group", "neighbourhood"], as_index=False
                ).agg(average_price=("price", "mean"), median_price=("price", "median"), listings=("price", "size"))
                reliable = hood_stats[hood_stats["listings"] >= 30]
                if reliable.empty:
                    st.info("No neighbourhoods meet the 30-listing minimum under the current filters.")
                else:
                    top_price = reliable.nlargest(5, "median_price").sort_values("median_price").copy()
                    top_volume = reliable.nlargest(5, "listings").sort_values("listings").copy()
                    left, right = st.columns(2, gap="large")
                    with left:
                        st.markdown("#### Top 5 neighbourhoods by median price")
                        top_price["Area"] = top_price["neighbourhood"] + ", " + top_price["neighbourhood_group"]
                        fig = px.bar(
                            top_price, x="median_price", y="Area", orientation="h",
                            custom_data=["listings"],
                            labels={"median_price": "Median nightly asking price (USD)"},
                            color_discrete_sequence=["#19c3ae"] if dark else ["#625BEE"],
                        )
                        fig.update_traces(
                            hovertemplate="%{y}<br>Median: $%{x:,.0f}<br>Listings: %{customdata[0]:,}<extra></extra>"
                        )
                        fig.update_layout(height=300, margin=dict(l=8, r=12, t=8, b=8))
                        fig.update_xaxes(title_text=None, tickprefix="$")
                        fig.update_yaxes(title_text=None, automargin=True)
                        st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                        config=market_plotly_config())
                    with right:
                        st.markdown("#### Top 5 by listing count")
                        top_volume["Area"] = top_volume["neighbourhood"] + ", " + top_volume["neighbourhood_group"]
                        fig = px.bar(
                            top_volume, x="listings", y="Area", orientation="h",
                            labels={"listings": "Listings"},
                            color_discrete_sequence=["#60a5fa"] if dark else ["#13A8A8"],
                        )
                        fig.update_layout(height=300, margin=dict(l=8, r=12, t=8, b=8))
                        fig.update_xaxes(title_text=None)
                        fig.update_yaxes(title_text=None, automargin=True)
                        st.plotly_chart(market_chart_theme(fig, dark, height=400), width="stretch",
                                        config=market_plotly_config())

                    area_choices = [
                        f"{item.neighbourhood} · {item.neighbourhood_group}"
                        for item in reliable.itertuples()
                    ]
                    area_lookup = {
                        f"{item.neighbourhood} · {item.neighbourhood_group}":
                        (item.neighbourhood_group, item.neighbourhood)
                        for item in reliable.itertuples()
                    }
                    if st.session_state.get("market_prediction_area") not in area_choices:
                        st.session_state.market_prediction_area = area_choices[0]
                    action_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
                    chosen_area = action_col.selectbox(
                        "Choose an area to price", area_choices, key="market_prediction_area"
                    )
                    borough_to_predict, hood_to_predict = area_lookup[chosen_area]
                    button_col.button(
                        "Predict here", type="primary", width="stretch",
                        on_click=open_prediction_for_location,
                        args=(borough_to_predict, hood_to_predict),
                        key="market_predict_area",
                    )

                st.markdown('<div class="market-section-title">Explore listing locations</div>'
                            '<div class="market-section-note">Map markers use actual listing coordinates. Hover to see neighbourhood, room type, and the historical asking price.</div>',
                            unsafe_allow_html=True)
                points = filtered[
                    ["latitude", "longitude", "price", "neighbourhood_group", "neighbourhood", "room_type"]
                ].dropna(subset=["latitude", "longitude"]).copy()
                if len(points) > 2500:
                    points = points.sample(2500, random_state=42)
                if points.empty:
                    st.info("No mapped listings match the current filters.")
                else:
                    layer = pdk.Layer(
                        "ScatterplotLayer", data=points, get_position="[longitude, latitude]",
                        get_radius=42, radius_min_pixels=2, radius_max_pixels=12,
                        get_fill_color=[45, 212, 191, 175], get_line_color=[226, 232, 240, 180],
                        line_width_min_pixels=1, pickable=True, auto_highlight=True,
                    )
                    view = pdk.ViewState(latitude=40.72, longitude=-73.94, zoom=9.1, pitch=15)
                    map_style = (
                        "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
                        if dark else "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
                    )
                    tooltip = ("<b>{neighbourhood}</b> · {neighbourhood_group}<br/>"
                               "{room_type}<br/>Asking price: " + chr(36) + "{price}")
                    deck = pdk.Deck(
                        layers=[layer], initial_view_state=view, map_style=map_style,
                        tooltip={"html": tooltip, "style": {
                            "backgroundColor": "#101722", "color": "#f3f0e8",
                            "border": "1px solid #19c3ae",
                        }},
                    )
                    with st.container(key="market_map_card"):
                        st.pydeck_chart(deck, width="stretch", height=460)
                    st.caption(f"Showing {len(points):,} mapped listings after filtering. Large views are sampled to keep rendering responsive.")


elif page == "Explainable AI":
    with st.container(key="explainable_page"):
        st.markdown(f"""
        <header class="explain-header">
          <div><div class="section-kicker">MODEL TRANSPARENCY</div>
          <h1>Explainable AI</h1>
          <p>Understand what drives your Airbnb price prediction and how each property feature influences the model’s decision.</p></div>
          <div class="explain-feature-art" role="img" aria-label="Model factors: location, room type, host, and nightly price">
            <div class="explain-feature-art-head"><i></i><span>What shapes the estimate?</span></div>
            <div class="explain-feature-grid">
              <div class="explain-feature-item"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.5"/></svg><span>Location</span></div>
              <div class="explain-feature-item"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 18v-7a2 2 0 0 1 2-2h5a3 3 0 0 1 3 3v6M3 15h18v3M13 12a3 3 0 0 1 3-3h3a2 2 0 0 1 2 2v4"/><path d="M5 18v2m14-2v2"/></svg><span>Room type</span></div>
              <div class="explain-feature-item"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3"/><path d="M3 20v-2a6 6 0 0 1 12 0v2M16 5a3 3 0 0 1 0 6m2 3a5 5 0 0 1 3 4v2"/></svg><span>Host</span></div>
              <div class="explain-feature-item"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2v20M17 6H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg><span>Nightly price</span></div>
            </div>
          </div>
        </header>
        """,unsafe_allow_html=True)

        result=st.session_state.get("prediction_result")
        if result is None:
            with st.container(key="explain_empty_state"):
                st.markdown(
                    '<section class="explain-empty">'
                    '<div class="explain-empty-icon" aria-hidden="true"><svg viewBox="0 0 32 32">'
                    '<path d="M16 3.5 19 12l8.5 3-8.5 3-3 8.5L13 18l-8.5-3 8.5-3z"/>'
                    '<path d="M25 4v5m-2.5-2.5h5M6 23v4m-2-2h4"/></svg></div>'
                    '<div><div class="section-kicker">START WITH A REAL ESTIMATE</div>'
                    '<h2>Create a prediction to see its explanation</h2>'
                    '<p>Individual SHAP results are available after StayWise generates a price estimate. Then you can explore the model’s contribution values for that property.</p>'
                    '<span class="explain-empty-note">No prediction yet · no individual explanation shown</span></div></section>',
                    unsafe_allow_html=True)
                st.button("Create a price prediction",type="primary",on_click=go_to,
                          args=("Price Prediction",),key="explain_start_prediction",width="stretch")
        else:
            row=result["row"].iloc[0]
            price=float(result["price"])
            room_name=str(row["room_type"])
            place_name=f"{row['neighbourhood']}, {row['neighbourhood_group']}"
            st.markdown('<div class="explain-section-title">Prediction being explained</div>'
                        '<div class="explain-section-note">Latest estimate generated from the property inputs below.</div>',
                        unsafe_allow_html=True)
            reveal_class = "result-reveal" if show_result_reveal else ""
            st.markdown(
                f'<section class="explain-estimate-card"><div class="explain-estimate-kicker">'
                f'CURRENT MODEL ESTIMATE · BASED ON THIS PROPERTY</div>'
                f'<div class="result-card {reveal_class}"><div class="result-card-head">'
                f'<div class="result-label">ESTIMATED NIGHTLY PRICE · USD</div>'
                f'<span class="ready-pill">{html.escape(room_name)}</span></div>'
                f'<div class="result-price">{chr(36)}{price:,.0f} <span style="font-size:1rem;font-weight:600">/ night</span></div>'
                f'<div class="result-sub">{html.escape(place_name)}</div></div></section>',
                unsafe_allow_html=True)
            profile=st.columns(4)
            profile[0].metric("Minimum stay",f"{int(row['minimum_nights'])} nights")
            profile[1].metric("Host listings",f"{int(row['calculated_host_listings_count']):,}")
            profile[2].metric("Days available",f"{int(row['availability_365']):,} / 365")
            profile[3].metric("Reviews",f"{int(row['number_of_reviews']):,}")
            st.markdown(
                f'<div class="explain-profile-caption">{float(row["latitude"]):.4f}, '
                f'{float(row["longitude"]):.4f} · {float(row["reviews_per_month"]):.1f} reviews per month</div>',
                unsafe_allow_html=True)

            local_source=result["local"].copy()
            base_value=result.get("shap_base_value")
            shap_error=None
            shap_additive=bool(result.get("shap_additive",False))
            if result.get("method")=="SHAP" and result.get("shap_values") is not None:
                # Reuse the exact local SHAP calculation made with the prediction.
                local_source=result["shap_values"].copy()
            elif result.get("method")=="SHAP" and explainer is not None:
                # Backfill explanations from predictions saved by an older app session.
                try:
                    from scipy import sparse

                    transformed=model.named_steps["preprocessing"].transform(result["row"])
                    if sparse.issparse(transformed):
                        transformed=transformed.toarray()
                    explanation=explainer(transformed)
                    values=np.asarray(explanation.values).reshape(-1)
                    base_value=float(np.asarray(explanation.base_values).reshape(-1)[0])
                    if len(values)==len(feature_names):
                        local_source=pd.DataFrame({"Feature":feature_names,"Impact ($)":values})
                        model_output=float(result["price"])
                        shap_additive=abs(base_value+float(values.sum())-model_output)<=max(.05,abs(model_output)*1e-5)
                        result["shap_values"]=local_source
                        result["shap_base_value"]=base_value
                        result["shap_additive"]=shap_additive
                        st.session_state.prediction_result=result
                    else:
                        shap_error="SHAP output did not match the model feature list."
                except Exception as error:
                    shap_error=str(error)

            local=grouped_local_impacts(local_source,row)
            local=local.reindex(local["Impact ($)"].abs().sort_values(ascending=False).index)
            uses_shap=result.get("method")=="SHAP" and shap_error is None
            additive=uses_shap and shap_additive

            if uses_shap and base_value is not None:
                baseline_display=f"{chr(36)}{float(base_value):,.0f}"
                net_change=price-float(base_value)
                net_display=f"+{chr(36)}{net_change:,.0f}" if net_change>=0 else f"-{chr(36)}{abs(net_change):,.0f}"
                baseline_note="Expected model output before this listing’s SHAP contributions."
                net_note=("Estimate minus SHAP baseline." if additive else
                          "Estimate minus baseline; the local values did not reconcile to a waterfall.")
            else:
                baseline_display="Unavailable"
                net_display="Not additive"
                baseline_note="No SHAP baseline is available for this explanation."
                net_note="Fallback contributions are approximate and cannot be summed."
            kpi_html=(
                '<div class="explain-kpi-grid" aria-label="Estimate explanation summary">'
                f'<article class="explain-kpi"><div class="explain-kpi-label">SHAP baseline</div>'
                f'<div class="explain-kpi-value">{html.escape(baseline_display)}</div>'
                f'<div class="explain-kpi-note">{html.escape(baseline_note)}</div></article>'
                f'<article class="explain-kpi"><div class="explain-kpi-label">Model estimate</div>'
                f'<div class="explain-kpi-value">{chr(36)}{price:,.0f}</div>'
                '<div class="explain-kpi-note">The trained model’s nightly estimate for this listing.</div></article>'
                f'<article class="explain-kpi"><div class="explain-kpi-label">Net adjustment</div>'
                f'<div class="explain-kpi-value">{html.escape(net_display)}</div>'
                f'<div class="explain-kpi-note">{html.escape(net_note)}</div></article></div>'
            )
            st.markdown(kpi_html,unsafe_allow_html=True)

            st.markdown('<div class="explain-section-title">Individual prediction explanation</div>'
                        '<div class="explain-section-note">These values show how the fitted model responded to this listing’s inputs. They describe model behavior, not real-world causes.</div>',
                        unsafe_allow_html=True)
            if additive:
                ranked=local.head(7)
                labels=ranked["Feature"].tolist()
                impacts=ranked["Impact ($)"].astype(float).tolist()
                rest=local.iloc[7:]
                if not rest.empty:
                    labels.append("Other features")
                    impacts.append(float(rest["Impact ($)"].sum()))
                waterfall=go.Figure(go.Waterfall(
                    orientation="v",
                    measure=["absolute"]+["relative"]*len(impacts)+["total"],
                    x=["SHAP baseline"]+labels+["Model estimate"],
                    y=[base_value]+impacts+[0],
                    increasing={"marker":{"color":"#25cfb8" if dark else "#625BEE"}},
                    decreasing={"marker":{"color":"#f28f70" if dark else "#F08C69"}},
                    totals={"marker":{"color":"#65c9e8" if dark else "#13A8A8"}},
                    connector={"line":{"color":"#8ba6ba78","width":1.2}},
                    hovertemplate="%{x}<br>Contribution or estimate: $%{y:,.2f}<extra></extra>",
                    text=[f"{chr(36)}{base_value:,.0f}"]+[f"{chr(36)}{v:+,.0f}" for v in impacts]+[f"{chr(36)}{price:,.0f}"],
                    textposition="outside",textfont=dict(size=12,color="#eaf3fc" if dark else "#20243A")))
                waterfall.update_layout(
                    margin=dict(l=22,r=22,t=34,b=132),showlegend=False,
                    waterfallgap=.3,xaxis=dict(tickangle=-24,automargin=True,tickfont=dict(size=11)),
                    yaxis=dict(title="Nightly estimate (USD)",tickprefix="$",gridcolor="#7bb1c22b",
                               zerolinecolor="#7bb1c255",automargin=True),
                )
                with st.container(key="explain_waterfall_card"):
                    st.markdown('<div class="explain-visual-card-head">SHAP waterfall · baseline to estimate</div>'
                                '<div class="explain-visual-card-note">Teal bars raise the estimate; coral bars lower it. The final total matches the model estimate when SHAP contributions reconcile.</div>',
                                unsafe_allow_html=True)
                    st.plotly_chart(explain_chart_theme(waterfall,dark,height=470),width="stretch",
                        config={"displayModeBar":"hover","displaylogo":False,"responsive":True})
            elif uses_shap:
                st.info("SHAP values are available, but do not reconcile with the model output closely enough for a waterfall. The contribution chart is shown without a baseline.")
            elif shap_error:
                st.info("A fresh SHAP calculation was unavailable. The saved local contribution values are shown.")
            else:
                st.info("This prediction uses the existing one-feature sensitivity fallback. Its values are approximate and are not additive.")

            with st.container(key="explain_impact_card"):
                st.markdown('<div class="explain-visual-card-head">Feature impact</div>'
                            '<div class="explain-visual-card-note">Each bar shows an individual model contribution. Fallback values are approximate and non-additive.</div>',
                            unsafe_allow_html=True)
                impact_fig=px.bar(local.sort_values("Impact ($)"),x="Impact ($)",y="Feature",
                    orientation="h",color="Impact ($)",
                    color_continuous_scale=( ["#f28f70","#73869a","#25cfb8"] if dark
                        else ["#F08C69", "#8493AD", "#625BEE"]),color_continuous_midpoint=0,
                    labels={"Impact ($)":"Contribution to estimate (USD)","Feature":"Property feature"})
                impact_fig.update_traces(hovertemplate="%{y}<br>Contribution: $%{x:+,.2f}<extra></extra>",
                                         marker_line_width=0)
                impact_fig.update_layout(height=max(390,min(560,32*len(local)+120)),
                    margin=dict(l=12,r=22,t=18,b=56),coloraxis_showscale=False)
                impact_fig.update_xaxes(title_text="Contribution to this estimate (USD)",tickprefix="$",
                    zeroline=True,zerolinecolor="#e5edf077",gridcolor="#7bb1c22b")
                impact_fig.update_yaxes(title_text=None,automargin=True)
                st.plotly_chart(explain_chart_theme(impact_fig,dark),width="stretch",
                    config={"displayModeBar":"hover","displaylogo":False,"responsive":True})

            st.markdown('<div class="explain-section-title">Top 3 factors</div>'
                        '<div class="explain-section-note">Positive values raised the estimate; negative values lowered it relative to baseline.</div>',
                        unsafe_allow_html=True)
            top_factors=local.reindex(
                local["Impact ($)"].abs().sort_values(ascending=False).index
            ).head(3)
            reasons=[]
            for _,item in top_factors.iterrows():
                impact=float(item["Impact ($)"])
                direction="Raised" if impact>0 else "Lowered" if impact<0 else "Did not change"
                amount=f"{chr(36)}{abs(impact):,.2f}"
                if uses_shap:
                    card_class="is-up" if impact>0 else "is-down" if impact<0 else "is-neutral"
                    label="Raised the estimate" if impact>0 else "Lowered the estimate" if impact<0 else "No estimate change"
                    detail=f"{direction} the estimate by {amount} relative to the SHAP baseline."
                else:
                    card_class="is-approx"
                    label="Approximate contribution"
                    detail=(f"One-feature sensitivity suggests a {direction.lower()} of {amount}; "
                            "this fallback is approximate and non-additive.")
                reasons.append((card_class,label,item["Feature"],detail))
            if not reasons:
                reasons.append(("is-neutral","No clear contribution","No standout feature",
                    "No non-zero contribution was available in the saved explanation."))
            reason_html="".join(
                f'<article class="explain-reason {html.escape(card_class)}"><div class="explain-reason-label">{html.escape(label)}</div>'
                f'<div class="explain-reason-value">{html.escape(str(value))}</div>'
                f'<div class="explain-reason-detail">{html.escape(detail)}</div></article>'
                for card_class,label,value,detail in reasons)
            st.markdown(f'<div class="explain-reason-grid">{reason_html}</div>',unsafe_allow_html=True)
            st.caption(
                "SHAP shares the difference between this estimate and its model baseline across encoded inputs. "
                "Grouped values show original property fields."
                if uses_shap else
                "The fallback varies encoded inputs against a typical row. It supports rough comparisons, but is not additive."
            )

        st.markdown('<div class="explain-section-title">Global feature importance</div>'
                    '<div class="explain-section-note">A model-wide view, separate from the explanation for this property.</div>',
                    unsafe_allow_html=True)
        global_top=global_importance.copy()
        global_top["Feature"]=[readable_feature_name(name) for name in global_top["Feature"]]
        global_top=global_top.head(12).sort_values("Mean Absolute SHAP")
        with st.container(key="explain_global_card"):
            st.markdown('<div class="explain-global-eyebrow">GLOBAL MODEL EXPLANATION</div>'
                        '<div class="explain-global-title">Mean absolute SHAP impact</div>'
                        '<p class="explain-global-note">Each bar is the average size of an input’s SHAP contribution across the saved model analysis. Longer bars mean a stronger average influence on the model output; they are not real-world causes.</p>',
                        unsafe_allow_html=True)
            global_fig=px.bar(global_top,x="Mean Absolute SHAP",y="Feature",orientation="h",
                color="Mean Absolute SHAP",
                labels={"Mean Absolute SHAP":"Average absolute contribution (USD)","Feature":"Model input"},
                color_continuous_scale=( ["#126b6c","#169f9f","#25cfb8","#73dff1"] if dark
                    else ["#625BEE", "#13A8A8", "#8B7CF6", "#42B8D5"]))
            global_fig.update_traces(hovertemplate="%{y}<br>Mean absolute SHAP: $%{x:,.2f}<extra></extra>",width=.66)
            global_fig.update_layout(height=max(440,34*len(global_top)+120),
                margin=dict(l=12,r=24,t=18,b=62),coloraxis_showscale=False)
            global_fig.update_xaxes(title_text="Mean absolute SHAP value (USD)",tickprefix="$",
                gridcolor="#7bb1c22b",zerolinecolor="#7bb1c244")
            global_fig.update_yaxes(title_text=None,automargin=True,tickfont=dict(size=13))
            st.plotly_chart(explain_chart_theme(global_fig,dark),width="stretch",
                config={"displayModeBar":"hover","displaylogo":False,"responsive":True})

        with st.container(key="explain_model_transparency"):
            with st.expander("Model transparency and limitations"):
                model_name=type(model.named_steps["model"]).__name__
                names={"GradientBoostingRegressor":"Gradient Boosting Regressor",
                       "RandomForestRegressor":"Random Forest Regressor",
                       "LinearRegression":"Linear Regression"}
                raw_features=list(model.named_steps["preprocessing"].feature_names_in_)
                meta=st.columns(3)
                meta[0].metric("Model",names.get(model_name,model_name))
                meta[1].metric("Task","Price regression")
                meta[2].metric("Input fields",f"{len(raw_features)}")
                st.markdown('<div class="explain-inputs-title">Model input fields</div>',unsafe_allow_html=True)
                st.write(" · ".join(readable_feature_name(name) for name in raw_features))
                st.markdown(
                    '<div class="explain-limitations"><strong>Dataset and limitations</strong><br>'
                    'The model uses Airbnb NYC listings from 2019. Prices are historical nightly asking prices, not completed booking amounts or current quotes. Feature contributions describe fitted model behavior and do not establish real-world causes.</div>',
                    unsafe_allow_html=True)
                show_model_metrics(test_metrics)

else:  # About the Project
    with st.container(key="about_page"):
        art_html=(f'<img src="{photo_url(NYC_BUILDING_PHOTO, 1000, 74)}" '
                  'alt="New York City residential buildings at dusk" loading="lazy" decoding="async">')

        with st.container(key="about_hero_group"):
            st.markdown(f"""
            <section class="about-hero about-reveal">
              <div class="about-hero-copy">
                <div class="about-eyebrow">STAYWISE · PROJECT STORY</div>
                <h1>Smarter Insights.<br><span>Better Stays.</span></h1>
                <p>Explore NYC Airbnb prices, compare neighbourhoods, and see what shapes each model estimate.</p>
              </div>
              <div class="about-hero-art">{art_html}<div class="about-art-label">NYC LISTINGS · DATA-DRIVEN INSIGHTS</div></div>
            </section>
            """,unsafe_allow_html=True)
            hero_buttons=st.columns([1,1])
            hero_buttons[0].button("Explore Market",type="primary",width="stretch",
                on_click=go_to,args=("Market Insights",),key="about_hero_market")
            hero_buttons[1].button("See the model",width="stretch",
                on_click=go_to,args=("Explainable AI",),key="about_hero_explain")

        st.markdown("""
        <section class="about-section about-reveal">
          <div class="about-section-head"><div><div class="section-kicker">THE STAYWISE APPROACH</div>
          <h2>Turning data into decisions.</h2></div>
          <p>One connected journey: estimate a listing, read its market context, and inspect the model’s contribution signals.</p>
          </div>
          <div class="about-solution-grid">
            <article class="about-solution-card"><div class="about-solution-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 19V5m0 14h17M7 15l4-4 3 2 6-7"/><path d="M16 6h4v4"/></svg></div><div class="about-solution-kicker">01 · PREDICT</div>
            <h3>Estimate a nightly price</h3><p>Enter listing and location details to get a nightly asking-price estimate from the saved NYC regression pipeline.</p></article>
            <article class="about-solution-card"><div class="about-solution-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 19V5m0 14h16"/><path d="M7 15h2v4H7zm4-5h2v9h-2zm4-4h2v13h-2zm4 2h2v11h-2z"/></svg></div><div class="about-solution-kicker">02 · EXPLORE</div>
            <h3>Read the market</h3><p>Compare historical borough and room-type patterns with interactive charts, filters, and mapped listings.</p></article>
            <article class="about-solution-card"><div class="about-solution-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2M4 4l2 2m12-2-2 2"/></svg></div><div class="about-solution-kicker">03 · UNDERSTAND</div>
            <h3>Inspect the estimate</h3><p>Review local SHAP contributions when available, alongside global feature importance, to understand model behavior.</p></article>
          </div>
        </section>
        """,unsafe_allow_html=True)

        model_name=type(model.named_steps["model"]).__name__
        model_title={
            "GradientBoostingRegressor":"Gradient Boosting",
            "RandomForestRegressor":"Random Forest",
            "LinearRegression":"Linear Regression",
        }.get(model_name,model_name)
        workflow=[
            ("01","Start with NYC listings","Load the public Inside Airbnb 2019 listings and inspect the fields, price ranges, and neighbourhood patterns."),
            ("02","Clean and prepare","Exclude non-positive prices, fill missing reviews-per-month values, then preprocess numeric and categorical inputs in the model pipeline."),
            ("03","Compare regressors",f"Evaluate regression candidates with validation and select the saved {html.escape(model_title)} pipeline."),
            ("04","Evaluate and explain","Report held-out MAE, RMSE, and R²; use saved SHAP analysis to summarize model contributions."),
            ("05","Connect the app","Load the fitted pipeline and historical listings in Streamlit for live estimates, market charts, and model explanations."),
        ]
        workflow_html="".join(
            f'<article class="about-step about-reveal"><div class="about-step-number">{num}</div>'
            f'<h3>{title}</h3><p>{description}</p></article>'
            for num,title,description in workflow
        )
        with st.expander("Project workflow", expanded=False):
            st.markdown(
                f'<div class="about-section-head"><div><div class="section-kicker">PROJECT JOURNEY</div>'
                f'<h2>From dataset to interactive tool.</h2></div></div>'
                f'<div class="about-timeline">{workflow_html}</div>',
                unsafe_allow_html=True,
            )

        technologies=[
            ("Py","Python","Project language for the notebook and application."),
            ("pd","Pandas","Loads, cleans, and summarizes the NYC listing data."),
            ("np","NumPy","Supports numerical operations and model outputs."),
            ("sp","SciPy","Handles sparse matrices in preprocessing and evaluation."),
            ("sk","Scikit-learn","Preprocessing, regression pipelines, model selection, and metrics."),
            ("SH","SHAP","Explains local predictions and summarizes global feature importance."),
            ("jb","Joblib","Saves and loads the fitted model pipeline."),
            ("Pl","Plotly","Builds interactive charts in the Streamlit application."),
            ("Pd","PyDeck","Renders the interactive listing map."),
            ("M","Matplotlib","Creates exploratory and model-analysis figures in the notebook."),
            ("Sb","Seaborn","Supports exploratory statistical visualizations in the notebook."),
            ("St","Streamlit","Runs the interactive StayWise web application."),
            ("J","Jupyter","Hosts the project’s data analysis and model-training workflow."),
        ]
        tech_html="".join(
            f'<article class="about-tech-card"><span class="about-tech-icon" aria-hidden="true">{html.escape(icon)}</span>'
            f'<div><h3>{html.escape(name)}</h3><p>{html.escape(role)}</p></div></article>'
            for icon,name,role in technologies
        )
        with st.expander("Tools used", expanded=False):
            st.markdown('<div class="about-section-head"><div><div class="section-kicker">PROJECT TOOLKIT</div>'
                        '<h2>Tools behind the experience.</h2></div>'
                        '<p>Technologies used in the notebook and the running StayWise application.</p></div>'
                        f'<div class="about-tech-grid">{tech_html}</div>',unsafe_allow_html=True)

        borough_total=int(listings["neighbourhood_group"].nunique())
        room_total=int(listings["room_type"].nunique())
        st.markdown(f"""
        <section class="about-section about-reveal">
          <div class="about-section-head"><div><div class="section-kicker">THE DATA</div>
          <h2>A focused snapshot of NYC listings.</h2></div>
          <p>Counts are calculated from the cleaned listings loaded by StayWise; non-positive nightly prices are excluded.</p></div>
          <div class="about-data-band">
            <div class="about-data-topline"><div><h3>Airbnb NYC 2019 public listing dataset</h3>
            <p>Public NYC listing snapshot from 2019. Prices describe historical nightly asking rates, not completed bookings or current market quotes.</p></div>
            <div class="about-data-source">SOURCE · INSIDE AIRBNB</div></div>
          </div>
        </section>
        """,unsafe_allow_html=True)
        dataset_metrics=st.columns(4)
        dataset_metrics[0].metric("Listings used",f"{len(listings):,}")
        dataset_metrics[1].metric("NYC boroughs",f"{borough_total}")
        dataset_metrics[2].metric("Room types",f"{room_total}")
        dataset_metrics[3].metric("Dataset fields",f"{listings.shape[1]}")
        st.markdown('<div class="about-data-footnote">Historical data note · This project describes NYC Airbnb listings captured in 2019. The figures are not current price guidance and do not represent completed booking prices.</div>',unsafe_allow_html=True)

        with st.container(key="about_footer"):
            st.markdown(
                '<footer class="about-footer-shell"><div class="about-footer-brand">'
                '<span class="about-footer-mark">S</span><div><strong>StayWise</strong>'
                '<span>NYC PRICE INTELLIGENCE</span></div></div>'
                '<p>Explore historical NYC Airbnb listings, estimate nightly asking prices, and inspect how the fitted model responds to listing details.</p>'
                '<div class="about-footer-meta"><span>Inside Airbnb · NYC listings · 2019</span>'
                '<span>© 2026 StayWise · Student project</span></div></footer>',unsafe_allow_html=True)
            footer_nav=st.columns(5)
            for col,(label,destination,key) in zip(footer_nav,[
                ("Home","Home","about_footer_home"),
                ("Predict","Price Prediction","about_footer_predict"),
                ("Insights","Market Insights","about_footer_insights"),
                ("Explain AI","Explainable AI","about_footer_explain"),
                ("About","About the Project","about_footer_about"),
            ]):
                col.button(label,on_click=go_to,args=(destination,),key=key,width="stretch")


if page not in ("Home", "About the Project"):
    st.markdown(f"<hr><p style='text-align:center;color:{muted_text}'>StayWise · NYC Airbnb 2019</p>", unsafe_allow_html=True)

st.markdown("""
<style>
/* Keep the navigation flush with the top edge; later page styles otherwise
   reintroduce top padding on the Streamlit content container. */
.stAppViewContainer > section.main,
.stAppViewContainer [data-testid="stMainBlockContainer"],
.stApp .block-container {
  margin-top: 0 !important;
  padding-top: 0 !important;
}
.st-key-top_navigation {
  top: 0 !important;
  margin-top: 0 !important;
}
@media (max-width: 760px) {
  .stApp .block-container { padding-top: 0 !important; }
}
</style>
""", unsafe_allow_html=True)

st.html("""
<script>
(() => {
  let progressBar = document.getElementById('staywise-scroll-progress');
  if (!progressBar) {
    progressBar = document.createElement('div');
    progressBar.id = 'staywise-scroll-progress';
    progressBar.setAttribute('aria-hidden', 'true');
    progressBar.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:3px;z-index:999999;background:linear-gradient(90deg,#19c3ae,#79f0dd);transform:scaleX(0);transform-origin:left center;pointer-events:none;will-change:transform;';
    document.body.appendChild(progressBar);
  }
  const updateProgress = () => {
    const root = document.documentElement;
    const total = root.scrollHeight - window.innerHeight;
    const current = window.scrollY || root.scrollTop || 0;
    progressBar.style.transform = `scaleX(${total > 0 ? Math.min(current / total, 1) : 0})`;
  };
  if (!window.__staywiseScrollProgressInitialized) {
    window.addEventListener('scroll', updateProgress, { passive: true });
    window.addEventListener('resize', updateProgress, { passive: true });
    window.__staywiseScrollProgressInitialized = true;
  }
  updateProgress();
  if (window.__staywiseMetricCountObserver || !('IntersectionObserver' in window)) return;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const animate = (card) => {
    if (card.dataset.staywiseCounted === 'true') return;
    const value = card.querySelector('[data-testid="stMetricValue"]');
    if (!value) return;
    const raw = value.textContent.trim();
    const match = raw.match(/^([+$-]?)([\d,]+(?:\.\d+)?)(.*)$/);
    if (!match) return;
    card.dataset.staywiseCounted = 'true';
    if (reducedMotion) return;
    const target = Number(match[2].replaceAll(',', ''));
    if (!Number.isFinite(target) || target === 0) return;
    const decimals = (match[2].split('.')[1] || '').length;
    const format = (number) => number.toLocaleString(undefined, {
      minimumFractionDigits: decimals, maximumFractionDigits: decimals
    });
    const start = performance.now();
    const duration = 680;
    const tick = (now) => {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      value.textContent = `${match[1]}${format(target * eased)}${match[3]}`;
      if (progress < 1) requestAnimationFrame(tick);
    };
    value.textContent = `${match[1]}${format(0)}${match[3]}`;
    requestAnimationFrame(tick);
  };
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      animate(entry.target);
      observer.unobserve(entry.target);
    });
  }, { threshold: 0.35 });
  const observeMetrics = (node) => {
    if (!(node instanceof Element)) return;
    if (node.matches('[data-testid="stMetric"]')) observer.observe(node);
    node.querySelectorAll('[data-testid="stMetric"]').forEach((metric) => observer.observe(metric));
  };
  observeMetrics(document.body);
  const mutations = new MutationObserver((records) => {
    records.forEach((record) => record.addedNodes.forEach(observeMetrics));
  });
  mutations.observe(document.body, { childList: true, subtree: true });
  window.__staywiseMetricCountObserver = { observer, mutations };
})();
</script>
""", unsafe_allow_javascript=True)



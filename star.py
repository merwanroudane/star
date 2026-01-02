"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        SMOOTH TRANSITION AUTOREGRESSIVE MODELS - COMPLETE GUIDE              ║
║                    STAR | ESTAR | LSTAR | MTAR | TAR                         ║
║                                                                               ║
║  A Comprehensive Educational & Analytical Application                         ║
║  Author: Econometric Research Tools                                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, differential_evolution
from scipy.special import expit
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
# STREAMLIT PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Smooth Transition Models | STAR ESTAR LSTAR MTAR",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# GOLDEN THEME CSS STYLING
# ══════════════════════════════════════════════════════════════════════════════

GOLDEN_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600;700&family=Cormorant+Garamond:ital,wght@0,300;0,400;0,500;0,600;1,400&family=Playfair+Display:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');
    
    /* Main background - elegant light cream/ivory */
    .stApp {
        background: linear-gradient(135deg, #faf8f5 0%, #f5f0e6 25%, #fdfcfa 50%, #f8f4ec 75%, #faf8f5 100%);
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Golden title styling */
    .golden-title {
        font-family: 'Cinzel', serif;
        background: linear-gradient(135deg, #b8860b 0%, #8b6914 25%, #a67c00 50%, #8b6914 75%, #b8860b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.2rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: 3px;
        text-shadow: 0 2px 4px rgba(139, 105, 20, 0.2);
    }
    
    .golden-subtitle {
        font-family: 'Cormorant Garamond', serif;
        color: #8b6914;
        font-size: 1.4rem;
        text-align: center;
        font-style: italic;
        font-weight: 400;
        margin-bottom: 2rem;
        letter-spacing: 2px;
    }
    
    /* Sidebar styling - warm beige */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f5efe4 0%, #ebe3d4 50%, #f5efe4 100%);
        border-right: 2px solid rgba(139, 105, 20, 0.3);
    }
    
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stNumberInput label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stCheckbox label {
        color: #5c4a1f !important;
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.1rem;
        font-weight: 600;
    }
    
    /* Section headers */
    .section-header {
        font-family: 'Playfair Display', serif;
        background: linear-gradient(90deg, #8b6914, #a67c00, #8b6914);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(139, 105, 20, 0.4);
        letter-spacing: 1px;
    }
    
    .subsection-header {
        font-family: 'Playfair Display', serif;
        color: #6b5a2c;
        font-size: 1.5rem;
        font-weight: 500;
        margin: 1.5rem 0 0.8rem 0;
        letter-spacing: 0.5px;
    }
    
    /* Golden boxes for content - light with golden border */
    .golden-box {
        background: linear-gradient(145deg, #ffffff, #faf7f0);
        border: 1px solid rgba(139, 105, 20, 0.35);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(139, 105, 20, 0.1),
                    inset 0 1px 0 rgba(255, 255, 255, 0.8);
    }
    
    .golden-box-highlight {
        background: linear-gradient(145deg, #fdf8e8, #f8f0d8);
        border: 2px solid rgba(139, 105, 20, 0.5);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(139, 105, 20, 0.15);
    }
    
    /* Text styling - dark readable text */
    .golden-text {
        font-family: 'Cormorant Garamond', serif;
        color: #3d3425;
        font-size: 1.15rem;
        line-height: 1.8;
        text-align: justify;
    }
    
    .golden-label {
        font-family: 'Cinzel', serif;
        color: #6b5a2c;
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: 1px;
    }
    
    /* Equation boxes - soft golden background */
    .equation-box {
        background: linear-gradient(145deg, #fefcf5, #f8f3e5);
        border-left: 4px solid #a67c00;
        border-radius: 0 12px 12px 0;
        padding: 1.5rem 2rem;
        margin: 1.5rem 0;
        font-family: 'Cormorant Garamond', serif;
        box-shadow: 0 4px 12px rgba(139, 105, 20, 0.12);
    }
    
    /* Results tables */
    .results-table {
        background: #fdfcfa;
        border: 1px solid rgba(139, 105, 20, 0.3);
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #fefdfb, #f8f4ea);
        border: 1px solid rgba(139, 105, 20, 0.4);
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 3px 12px rgba(139, 105, 20, 0.1);
    }
    
    .metric-value {
        font-family: 'Cinzel', serif;
        color: #8b6914;
        font-size: 1.8rem;
        font-weight: 600;
    }
    
    .metric-label {
        font-family: 'Cormorant Garamond', serif;
        color: #5c4a1f;
        font-size: 1rem;
        margin-top: 0.3rem;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #f8f4ea;
        padding: 0.5rem;
        border-radius: 10px;
        border: 1px solid rgba(139, 105, 20, 0.3);
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Playfair Display', serif;
        color: #5c4a1f;
        background: transparent;
        border-radius: 8px;
        padding: 0.8rem 1.5rem;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(166, 124, 0, 0.25), rgba(166, 124, 0, 0.1));
        color: #8b6914 !important;
        border: 1px solid rgba(139, 105, 20, 0.5);
    }
    
    /* Buttons */
    .stButton > button {
        font-family: 'Cinzel', serif;
        background: linear-gradient(135deg, #a67c00 0%, #c5a028 50%, #a67c00 100%);
        color: #ffffff;
        border: none;
        border-radius: 8px;
        padding: 0.7rem 2rem;
        font-weight: 600;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(139, 105, 20, 0.25);
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #8b6914 0%, #a67c00 50%, #8b6914 100%);
        box-shadow: 0 6px 25px rgba(139, 105, 20, 0.4);
        transform: translateY(-2px);
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        font-family: 'Playfair Display', serif;
        background: #faf7f0;
        border: 1px solid rgba(139, 105, 20, 0.3);
        border-radius: 8px;
        color: #5c4a1f;
        font-weight: 500;
    }
    
    /* Info/Warning boxes */
    .stAlert {
        background: #fefdfb;
        border: 1px solid rgba(139, 105, 20, 0.3);
        border-radius: 8px;
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f5f0e6;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #a67c00, #8b6914);
        border-radius: 5px;
    }
    
    /* DataFrames */
    .dataframe {
        font-family: 'Cormorant Garamond', serif;
    }
    
    /* File uploader */
    .stFileUploader {
        border: 2px dashed rgba(139, 105, 20, 0.4);
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Success/Error messages */
    .success-msg {
        background: linear-gradient(145deg, rgba(76, 175, 80, 0.15), #fefdfb);
        border: 1px solid rgba(76, 175, 80, 0.5);
        border-radius: 8px;
        padding: 1rem;
        color: #2e7d32;
    }
    
    .error-msg {
        background: linear-gradient(145deg, rgba(244, 67, 54, 0.15), #fefdfb);
        border: 1px solid rgba(244, 67, 54, 0.5);
        border-radius: 8px;
        padding: 1rem;
        color: #c62828;
    }
    
    /* Divider */
    .golden-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #a67c00, transparent);
        margin: 2rem 0;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
"""

st.markdown(GOLDEN_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PLOTLY GOLDEN THEME (Light Background)
# ══════════════════════════════════════════════════════════════════════════════

PLOTLY_TEMPLATE = {
    'layout': {
        'paper_bgcolor': '#fdfcfa',
        'plot_bgcolor': '#faf8f5',
        'font': {
            'family': 'Cormorant Garamond, serif',
            'color': '#3d3425',
            'size': 14
        },
        'title': {
            'font': {
                'family': 'Playfair Display, serif',
                'color': '#5c4a1f',
                'size': 20
            }
        },
        'xaxis': {
            'gridcolor': 'rgba(139, 105, 20, 0.15)',
            'linecolor': 'rgba(139, 105, 20, 0.4)',
            'tickcolor': 'rgba(139, 105, 20, 0.4)',
            'title': {'font': {'color': '#5c4a1f'}},
            'tickfont': {'color': '#5c4a1f'}
        },
        'yaxis': {
            'gridcolor': 'rgba(139, 105, 20, 0.15)',
            'linecolor': 'rgba(139, 105, 20, 0.4)',
            'tickcolor': 'rgba(139, 105, 20, 0.4)',
            'title': {'font': {'color': '#5c4a1f'}},
            'tickfont': {'color': '#5c4a1f'}
        },
        'legend': {
            'bgcolor': '#fefdfb',
            'bordercolor': 'rgba(139, 105, 20, 0.3)',
            'borderwidth': 1,
            'font': {'color': '#5c4a1f'}
        },
        'colorway': ['#8b6914', '#a67c00', '#c5a028', '#b8860b', '#d4a017', '#cd853f', '#daa520']
    }
}

GOLDEN_COLORS = {
    'primary': '#8b6914',
    'secondary': '#a67c00',
    'tertiary': '#c5a028',
    'accent1': '#b8860b',
    'accent2': '#d4a017',
    'dark': '#3d3425',
    'light': '#faf8f5',
    'success': '#2e7d32',
    'warning': '#e65100',
    'error': '#c62828'
}

def apply_golden_layout(fig):
    """Apply golden theme to Plotly figure (light background)"""
    fig.update_layout(
        paper_bgcolor='#fdfcfa',
        plot_bgcolor='#faf8f5',
        font=dict(family='Cormorant Garamond, serif', color='#3d3425', size=14),
        title=dict(font=dict(family='Playfair Display, serif', color='#5c4a1f', size=20)),
        xaxis=dict(
            gridcolor='rgba(139, 105, 20, 0.15)',
            linecolor='rgba(139, 105, 20, 0.4)',
            tickcolor='rgba(139, 105, 20, 0.4)',
            title_font=dict(color='#5c4a1f'),
            tickfont=dict(color='#5c4a1f'),
            zeroline=False
        ),
        yaxis=dict(
            gridcolor='rgba(139, 105, 20, 0.15)',
            linecolor='rgba(139, 105, 20, 0.4)',
            tickcolor='rgba(139, 105, 20, 0.4)',
            title_font=dict(color='#5c4a1f'),
            tickfont=dict(color='#5c4a1f'),
            zeroline=False
        ),
        legend=dict(
            bgcolor='#fefdfb',
            bordercolor='rgba(139, 105, 20, 0.3)',
            borderwidth=1,
            font=dict(color='#5c4a1f')
        ),
        margin=dict(l=60, r=40, t=80, b=60)
    )
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# CORE ECONOMETRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

class TransitionFunctions:
    """Collection of transition functions for STAR models"""

    @staticmethod
    def logistic(s, gamma, c):
        """
        Logistic transition function (LSTAR)
        G(s; γ, c) = [1 + exp(-γ(s - c))]^(-1)
        """
        gamma = max(gamma, 0.001)
        return expit(gamma * (s - c))

    @staticmethod
    def exponential(s, gamma, c):
        """
        Exponential transition function (ESTAR)
        G(s; γ, c) = 1 - exp(-γ(s - c)²)
        """
        gamma = max(gamma, 0.001)
        return 1 - np.exp(-gamma * (s - c)**2)

    @staticmethod
    def logistic_second_order(s, gamma, c1, c2):
        """
        Second-order logistic transition function (LSTAR2)
        G(s; γ, c1, c2) = [1 + exp(-γ(s - c1)(s - c2))]^(-1)
        """
        gamma = max(gamma, 0.001)
        return expit(gamma * (s - c1) * (s - c2))

    @staticmethod
    def indicator_tar(s, c):
        """
        Indicator function for TAR models
        I(s > c) = 1 if s > c, 0 otherwise
        """
        return (s > c).astype(float)

    @staticmethod
    def indicator_mtar(delta_s, c):
        """
        Indicator function for MTAR models
        I(Δs > c) = 1 if Δs > c, 0 otherwise
        """
        return (delta_s > c).astype(float)


class STARModel:
    """Smooth Transition Autoregressive Model Estimation"""

    def __init__(self, y, p=1, d=1, model_type='LSTAR'):
        self.y = np.asarray(y).flatten()
        self.n = len(self.y)
        self.p = p  # AR order
        self.d = d  # Delay parameter
        self.model_type = model_type.upper()
        self.params = None
        self.fitted_values = None
        self.residuals = None
        self.transition_values = None

    def _create_lagged_matrix(self):
        """Create matrix of lagged values"""
        max_lag = max(self.p, self.d)
        n_obs = self.n - max_lag

        # Dependent variable
        Y = self.y[max_lag:]

        # Lagged values matrix (including constant)
        X = np.ones((n_obs, self.p + 1))
        for i in range(1, self.p + 1):
            X[:, i] = self.y[max_lag - i:-i] if i < max_lag else self.y[max_lag - i:self.n - i]

        # Transition variable
        S = self.y[max_lag - self.d:-self.d] if self.d < max_lag else self.y[max_lag - self.d:self.n - self.d]

        return Y, X, S

    def _transition_function(self, s, gamma, c):
        """Get appropriate transition function"""
        if self.model_type == 'LSTAR':
            return TransitionFunctions.logistic(s, gamma, c)
        elif self.model_type == 'ESTAR':
            return TransitionFunctions.exponential(s, gamma, c)
        else:
            return TransitionFunctions.logistic(s, gamma, c)

    def _objective(self, params, Y, X, S):
        """Objective function: Sum of squared residuals"""
        n_linear = X.shape[1]
        phi1 = params[:n_linear]  # Linear regime parameters
        phi2 = params[n_linear:2*n_linear]  # Nonlinear regime parameters
        gamma = params[2*n_linear]
        c = params[2*n_linear + 1]

        G = self._transition_function(S, gamma, c)
        y_hat = X @ phi1 + (X @ phi2) * G
        residuals = Y - y_hat

        return np.sum(residuals**2)

    def estimate(self, gamma_init=1.0, c_init=None):
        """Estimate STAR model parameters using NLS"""
        Y, X, S = self._create_lagged_matrix()
        n_linear = X.shape[1]

        # Initial values
        if c_init is None:
            c_init = np.median(S)

        # OLS estimates for initial linear parameters
        phi_ols = np.linalg.lstsq(X, Y, rcond=None)[0]

        # Initial parameter vector
        params_init = np.concatenate([phi_ols, phi_ols * 0.1, [gamma_init, c_init]])

        # Bounds
        bounds = [(None, None)] * (2 * n_linear)  # No bounds on AR parameters
        bounds.append((0.01, 100))  # Gamma > 0
        bounds.append((S.min(), S.max()))  # c within data range

        # Optimization
        try:
            result = minimize(
                self._objective,
                params_init,
                args=(Y, X, S),
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 1000}
            )

            self.params = result.x
            self.optimization_success = result.success

            # Calculate fitted values and residuals
            phi1 = self.params[:n_linear]
            phi2 = self.params[n_linear:2*n_linear]
            gamma = self.params[2*n_linear]
            c = self.params[2*n_linear + 1]

            G = self._transition_function(S, gamma, c)
            self.transition_values = G
            self.fitted_values = X @ phi1 + (X @ phi2) * G
            self.residuals = Y - self.fitted_values

            # Store components
            self.Y = Y
            self.X = X
            self.S = S
            self.gamma = gamma
            self.c = c
            self.phi1 = phi1
            self.phi2 = phi2

            # Calculate statistics
            self._calculate_statistics()

            return True

        except Exception as e:
            st.error(f"Optimization failed: {str(e)}")
            return False

    def _calculate_statistics(self):
        """Calculate model statistics"""
        n = len(self.residuals)
        k = len(self.params)

        # Sum of squared residuals
        self.ssr = np.sum(self.residuals**2)

        # Variance estimates
        self.sigma2 = self.ssr / (n - k)
        self.sigma = np.sqrt(self.sigma2)

        # R-squared
        y_mean = np.mean(self.Y)
        sst = np.sum((self.Y - y_mean)**2)
        self.r2 = 1 - self.ssr / sst
        self.adj_r2 = 1 - (1 - self.r2) * (n - 1) / (n - k - 1)

        # Information criteria
        self.aic = n * np.log(self.ssr / n) + 2 * k
        self.bic = n * np.log(self.ssr / n) + k * np.log(n)
        self.hqc = n * np.log(self.ssr / n) + 2 * k * np.log(np.log(n))

        # Log-likelihood
        self.log_likelihood = -0.5 * n * (np.log(2 * np.pi) + np.log(self.sigma2) + 1)


class LinearityTests:
    """Linearity tests for STAR models based on Luukkonen, Saikkonen and Teräsvirta (1988)"""

    @staticmethod
    def lm_test(y, p=1, d=1, test_type='all'):
        """
        LM-type test for linearity against STAR
        Based on Luukkonen, Saikkonen and Teräsvirta (1988)

        H0: Linear AR(p) model
        H1: STAR model

        Uses third-order Taylor expansion for better power.
        """
        y = np.asarray(y).flatten()
        n = len(y)
        max_lag = max(p, d)

        # Create matrices
        Y = y[max_lag:]
        n_obs = len(Y)

        # Regressors (constant + lags)
        X = np.ones((n_obs, p + 1))
        for i in range(1, p + 1):
            X[:, i] = y[max_lag - i:-i if i < max_lag else None]

        # Transition variable
        s = y[max_lag - d:-d if d < max_lag else None]

        # Auxiliary regression variables (Taylor expansion terms)
        # Include s, s^2, s^3 interactions with X
        Z = np.column_stack([
            X,
            X[:, 1:] * s[:, np.newaxis],
            X[:, 1:] * (s**2)[:, np.newaxis],
            X[:, 1:] * (s**3)[:, np.newaxis]
        ])

        # Restricted regression (linear model)
        beta_r = np.linalg.lstsq(X, Y, rcond=None)[0]
        u_r = Y - X @ beta_r
        ssr0 = np.sum(u_r**2)

        # Unrestricted regression (auxiliary)
        beta_u = np.linalg.lstsq(Z, Y, rcond=None)[0]
        u_u = Y - Z @ beta_u
        ssr1 = np.sum(u_u**2)

        # LM statistic
        lm_stat = n_obs * (ssr0 - ssr1) / ssr0
        df = Z.shape[1] - X.shape[1]
        p_value = 1 - stats.chi2.cdf(lm_stat, df)

        # F-statistic version (better small sample properties)
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n_obs - Z.shape[1]))
        f_p_value = 1 - stats.f.cdf(f_stat, df, n_obs - Z.shape[1])

        return {
            'LM_statistic': lm_stat,
            'LM_p_value': p_value,
            'F_statistic': f_stat,
            'F_p_value': f_p_value,
            'df': df,
            'df2': n_obs - Z.shape[1],
            'n_obs': n_obs,
            'SSR0': ssr0,
            'SSR1': ssr1,
            'R2_auxiliary': 1 - ssr1/ssr0
        }

    @staticmethod
    def lm_test_robust(y, p=1, d=1):
        """
        Robust LM test with heteroskedasticity-consistent standard errors
        """
        y = np.asarray(y).flatten()
        n = len(y)
        max_lag = max(p, d)

        Y = y[max_lag:]
        n_obs = len(Y)

        X = np.ones((n_obs, p + 1))
        for i in range(1, p + 1):
            X[:, i] = y[max_lag - i:-i if i < max_lag else None]

        s = y[max_lag - d:-d if d < max_lag else None]

        # Restricted model
        beta_r = np.linalg.lstsq(X, Y, rcond=None)[0]
        u_r = Y - X @ beta_r

        # Auxiliary variables
        Z_aux = np.column_stack([
            X[:, 1:] * s[:, np.newaxis],
            X[:, 1:] * (s**2)[:, np.newaxis],
            X[:, 1:] * (s**3)[:, np.newaxis]
        ])

        # Regress auxiliary variables on X
        V = Z_aux - X @ np.linalg.lstsq(X, Z_aux, rcond=None)[0]

        # Outer product gradient
        e = u_r.reshape(-1, 1)
        S = V * e

        # Robust LM statistic
        try:
            meat = S.T @ S
            bread = np.linalg.inv(V.T @ V)
            robust_stat = n_obs * np.trace(bread @ meat @ bread @ (V.T @ V))
            df = V.shape[1]
            p_value = 1 - stats.chi2.cdf(robust_stat, df)
        except:
            robust_stat = np.nan
            p_value = np.nan
            df = V.shape[1]

        return {
            'Robust_LM': robust_stat,
            'p_value': p_value,
            'df': df
        }

    @staticmethod
    def model_selection_test(y, p=1, d=1):
        """
        Sequential test for choosing between LSTAR and ESTAR
        Based on Teräsvirta (1994)

        Test sequence:
        H04: β4 = 0
        H03: β3 = 0 | β4 = 0
        H02: β2 = 0 | β3 = β4 = 0

        Decision rule:
        - If H03 has strongest rejection → LSTAR
        - If H04 or H02 has strongest rejection → ESTAR
        """
        y = np.asarray(y).flatten()
        n = len(y)
        max_lag = max(p, d)

        Y = y[max_lag:]
        n_obs = len(Y)

        # Regressors
        X = np.ones((n_obs, p + 1))
        for i in range(1, p + 1):
            X[:, i] = y[max_lag - i:-i if i < max_lag else None]

        s = y[max_lag - d:-d if d < max_lag else None]

        # Create auxiliary variables
        X1 = X[:, 1:]
        Z1 = X1 * s[:, np.newaxis]
        Z2 = X1 * (s**2)[:, np.newaxis]
        Z3 = X1 * (s**3)[:, np.newaxis]

        # Full auxiliary regression
        Z_full = np.column_stack([X, Z1, Z2, Z3])
        beta_full = np.linalg.lstsq(Z_full, Y, rcond=None)[0]
        u_full = Y - Z_full @ beta_full
        ssr_full = np.sum(u_full**2)

        # Test H04: β4 = 0 (coefficients on s^3 terms)
        Z_h04 = np.column_stack([X, Z1, Z2])
        beta_h04 = np.linalg.lstsq(Z_h04, Y, rcond=None)[0]
        u_h04 = Y - Z_h04 @ beta_h04
        ssr_h04 = np.sum(u_h04**2)

        df4 = p
        f4 = ((ssr_h04 - ssr_full) / df4) / (ssr_full / (n_obs - Z_full.shape[1]))
        p4 = 1 - stats.f.cdf(f4, df4, n_obs - Z_full.shape[1])

        # Test H03: β3 = 0 | β4 = 0
        Z_h03 = np.column_stack([X, Z1])
        beta_h03 = np.linalg.lstsq(Z_h03, Y, rcond=None)[0]
        u_h03 = Y - Z_h03 @ beta_h03
        ssr_h03 = np.sum(u_h03**2)

        df3 = p
        f3 = ((ssr_h03 - ssr_h04) / df3) / (ssr_h04 / (n_obs - Z_h04.shape[1]))
        p3 = 1 - stats.f.cdf(f3, df3, n_obs - Z_h04.shape[1])

        # Test H02: β2 = 0 | β3 = β4 = 0
        Z_h02 = X.copy()
        beta_h02 = np.linalg.lstsq(Z_h02, Y, rcond=None)[0]
        u_h02 = Y - Z_h02 @ beta_h02
        ssr_h02 = np.sum(u_h02**2)

        df2 = p
        f2 = ((ssr_h02 - ssr_h03) / df2) / (ssr_h03 / (n_obs - Z_h03.shape[1]))
        p2 = 1 - stats.f.cdf(f2, df2, n_obs - Z_h03.shape[1])

        # Decision rule based on Teräsvirta (1994)
        alpha = 0.05
        if p3 < alpha:
            recommendation = 'LSTAR'
            reason = 'H03 rejected: β3 ≠ 0 suggests odd function (LSTAR)'
        elif p4 < alpha or p2 < alpha:
            recommendation = 'ESTAR'
            reason = 'H04 or H02 rejected: even function (ESTAR)'
        else:
            recommendation = 'Linear (no STAR)'
            reason = 'No significant nonlinearity detected'

        # Determine strongest rejection
        p_values = {'F4 (H04)': p4, 'F3 (H03)': p3, 'F2 (H02)': p2}
        strongest = min(p_values, key=p_values.get)

        return {
            'F4': f4, 'p4': p4, 'df4': df4,
            'F3': f3, 'p3': p3, 'df3': df3,
            'F2': f2, 'p2': p2, 'df2': df2,
            'recommendation': recommendation,
            'reason': reason,
            'strongest_rejection': strongest
        }

    @staticmethod
    def delay_parameter_selection(y, p=1, d_max=6):
        """
        Select optimal delay parameter d
        Choose d that minimizes p-value of linearity test
        Based on Teräsvirta (1998)
        """
        results = []
        for d in range(1, d_max + 1):
            test = LinearityTests.lm_test(y, p, d)
            model_sel = LinearityTests.model_selection_test(y, p, d)
            results.append({
                'd': d,
                'LM_stat': test['LM_statistic'],
                'F_stat': test['F_statistic'],
                'p_value': test['F_p_value'],
                'recommendation': model_sel['recommendation']
            })

        df = pd.DataFrame(results)
        optimal_d = df.loc[df['p_value'].idxmin(), 'd']

        return df, int(optimal_d)

    @staticmethod
    def transition_variable_selection(y, exog=None, p=1, d_max=4):
        """
        Select optimal transition variable among candidates
        Tests each candidate and selects one with strongest rejection
        """
        results = []

        # Test lagged y values as transition variables
        for d in range(1, d_max + 1):
            test = LinearityTests.lm_test(y, p, d)
            results.append({
                'variable': f'y_{{t-{d}}}',
                'type': 'lagged_y',
                'd': d,
                'F_stat': test['F_statistic'],
                'p_value': test['F_p_value']
            })

        # Test time trend
        n = len(y)
        trend_test = LinearityTests._test_with_transition(y, np.arange(n), p)
        results.append({
            'variable': 'time trend',
            'type': 'trend',
            'd': None,
            'F_stat': trend_test['F_statistic'],
            'p_value': trend_test['p_value']
        })

        # Test exogenous variables if provided
        if exog is not None:
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            for j in range(exog.shape[1]):
                exog_test = LinearityTests._test_with_transition(y, exog[:, j], p)
                results.append({
                    'variable': f'exog_{j+1}',
                    'type': 'exogenous',
                    'd': None,
                    'F_stat': exog_test['F_statistic'],
                    'p_value': exog_test['p_value']
                })

        df = pd.DataFrame(results)
        optimal_idx = df['p_value'].idxmin()
        optimal_var = df.loc[optimal_idx]

        return df, optimal_var

    @staticmethod
    def _test_with_transition(y, s, p=1):
        """Helper function to test linearity with given transition variable"""
        y = np.asarray(y).flatten()
        s = np.asarray(s).flatten()
        n = min(len(y), len(s))

        y = y[:n]
        s = s[:n]

        Y = y[p:]
        s_t = s[p:]
        n_obs = len(Y)

        X = np.ones((n_obs, p + 1))
        for i in range(1, p + 1):
            X[:, i] = y[p - i:n - i]

        Z = np.column_stack([
            X,
            X[:, 1:] * s_t[:, np.newaxis],
            X[:, 1:] * (s_t**2)[:, np.newaxis],
            X[:, 1:] * (s_t**3)[:, np.newaxis]
        ])

        beta_r = np.linalg.lstsq(X, Y, rcond=None)[0]
        u_r = Y - X @ beta_r
        ssr0 = np.sum(u_r**2)

        beta_u = np.linalg.lstsq(Z, Y, rcond=None)[0]
        u_u = Y - Z @ beta_u
        ssr1 = np.sum(u_u**2)

        df = Z.shape[1] - X.shape[1]
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n_obs - Z.shape[1]))
        p_value = 1 - stats.f.cdf(f_stat, df, n_obs - Z.shape[1])

        return {'F_statistic': f_stat, 'p_value': p_value}

    @staticmethod
    def lstr2_vs_estar_test(y, p=1, d=1):
        """
        Test for choosing between LSTR2 and ESTAR models
        Both allow reswitching but differ in rapidity
        """
        y = np.asarray(y).flatten()
        n = len(y)
        max_lag = max(p, d)

        Y = y[max_lag:]
        n_obs = len(Y)

        X = np.ones((n_obs, p + 1))
        for i in range(1, p + 1):
            X[:, i] = y[max_lag - i:-i if i < max_lag else None]

        s = y[max_lag - d:-d if d < max_lag else None]

        # Test based on even vs odd powers
        X1 = X[:, 1:]
        Z_even = np.column_stack([X, X1 * (s**2)[:, np.newaxis], X1 * (s**4)[:, np.newaxis]])
        Z_odd = np.column_stack([X, X1 * s[:, np.newaxis], X1 * (s**3)[:, np.newaxis]])

        # Test even powers (suggests ESTAR)
        beta_r = np.linalg.lstsq(X, Y, rcond=None)[0]
        ssr0 = np.sum((Y - X @ beta_r)**2)

        beta_even = np.linalg.lstsq(Z_even, Y, rcond=None)[0]
        ssr_even = np.sum((Y - Z_even @ beta_even)**2)

        beta_odd = np.linalg.lstsq(Z_odd, Y, rcond=None)[0]
        ssr_odd = np.sum((Y - Z_odd @ beta_odd)**2)

        df_even = Z_even.shape[1] - X.shape[1]
        df_odd = Z_odd.shape[1] - X.shape[1]

        f_even = ((ssr0 - ssr_even) / df_even) / (ssr_even / (n_obs - Z_even.shape[1]))
        f_odd = ((ssr0 - ssr_odd) / df_odd) / (ssr_odd / (n_obs - Z_odd.shape[1]))

        p_even = 1 - stats.f.cdf(f_even, df_even, n_obs - Z_even.shape[1])
        p_odd = 1 - stats.f.cdf(f_odd, df_odd, n_obs - Z_odd.shape[1])

        if p_even < p_odd:
            recommendation = 'ESTAR'
            reason = 'Even powers (symmetric) more significant'
        else:
            recommendation = 'LSTR2'
            reason = 'Odd powers suggest two-threshold model'

        return {
            'F_even': f_even, 'p_even': p_even,
            'F_odd': f_odd, 'p_odd': p_odd,
            'recommendation': recommendation,
            'reason': reason
        }


class DiagnosticTests:
    """Diagnostic and post-estimation tests for STAR models
    Based on Eitrheim and Teräsvirta (1996)"""

    @staticmethod
    def ljung_box_test(residuals, lags=10):
        """
        Ljung-Box Q test for serial correlation
        H0: No serial correlation up to lag k
        """
        n = len(residuals)
        acf_values = []

        for k in range(1, lags + 1):
            if k < n:
                acf_k = np.corrcoef(residuals[k:], residuals[:-k])[0, 1]
                acf_values.append(acf_k)

        q_stat = n * (n + 2) * sum([(acf_values[k-1]**2) / (n - k) for k in range(1, len(acf_values) + 1)])
        p_value = 1 - stats.chi2.cdf(q_stat, lags)

        # Critical values
        critical_5 = stats.chi2.ppf(0.95, lags)
        critical_1 = stats.chi2.ppf(0.99, lags)

        return {
            'Q_statistic': q_stat,
            'p_value': p_value,
            'lags': lags,
            'acf_values': acf_values,
            'critical_5pct': critical_5,
            'critical_1pct': critical_1,
            'reject_5pct': q_stat > critical_5
        }

    @staticmethod
    def breusch_godfrey_test(residuals, X, lags=4):
        """
        Breusch-Godfrey LM test for serial correlation
        More general than Durbin-Watson, works with lagged dependent variables
        """
        n = len(residuals)

        # Create lagged residuals
        Z = np.column_stack([X[:n-lags]] + [residuals[lags-i:-i if i > 0 else None] for i in range(1, lags + 1)])
        y = residuals[lags:]

        # Auxiliary regression
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        u_hat = y - Z @ beta

        # LM statistic
        r2 = 1 - np.sum(u_hat**2) / np.sum((y - np.mean(y))**2)
        lm_stat = (n - lags) * r2
        p_value = 1 - stats.chi2.cdf(lm_stat, lags)

        return {
            'LM_statistic': lm_stat,
            'p_value': p_value,
            'lags': lags,
            'R2': r2
        }

    @staticmethod
    def arch_test(residuals, lags=5):
        """
        ARCH-LM test for autoregressive conditional heteroskedasticity
        Based on Engle (1982) and McLeod & Li (1983)
        H0: No ARCH effects
        """
        n = len(residuals)
        u2 = residuals**2

        # Create lagged squared residuals
        X = np.column_stack([np.ones(n - lags)] + [u2[lags-i:-i] for i in range(1, lags + 1)])
        y = u2[lags:]

        # Auxiliary regression
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        u_hat = y - X @ beta

        # LM statistic
        r2 = 1 - np.sum(u_hat**2) / np.sum((y - np.mean(y))**2)
        lm_stat = (n - lags) * r2
        p_value = 1 - stats.chi2.cdf(lm_stat, lags)

        # F-version
        f_stat = (r2 / lags) / ((1 - r2) / (n - lags - lags - 1))
        f_p_value = 1 - stats.f.cdf(f_stat, lags, n - 2*lags - 1)

        return {
            'LM_statistic': lm_stat,
            'LM_p_value': p_value,
            'F_statistic': f_stat,
            'F_p_value': f_p_value,
            'lags': lags,
            'R2': r2
        }

    @staticmethod
    def jarque_bera_test(residuals):
        """
        Jarque-Bera test for normality
        Based on Lomnicki-Jarque-Bera
        H0: Residuals are normally distributed
        """
        n = len(residuals)
        mean = np.mean(residuals)
        std = np.std(residuals, ddof=1)

        skewness = np.mean(((residuals - mean) / std)**3)
        kurtosis = np.mean(((residuals - mean) / std)**4)
        excess_kurtosis = kurtosis - 3

        jb_stat = n * (skewness**2 / 6 + excess_kurtosis**2 / 24)
        p_value = 1 - stats.chi2.cdf(jb_stat, 2)

        # Individual tests
        skew_stat = n * skewness**2 / 6
        skew_p = 1 - stats.chi2.cdf(skew_stat, 1)

        kurt_stat = n * excess_kurtosis**2 / 24
        kurt_p = 1 - stats.chi2.cdf(kurt_stat, 1)

        return {
            'JB_statistic': jb_stat,
            'p_value': p_value,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'excess_kurtosis': excess_kurtosis,
            'skewness_stat': skew_stat,
            'skewness_p': skew_p,
            'kurtosis_stat': kurt_stat,
            'kurtosis_p': kurt_p
        }

    @staticmethod
    def shapiro_wilk_test(residuals):
        """Shapiro-Wilk test for normality (better for small samples)"""
        stat, p_value = stats.shapiro(residuals[:5000])  # Limit for computational reasons
        return {'W_statistic': stat, 'p_value': p_value}

    @staticmethod
    def parameter_constancy_test(model, split_ratio=0.5):
        """
        Test for parameter constancy over time
        Based on Lin & Teräsvirta (1994)
        Uses Chow-type test with smooth transition alternative
        """
        n = len(model.residuals)
        split_point = int(n * split_ratio)

        resid1 = model.residuals[:split_point]
        resid2 = model.residuals[split_point:]

        ssr1 = np.sum(resid1**2)
        ssr2 = np.sum(resid2**2)
        ssr_total = np.sum(model.residuals**2)

        k = len(model.params)
        n1 = len(resid1)
        n2 = len(resid2)

        # Chow-type test
        f_stat = ((ssr_total - ssr1 - ssr2) / k) / ((ssr1 + ssr2) / (n - 2 * k))
        p_value = 1 - stats.f.cdf(f_stat, k, n - 2 * k)

        # Variance ratio test
        var1 = ssr1 / (n1 - k)
        var2 = ssr2 / (n2 - k)
        var_ratio = max(var1, var2) / min(var1, var2)
        var_ratio_p = 2 * (1 - stats.f.cdf(var_ratio, max(n1, n2) - k, min(n1, n2) - k))

        return {
            'F_statistic': f_stat,
            'p_value': p_value,
            'n1': n1,
            'n2': n2,
            'SSR1': ssr1,
            'SSR2': ssr2,
            'variance_ratio': var_ratio,
            'variance_ratio_p': var_ratio_p
        }

    @staticmethod
    def parameter_constancy_smooth_test(residuals, time_index=None):
        """
        Smooth parameter constancy test using time as transition
        Tests if parameters vary smoothly over time
        """
        n = len(residuals)
        if time_index is None:
            time_index = np.arange(n) / n  # Normalized time

        # Regress residuals on time polynomials
        X = np.column_stack([
            np.ones(n),
            time_index,
            time_index**2,
            time_index**3
        ])

        beta = np.linalg.lstsq(X, residuals, rcond=None)[0]
        fitted = X @ beta
        u = residuals - fitted

        ssr0 = np.sum(residuals**2)
        ssr1 = np.sum(u**2)

        df = 3  # Time, time^2, time^3
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n - 4))
        p_value = 1 - stats.f.cdf(f_stat, df, n - 4)

        return {
            'F_statistic': f_stat,
            'p_value': p_value,
            'df': df,
            'coefficients': beta[1:]  # Exclude constant
        }

    @staticmethod
    def no_remaining_nonlinearity_test(model):
        """
        Test for remaining nonlinearity after STAR estimation
        Based on Eitrheim & Teräsvirta (1996)
        H0: No remaining nonlinearity in residuals
        """
        residuals = model.residuals
        S = model.S
        n = len(residuals)

        # Regress residuals on additional nonlinear terms
        X = np.column_stack([
            np.ones(n),
            S,
            S**2,
            S**3,
            S**4
        ])

        beta = np.linalg.lstsq(X, residuals, rcond=None)[0]
        fitted = X @ beta
        u = residuals - fitted

        ssr0 = np.sum(residuals**2)
        ssr1 = np.sum(u**2)

        df = 4
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n - 5))
        p_value = 1 - stats.f.cdf(f_stat, df, n - 5)

        return {'F_statistic': f_stat, 'p_value': p_value, 'df': df}

    @staticmethod
    def no_remaining_nonlinearity_general(residuals, S, additional_vars=None):
        """
        General test for remaining nonlinearity
        Can test against different transition variables
        """
        n = len(residuals)

        # Base auxiliary regression
        X = np.column_stack([
            np.ones(n),
            S,
            S**2,
            S**3
        ])

        if additional_vars is not None:
            X = np.column_stack([X, additional_vars])

        beta = np.linalg.lstsq(X, residuals, rcond=None)[0]
        fitted = X @ beta
        u = residuals - fitted

        ssr0 = np.sum(residuals**2)
        ssr1 = np.sum(u**2)

        df = X.shape[1] - 1
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n - X.shape[1]))
        p_value = 1 - stats.f.cdf(f_stat, df, n - X.shape[1])

        return {
            'F_statistic': f_stat,
            'p_value': p_value,
            'df': df,
            'R2': 1 - ssr1/ssr0
        }

    @staticmethod
    def reset_test(residuals, fitted, powers=[2, 3]):
        """
        Ramsey RESET test for functional form misspecification
        """
        n = len(residuals)
        y = residuals + fitted  # Actual y

        X = np.column_stack([np.ones(n), fitted] + [fitted**p for p in powers])

        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        u_new = y - X @ beta

        ssr0 = np.sum(residuals**2)
        ssr1 = np.sum(u_new**2)

        df = len(powers)
        f_stat = ((ssr0 - ssr1) / df) / (ssr1 / (n - 2 - df))
        p_value = 1 - stats.f.cdf(f_stat, df, n - 2 - df)

        return {'F_statistic': f_stat, 'p_value': p_value, 'df': df}

    @staticmethod
    def white_heteroskedasticity_test(residuals, X):
        """
        White's test for heteroskedasticity
        More general than ARCH test
        """
        n = len(residuals)
        u2 = residuals**2

        # Create cross products and squares of X
        k = X.shape[1]
        Z = [np.ones(n)]

        for i in range(k):
            Z.append(X[:, i])
            Z.append(X[:, i]**2)
            for j in range(i+1, k):
                Z.append(X[:, i] * X[:, j])

        Z = np.column_stack(Z)

        # Auxiliary regression
        beta = np.linalg.lstsq(Z, u2, rcond=None)[0]
        fitted = Z @ beta
        u = u2 - fitted

        r2 = 1 - np.sum(u**2) / np.sum((u2 - np.mean(u2))**2)
        lm_stat = n * r2
        df = Z.shape[1] - 1
        p_value = 1 - stats.chi2.cdf(lm_stat, df)

        return {
            'LM_statistic': lm_stat,
            'p_value': p_value,
            'df': df,
            'R2': r2
        }

    @staticmethod
    def cusum_test(residuals, alpha=0.05):
        """
        CUSUM test for structural stability
        """
        n = len(residuals)
        sigma = np.std(residuals, ddof=1)

        # Cumulative sum of recursive residuals
        cusum = np.cumsum(residuals) / (sigma * np.sqrt(n))

        # Critical bounds (approximate)
        k = np.arange(1, n + 1)
        upper_bound = alpha**0.5 + 2 * alpha**0.5 * k / n
        lower_bound = -upper_bound

        # Check for violations
        violations = np.sum((cusum > upper_bound) | (cusum < lower_bound))
        max_deviation = np.max(np.abs(cusum))

        return {
            'CUSUM': cusum,
            'upper_bound': upper_bound,
            'lower_bound': lower_bound,
            'max_deviation': max_deviation,
            'violations': violations,
            'stable': violations == 0
        }

    @staticmethod
    def run_all_diagnostics(residuals, model=None, X=None, S=None, lags=10):
        """
        Run comprehensive diagnostic tests
        Returns summary of all test results
        """
        results = {}

        # Serial correlation
        results['Ljung-Box'] = DiagnosticTests.ljung_box_test(residuals, lags)

        # Heteroskedasticity
        results['ARCH-LM'] = DiagnosticTests.arch_test(residuals, min(lags, 5))

        # Normality
        results['Jarque-Bera'] = DiagnosticTests.jarque_bera_test(residuals)
        results['Shapiro-Wilk'] = DiagnosticTests.shapiro_wilk_test(residuals)

        # Parameter constancy (if model provided)
        if model is not None:
            results['Parameter Constancy'] = DiagnosticTests.parameter_constancy_test(model)
            results['Remaining Nonlinearity'] = DiagnosticTests.no_remaining_nonlinearity_test(model)

        # Smooth parameter constancy
        results['Smooth Constancy'] = DiagnosticTests.parameter_constancy_smooth_test(residuals)

        # White test (if X provided)
        if X is not None:
            results['White Test'] = DiagnosticTests.white_heteroskedasticity_test(residuals, X)

        # CUSUM
        results['CUSUM'] = DiagnosticTests.cusum_test(residuals)

        # Summary
        summary = []
        for test_name, test_result in results.items():
            if 'p_value' in test_result:
                p_val = test_result['p_value']
                status = '✓ Pass' if p_val > 0.05 else '✗ Fail'
                summary.append({
                    'Test': test_name,
                    'Statistic': test_result.get('F_statistic', test_result.get('LM_statistic',
                                test_result.get('Q_statistic', test_result.get('JB_statistic',
                                test_result.get('W_statistic', np.nan))))),
                    'p-value': p_val,
                    'Status (α=0.05)': status
                })

        results['summary'] = pd.DataFrame(summary)

        return results


class ThresholdModels:
    """TAR and MTAR model estimation"""

    @staticmethod
    def estimate_tar(y, p=1, threshold=None):
        """
        Estimate Threshold Autoregressive (TAR) model

        y_t = ρ1 * y_{t-1} + ε_t  if y_{t-1} > c
        y_t = ρ2 * y_{t-1} + ε_t  if y_{t-1} ≤ c
        """
        y = np.asarray(y).flatten()
        n = len(y)

        Y = y[1:]
        Y_lag = y[:-1]

        if threshold is None:
            # Grid search for optimal threshold
            percentiles = np.percentile(Y_lag, np.arange(15, 86, 1))
            best_ssr = np.inf
            best_threshold = np.median(Y_lag)

            for c in percentiles:
                I = (Y_lag > c).astype(float)
                X = np.column_stack([np.ones(len(Y)), Y_lag * I, Y_lag * (1 - I)])
                try:
                    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
                    residuals = Y - X @ beta
                    ssr = np.sum(residuals**2)
                    if ssr < best_ssr:
                        best_ssr = ssr
                        best_threshold = c
                except:
                    continue

            threshold = best_threshold

        # Final estimation
        I = (Y_lag > threshold).astype(float)
        X = np.column_stack([np.ones(len(Y)), Y_lag * I, Y_lag * (1 - I)])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]

        fitted = X @ beta
        residuals = Y - fitted

        # Statistics
        n_obs = len(Y)
        k = 3
        ssr = np.sum(residuals**2)
        sigma2 = ssr / (n_obs - k)

        # Standard errors (simplified)
        try:
            cov_matrix = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(cov_matrix))
        except:
            se = np.array([np.nan, np.nan, np.nan])

        t_stats = beta / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n_obs - k))

        # R-squared
        y_mean = np.mean(Y)
        sst = np.sum((Y - y_mean)**2)
        r2 = 1 - ssr / sst

        # Regime proportions
        regime1_prop = np.mean(I)
        regime2_prop = 1 - regime1_prop

        return {
            'threshold': threshold,
            'const': beta[0],
            'rho1': beta[1],  # Coefficient above threshold
            'rho2': beta[2],  # Coefficient below threshold
            'se': se,
            't_stats': t_stats,
            'p_values': p_values,
            'ssr': ssr,
            'sigma2': sigma2,
            'r2': r2,
            'fitted': fitted,
            'residuals': residuals,
            'regime1_prop': regime1_prop,
            'regime2_prop': regime2_prop,
            'n_obs': n_obs,
            'indicator': I
        }

    @staticmethod
    def estimate_mtar(y, p=1, threshold=None):
        """
        Estimate Momentum Threshold Autoregressive (MTAR) model

        Δy_t = ρ1 * y_{t-1} + ε_t  if Δy_{t-1} > c
        Δy_t = ρ2 * y_{t-1} + ε_t  if Δy_{t-1} ≤ c
        """
        y = np.asarray(y).flatten()
        n = len(y)

        # First differences
        delta_y = np.diff(y)
        Y = delta_y[1:]
        Y_lag = y[1:-1]
        delta_y_lag = delta_y[:-1]

        if threshold is None:
            # Grid search for optimal threshold
            percentiles = np.percentile(delta_y_lag, np.arange(15, 86, 1))
            best_ssr = np.inf
            best_threshold = 0

            for c in percentiles:
                I = (delta_y_lag > c).astype(float)
                X = np.column_stack([Y_lag * I, Y_lag * (1 - I)])
                try:
                    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
                    residuals = Y - X @ beta
                    ssr = np.sum(residuals**2)
                    if ssr < best_ssr:
                        best_ssr = ssr
                        best_threshold = c
                except:
                    continue

            threshold = best_threshold

        # Final estimation
        I = (delta_y_lag > threshold).astype(float)
        X = np.column_stack([Y_lag * I, Y_lag * (1 - I)])
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]

        fitted = X @ beta
        residuals = Y - fitted

        # Statistics
        n_obs = len(Y)
        k = 2
        ssr = np.sum(residuals**2)
        sigma2 = ssr / (n_obs - k)

        try:
            cov_matrix = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(cov_matrix))
        except:
            se = np.array([np.nan, np.nan])

        t_stats = beta / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n_obs - k))

        # F-test for asymmetry (ρ1 = ρ2)
        # Under H0: ρ1 = ρ2
        X_restricted = Y_lag.reshape(-1, 1)
        beta_r = np.linalg.lstsq(X_restricted, Y, rcond=None)[0]
        ssr_r = np.sum((Y - X_restricted @ beta_r)**2)

        f_stat = ((ssr_r - ssr) / 1) / (ssr / (n_obs - k))
        f_p_value = 1 - stats.f.cdf(f_stat, 1, n_obs - k)

        # R-squared
        y_mean = np.mean(Y)
        sst = np.sum((Y - y_mean)**2)
        r2 = 1 - ssr / sst

        return {
            'threshold': threshold,
            'rho1': beta[0],  # Coefficient when Δy_{t-1} > c
            'rho2': beta[1],  # Coefficient when Δy_{t-1} ≤ c
            'se': se,
            't_stats': t_stats,
            'p_values': p_values,
            'ssr': ssr,
            'sigma2': sigma2,
            'r2': r2,
            'fitted': fitted,
            'residuals': residuals,
            'F_asymmetry': f_stat,
            'F_asymmetry_pvalue': f_p_value,
            'n_obs': n_obs,
            'indicator': I,
            'delta_y_lag': delta_y_lag
        }


def generate_star_data(n=500, model_type='LSTAR', phi1=0.5, phi2=-0.3, gamma=5, c=0, sigma=0.5, seed=42):
    """Generate simulated STAR data"""
    np.random.seed(seed)
    y = np.zeros(n)
    e = np.random.normal(0, sigma, n)

    for t in range(1, n):
        s = y[t-1]

        if model_type.upper() == 'LSTAR':
            G = TransitionFunctions.logistic(s, gamma, c)
        elif model_type.upper() == 'ESTAR':
            G = TransitionFunctions.exponential(s, gamma, c)
        else:
            G = TransitionFunctions.logistic(s, gamma, c)

        y[t] = phi1 * y[t-1] * (1 - G) + phi2 * y[t-1] * G + e[t]

    return y


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Header
    st.markdown('<h1 class="golden-title">SMOOTH TRANSITION MODELS</h1>', unsafe_allow_html=True)
    st.markdown('<p class="golden-subtitle">A Comprehensive Guide to STAR • ESTAR • LSTAR • MTAR • TAR</p>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem; border-bottom: 2px solid rgba(212, 175, 55, 0.3); margin-bottom: 1rem;">
            <span style="font-family: 'Cinzel', serif; color: #8b6914; font-size: 1.5rem;">⚜️ NAVIGATION ⚜️</span>
        </div>
        """, unsafe_allow_html=True)

        page = st.selectbox(
            "📍 Select Section",
            [
                "🏠 Introduction",
                "📚 Theoretical Framework",
                "🔬 Pre-Tests (Linearity)",
                "⚙️ Model Estimation",
                "🧪 Post-Tests (Diagnostics)",
                "📈 Panel STR (PSTR)",
                "🔗 Vector STAR (STVAR)",
                "💼 Applications",
                "📊 Data Analysis",
                "🎮 Interactive Simulation",
                "📖 References"
            ]
        )

    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # INTRODUCTION PAGE
    # ══════════════════════════════════════════════════════════════════════════

    if page == "🏠 Introduction":
        show_introduction()

    elif page == "📚 Theoretical Framework":
        show_theory()

    elif page == "🔬 Pre-Tests (Linearity)":
        show_pretests()

    elif page == "⚙️ Model Estimation":
        show_estimation()

    elif page == "🧪 Post-Tests (Diagnostics)":
        show_posttests()

    elif page == "📈 Panel STR (PSTR)":
        show_pstr()

    elif page == "🔗 Vector STAR (STVAR)":
        show_stvar()

    elif page == "💼 Applications":
        show_applications()

    elif page == "📊 Data Analysis":
        show_data_analysis()

    elif page == "🎮 Interactive Simulation":
        show_simulation()

    elif page == "📖 References":
        show_references()


def show_introduction():
    """Display introduction page"""
    st.markdown('<h2 class="section-header">Welcome to Smooth Transition Models</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong style="color: #8b6914;">Smooth Transition Autoregressive (STAR)</strong> models are a powerful class 
            of nonlinear time series models that allow for <em>smooth transitions</em> between different dynamic regimes. 
            Unlike threshold models which assume abrupt regime changes, STAR models provide a flexible framework 
            where the transition between regimes occurs gradually.
            </p>
            <br>
            <p class="golden-text">
            These models were developed in the late 1980s by researchers including <strong>Teräsvirta</strong>, 
            <strong>Luukkonen</strong>, and <strong>Saikkonen</strong>, and have since become essential tools 
            in empirical economics and finance for modeling:
            </p>
            <ul class="golden-text">
                <li>Business cycle asymmetries</li>
                <li>Exchange rate dynamics</li>
                <li>Interest rate behavior</li>
                <li>Asset price movements</li>
                <li>Macroeconomic relationships</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="golden-box-highlight">
            <p class="golden-label">MODELS COVERED</p>
            <hr style="border-color: rgba(212, 175, 55, 0.3);">
            <p style="color: #8b6914; font-size: 1.1rem; margin: 0.5rem 0;">
                ◈ <strong>STAR</strong> - Smooth Transition AR<br>
                ◈ <strong>LSTAR</strong> - Logistic STAR<br>
                ◈ <strong>ESTAR</strong> - Exponential STAR<br>
                ◈ <strong>TAR</strong> - Threshold AR<br>
                ◈ <strong>MTAR</strong> - Momentum TAR
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Model comparison visualization
    st.markdown('<h3 class="subsection-header">Transition Function Comparison</h3>', unsafe_allow_html=True)

    # Generate transition functions
    s = np.linspace(-3, 3, 200)
    gamma_values = [1, 3, 10]
    c = 0

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['<b>Logistic (LSTAR)</b>', '<b>Exponential (ESTAR)</b>']
    )

    colors = ['#8b6914', '#a67c00', '#c5a028']

    for i, gamma in enumerate(gamma_values):
        # LSTAR
        G_lstar = TransitionFunctions.logistic(s, gamma, c)
        fig.add_trace(
            go.Scatter(x=s, y=G_lstar, mode='lines', name=f'γ = {gamma}',
                      line=dict(color=colors[i], width=2.5)),
            row=1, col=1
        )

        # ESTAR
        G_estar = TransitionFunctions.exponential(s, gamma, c)
        fig.add_trace(
            go.Scatter(x=s, y=G_estar, mode='lines', name=f'γ = {gamma}',
                      line=dict(color=colors[i], width=2.5), showlegend=False),
            row=1, col=2
        )

    fig.update_layout(
        height=450,
        showlegend=True,
        legend=dict(orientation='h', y=-0.15, x=0.5, xanchor='center')
    )
    fig = apply_golden_layout(fig)
    fig.update_xaxes(title_text='Transition Variable (s)', row=1, col=1)
    fig.update_xaxes(title_text='Transition Variable (s)', row=1, col=2)
    fig.update_yaxes(title_text='G(s; γ, c)', row=1, col=1)
    fig.update_yaxes(title_text='G(s; γ, c)', row=1, col=2)

    st.plotly_chart(fig, use_container_width=True)

    # Key differences
    st.markdown('<h3 class="subsection-header">Key Characteristics</h3>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">LSTAR</p>
            <hr style="border-color: rgba(212, 175, 55, 0.3); margin: 0.5rem 0;">
            <p style="color: #3d3425; font-size: 0.95rem; text-align: left;">
                ✦ <strong>S-shaped</strong> transition<br>
                ✦ <strong>Asymmetric</strong> dynamics<br>
                ✦ Different behavior above/below threshold<br>
                ✦ Suitable for business cycles
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">ESTAR</p>
            <hr style="border-color: rgba(212, 175, 55, 0.3); margin: 0.5rem 0;">
            <p style="color: #3d3425; font-size: 0.95rem; text-align: left;">
                ✦ <strong>U-shaped</strong> transition<br>
                ✦ <strong>Symmetric</strong> dynamics<br>
                ✦ Same behavior for large deviations<br>
                ✦ Suitable for exchange rates
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">TAR/MTAR</p>
            <hr style="border-color: rgba(212, 175, 55, 0.3); margin: 0.5rem 0;">
            <p style="color: #3d3425; font-size: 0.95rem; text-align: left;">
                ✦ <strong>Abrupt</strong> regime switch<br>
                ✦ <strong>Piecewise</strong> linear<br>
                ✦ TAR: Level-based switching<br>
                ✦ MTAR: Momentum-based switching
            </p>
        </div>
        """, unsafe_allow_html=True)


def show_theory():
    """Display theoretical framework"""
    st.markdown('<h2 class="section-header">Theoretical Framework</h2>', unsafe_allow_html=True)

    # STAR Model Section
    st.markdown('<h3 class="subsection-header">1. General STAR Model Specification</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">STAR Model</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_t = \phi_{10} + \sum_{j=1}^{p} \phi_{1j} y_{t-j} + 
    \left( \phi_{20} + \sum_{j=1}^{p} \phi_{2j} y_{t-j} \right) G(s_t; \gamma, c) + \varepsilon_t
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Where:
        </p>
        <ul class="golden-text">
            <li><strong>y<sub>t</sub></strong> : Dependent variable at time t</li>
            <li><strong>p</strong> : Autoregressive order</li>
            <li><strong>φ<sub>1j</sub></strong> : Parameters of the first (linear) regime</li>
            <li><strong>φ<sub>2j</sub></strong> : Parameters of the second (nonlinear) regime</li>
            <li><strong>G(·)</strong> : Transition function bounded between 0 and 1</li>
            <li><strong>s<sub>t</sub></strong> : Transition variable (often s<sub>t</sub> = y<sub>t-d</sub>)</li>
            <li><strong>γ</strong> : Smoothness (slope) parameter</li>
            <li><strong>c</strong> : Location (threshold) parameter</li>
            <li><strong>ε<sub>t</sub></strong> : Error term ~ iid(0, σ²)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # LSTAR Section
    st.markdown('<h3 class="subsection-header">2. Logistic STAR (LSTAR) Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">LSTAR Transition Function</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    G(s_t; \gamma, c) = \frac{1}{1 + \exp\left(-\gamma(s_t - c)\right)}, \quad \gamma > 0
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Properties</p>
            <p class="golden-text">
            ✦ <strong>Monotonic S-shape</strong>: Increases from 0 to 1<br>
            ✦ <strong>G(c) = 0.5</strong>: Midpoint at threshold<br>
            ✦ <strong>Asymmetric dynamics</strong>: Different behavior above and below c<br>
            ✦ <strong>As γ → ∞</strong>: Approaches TAR (step function)<br>
            ✦ <strong>As γ → 0</strong>: Approaches linear AR
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Interactive LSTAR plot
        gamma_lstar = st.slider("γ (smoothness)", 0.5, 20.0, 5.0, 0.5, key='gamma_lstar_theory')
        c_lstar = st.slider("c (threshold)", -2.0, 2.0, 0.0, 0.1, key='c_lstar_theory')

        s = np.linspace(-4, 4, 300)
        G = TransitionFunctions.logistic(s, gamma_lstar, c_lstar)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s, y=G, mode='lines',
                                line=dict(color='#8b6914', width=3),
                                fill='tozeroy', fillcolor='rgba(212, 175, 55, 0.2)'))
        fig.add_vline(x=c_lstar, line_dash="dash", line_color="#a67c00", annotation_text="c")
        fig.add_hline(y=0.5, line_dash="dot", line_color="#c5a028", annotation_text="0.5")
        fig.update_layout(title='LSTAR Transition Function', height=350,
                         xaxis_title='s<sub>t</sub>', yaxis_title='G(s<sub>t</sub>; γ, c)')
        fig = apply_golden_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

    # ESTAR Section
    st.markdown('<h3 class="subsection-header">3. Exponential STAR (ESTAR) Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">ESTAR Transition Function</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    G(s_t; \gamma, c) = 1 - \exp\left(-\gamma(s_t - c)^2\right), \quad \gamma > 0
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Properties</p>
            <p class="golden-text">
            ✦ <strong>U-shaped (symmetric)</strong>: Minimum at c<br>
            ✦ <strong>G(c) = 0</strong>: Transition value at threshold is zero<br>
            ✦ <strong>Symmetric dynamics</strong>: Same behavior for large |s-c|<br>
            ✦ <strong>As γ → ∞</strong>: Approaches double-threshold TAR<br>
            ✦ <strong>As γ → 0</strong>: Approaches linear AR
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        gamma_estar = st.slider("γ (smoothness)", 0.5, 20.0, 3.0, 0.5, key='gamma_estar_theory')
        c_estar = st.slider("c (threshold)", -2.0, 2.0, 0.0, 0.1, key='c_estar_theory')

        s = np.linspace(-4, 4, 300)
        G = TransitionFunctions.exponential(s, gamma_estar, c_estar)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s, y=G, mode='lines',
                                line=dict(color='#8b6914', width=3),
                                fill='tozeroy', fillcolor='rgba(212, 175, 55, 0.2)'))
        fig.add_vline(x=c_estar, line_dash="dash", line_color="#a67c00", annotation_text="c")
        fig.update_layout(title='ESTAR Transition Function', height=350,
                         xaxis_title='s<sub>t</sub>', yaxis_title='G(s<sub>t</sub>; γ, c)')
        fig = apply_golden_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

    # TAR Section
    st.markdown('<h3 class="subsection-header">4. Threshold AR (TAR) Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">TAR Model Specification</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_t = \begin{cases}
    \phi_{10} + \phi_{11} y_{t-1} + \cdots + \phi_{1p} y_{t-p} + \varepsilon_t & \text{if } s_t > c \\
    \phi_{20} + \phi_{21} y_{t-1} + \cdots + \phi_{2p} y_{t-p} + \varepsilon_t & \text{if } s_t \leq c
    \end{cases}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        The <strong>TAR model</strong> uses an indicator function I(s<sub>t</sub> > c) that equals 1 when the transition 
        variable exceeds the threshold c, and 0 otherwise. This creates <strong>abrupt regime switching</strong> 
        (no smooth transition).
        </p>
        <p class="golden-text">
        <strong>Key Applications:</strong><br>
        ✦ Interest rate dynamics (different behavior in high vs. low rate regimes)<br>
        ✦ Stock market regimes (bull vs. bear markets)<br>
        ✦ Asymmetric adjustment in prices
        </p>
    </div>
    """, unsafe_allow_html=True)

    # MTAR Section
    st.markdown('<h3 class="subsection-header">5. Momentum TAR (MTAR) Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">MTAR Model Specification</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \Delta y_t = I_t \rho_1 y_{t-1} + (1 - I_t) \rho_2 y_{t-1} + \sum_{i=1}^{k} \beta_i \Delta y_{t-i} + \varepsilon_t
    """)

    st.latex(r"""
    I_t = \begin{cases}
    1 & \text{if } \Delta y_{t-1} \geq \tau \\
    0 & \text{if } \Delta y_{t-1} < \tau
    \end{cases}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        The <strong>MTAR model</strong> (Enders and Granger, 1998; Enders and Siklos, 2001) uses the 
        <em>change</em> in the variable (Δy<sub>t-1</sub>) as the switching variable rather than its level.
        </p>
        <p class="golden-text">
        <strong>Key Feature:</strong> Captures "momentum" in adjustment - different speeds of adjustment 
        depending on whether the series is increasing or decreasing.
        </p>
        <p class="golden-text">
        <strong>Applications:</strong><br>
        ✦ Testing for asymmetric cointegration<br>
        ✦ Detecting speculative bubbles<br>
        ✦ Price transmission analysis<br>
        ✦ Interest rate dynamics
        </p>
    </div>
    """, unsafe_allow_html=True)

    # LSTR2 Section
    st.markdown('<h3 class="subsection-header">6. Second-Order Logistic STAR (LSTR2) Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">LSTR2 Transition Function (Kavkler et al., 2008)</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    G_2(\gamma, c_1, c_2; s_t) = \frac{1}{1 + \exp\left(-\gamma(s_t - c_1)(s_t - c_2)\right)}
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Properties</p>
            <p class="golden-text">
            ✦ <strong>Nonmonotonic</strong>: Allows for reswitching between regimes<br>
            ✦ <strong>Symmetric</strong> about the point (c₁ + c₂)/2<br>
            ✦ <strong>lim G₂ = 1</strong> as s<sub>t</sub> → ±∞<br>
            ✦ Minimum value between 0 and 0.5<br>
            ✦ When c₁ = c₂, reduces to LSTAR<br>
            ✦ <strong>Slower reswitching</strong> compared to ESTAR when |c₁ - c₂| is large
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong>When to Use LSTR2:</strong><br>
            The LSTR2 model is especially useful when <em>reswitching</em> is expected - situations where 
            the system switches from one regime to another and then back again. Unlike ESTAR, the gap between 
            c₁ and c₂ controls the width of the transition region.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Interactive LSTR2 plot
        gamma_lstr2 = st.slider("γ (smoothness)", 0.5, 10.0, 2.0, 0.5, key='gamma_lstr2_theory')
        c1_lstr2 = st.slider("c₁ (first threshold)", -3.0, 0.0, -1.0, 0.1, key='c1_lstr2_theory')
        c2_lstr2 = st.slider("c₂ (second threshold)", 0.0, 3.0, 1.0, 0.1, key='c2_lstr2_theory')

        s = np.linspace(-4, 4, 300)
        G_lstr2 = TransitionFunctions.logistic_second_order(s, gamma_lstr2, c1_lstr2, c2_lstr2)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s, y=G_lstr2, mode='lines',
                                line=dict(color='#8b6914', width=3),
                                fill='tozeroy', fillcolor='rgba(212, 175, 55, 0.2)'))
        fig.add_vline(x=c1_lstr2, line_dash="dash", line_color="#a67c00", annotation_text="c₁")
        fig.add_vline(x=c2_lstr2, line_dash="dash", line_color="#a67c00", annotation_text="c₂")
        fig.add_vline(x=(c1_lstr2 + c2_lstr2)/2, line_dash="dot", line_color="#c5a028",
                     annotation_text="midpoint")
        fig.update_layout(title='LSTR2 Transition Function', height=400,
                         xaxis_title='s<sub>t</sub>', yaxis_title='G₂(s<sub>t</sub>; γ, c₁, c₂)')
        fig = apply_golden_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

    # Comparison table
    st.markdown('<h3 class="subsection-header">7. Model Comparison Summary</h3>', unsafe_allow_html=True)

    comparison_data = {
        'Model': ['LSTAR (LSTR1)', 'ESTAR', 'LSTR2', 'TAR', 'MTAR'],
        'Transition Type': ['Monotonic', 'Symmetric U-shape', 'Symmetric (two thresholds)',
                          'Discrete/Abrupt', 'Discrete (momentum)'],
        'Parameters': ['γ, c', 'γ, c', 'γ, c₁, c₂', 'c', 'τ'],
        'Asymmetric': ['Yes', 'No', 'Yes (middle regime)', 'Yes', 'Yes'],
        'Reswitching': ['No', 'Yes', 'Yes (controlled)', 'No', 'No'],
        'Best For': ['Asymmetric dynamics', 'Symmetric mean reversion', 'Two-threshold regime changes',
                   'Sharp regime shifts', 'Momentum-based adjustment']
    }

    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)


def show_pretests():
    """Display pre-estimation tests"""
    st.markdown('<h2 class="section-header">Pre-Tests: Linearity & Model Selection</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        Before estimating a STAR model, we must test whether <strong>nonlinearity</strong> is present in the data. 
        If linearity is rejected, we proceed to determine which type of STAR model (LSTAR or ESTAR) is most appropriate.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # LM Test Theory
    st.markdown('<h3 class="subsection-header">1. Luukkonen-Saikkonen-Teräsvirta (LST) Linearity Test</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">The Testing Problem</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>The Problem:</strong> Under the null hypothesis of linearity (γ = 0), the STAR model reduces to a linear AR model, 
        but the parameters φ<sub>2</sub> and c become unidentified. This is the classic "Davies problem."
        </p>
        <p class="golden-text">
        <strong>The Solution:</strong> Luukkonen, Saikkonen, and Teräsvirta (1988) proposed using a Taylor series 
        expansion of the transition function around γ = 0, yielding an auxiliary regression:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_t = \beta_0 + \boldsymbol{\beta}_1' \mathbf{x}_t + \boldsymbol{\beta}_2' \mathbf{x}_t s_t + 
    \boldsymbol{\beta}_3' \mathbf{x}_t s_t^2 + \boldsymbol{\beta}_4' \mathbf{x}_t s_t^3 + \eta_t
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Where <strong>x<sub>t</sub></strong> = (y<sub>t-1</sub>, ..., y<sub>t-p</sub>)' and 
        <strong>s<sub>t</sub></strong> = y<sub>t-d</sub> (transition variable).
        </p>
        <p class="golden-text">
        <strong>Hypothesis Test:</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    H_0: \boldsymbol{\beta}_2 = \boldsymbol{\beta}_3 = \boldsymbol{\beta}_4 = \mathbf{0} \quad \text{(Linear AR)}
    """)
    st.latex(r"""
    H_1: \text{At least one } \boldsymbol{\beta}_j \neq \mathbf{0} \quad \text{(STAR nonlinearity)}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>Test Statistics:</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.latex(r"""
        LM = T \cdot \frac{SSR_0 - SSR_1}{SSR_0} \sim \chi^2(3p)
        """)

    with col2:
        st.latex(r"""
        F = \frac{(SSR_0 - SSR_1)/3p}{SSR_1/(T - 4p - 1)} \sim F(3p, T-4p-1)
        """)

    # Model Selection Test
    st.markdown('<h3 class="subsection-header">2. Teräsvirta (1994) Model Selection Test</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        If linearity is rejected, we need to choose between LSTAR and ESTAR. Teräsvirta (1994) proposed 
        a <strong>sequence of nested F-tests</strong>:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \begin{aligned}
    H_{04}&: \boldsymbol{\beta}_4 = \mathbf{0} \\
    H_{03}&: \boldsymbol{\beta}_3 = \mathbf{0} \,|\, \boldsymbol{\beta}_4 = \mathbf{0} \\
    H_{02}&: \boldsymbol{\beta}_2 = \mathbf{0} \,|\, \boldsymbol{\beta}_3 = \boldsymbol{\beta}_4 = \mathbf{0}
    \end{aligned}
    """)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-label">DECISION RULE</p>
        <p class="golden-text">
        ✦ If H<sub>03</sub> is rejected most strongly → <strong>LSTAR</strong><br>
        ✦ If H<sub>04</sub> or H<sub>02</sub> is rejected most strongly → <strong>ESTAR</strong><br>
        ✦ The rationale: β<sub>3</sub> terms relate to odd powers (asymmetric = LSTAR), 
        while β<sub>2</sub> and β<sub>4</sub> relate to even powers (symmetric = ESTAR)
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Delay Parameter Selection
    st.markdown('<h3 class="subsection-header">3. Delay Parameter (d) Selection</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        The transition variable s<sub>t</sub> = y<sub>t-d</sub> depends on the <strong>delay parameter d</strong>. 
        The optimal d is selected as the one that yields the <strong>smallest p-value</strong> in the linearity test:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    d^* = \arg\min_{d \in \{1, 2, ..., d_{\max}\}} \, p\text{-value}_{LM}(d)
    """)

    # Interactive Test Section
    st.markdown('<h3 class="subsection-header">4. Interactive Testing</h3>', unsafe_allow_html=True)

    with st.expander("🔬 Run Linearity Tests on Simulated Data", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            sim_model = st.selectbox("True Model Type", ['Linear', 'LSTAR', 'ESTAR'], key='sim_model_pretest')
            n_obs = st.number_input("Sample Size", 100, 2000, 500, 50, key='n_obs_pretest')

        with col2:
            ar_order = st.number_input("AR Order (p)", 1, 6, 1, key='ar_order_pretest')
            d_max = st.number_input("Max Delay (d_max)", 1, 10, 4, key='d_max_pretest')

        with col3:
            gamma_sim = st.slider("γ (if nonlinear)", 1.0, 20.0, 5.0, key='gamma_sim_pretest')
            c_sim = st.slider("c (if nonlinear)", -1.0, 1.0, 0.0, key='c_sim_pretest')

        if st.button("🚀 Run Linearity Tests", key='run_pretest'):
            with st.spinner("Generating data and running tests..."):
                # Generate data
                if sim_model == 'Linear':
                    np.random.seed(42)
                    y = np.zeros(n_obs)
                    e = np.random.normal(0, 0.5, n_obs)
                    for t in range(1, n_obs):
                        y[t] = 0.5 * y[t-1] + e[t]
                else:
                    y = generate_star_data(n_obs, sim_model, phi1=0.6, phi2=-0.4,
                                          gamma=gamma_sim, c=c_sim, sigma=0.5)

                # Run tests
                st.markdown('<p class="golden-label">Delay Parameter Selection</p>', unsafe_allow_html=True)
                delay_df, optimal_d = LinearityTests.delay_parameter_selection(y, ar_order, d_max)

                # Delay selection plot
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=delay_df['d'].astype(str),
                    y=-np.log10(delay_df['p_value'] + 1e-10),
                    marker_color=['#8b6914' if d == optimal_d else '#a67c00' for d in delay_df['d']],
                    text=[f"p={p:.4f}" for p in delay_df['p_value']],
                    textposition='outside'
                ))
                fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#c5a028",
                            annotation_text="α = 0.05")
                fig.update_layout(title=f'Linearity Test by Delay Parameter (Optimal d = {optimal_d})',
                                xaxis_title='Delay (d)', yaxis_title='-log₁₀(p-value)',
                                height=400)
                fig = apply_golden_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

                # Main linearity test
                lm_result = LinearityTests.lm_test(y, ar_order, optimal_d)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{lm_result['LM_statistic']:.4f}</p>
                        <p class="metric-label">LM Statistic</p>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{lm_result['LM_p_value']:.4f}</p>
                        <p class="metric-label">p-value (LM)</p>
                    </div>
                    """, unsafe_allow_html=True)

                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{lm_result['F_statistic']:.4f}</p>
                        <p class="metric-label">F Statistic</p>
                    </div>
                    """, unsafe_allow_html=True)

                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{lm_result['F_p_value']:.4f}</p>
                        <p class="metric-label">p-value (F)</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Model selection test
                if lm_result['LM_p_value'] < 0.05:
                    st.success("✅ Linearity rejected! Proceeding to model selection...")

                    selection = LinearityTests.model_selection_test(y, ar_order, optimal_d)

                    st.markdown('<p class="golden-label">Model Selection Tests</p>', unsafe_allow_html=True)

                    test_df = pd.DataFrame({
                        'Test': ['H04 (β₄ = 0)', 'H03 (β₃ = 0)', 'H02 (β₂ = 0)'],
                        'F-statistic': [selection['F4'], selection['F3'], selection['F2']],
                        'p-value': [selection['p4'], selection['p3'], selection['p2']],
                        'Reject at 5%': ['Yes' if p < 0.05 else 'No'
                                        for p in [selection['p4'], selection['p3'], selection['p2']]]
                    })

                    st.dataframe(test_df.style.format({'F-statistic': '{:.4f}', 'p-value': '{:.4f}'}))

                    st.markdown(f"""
                    <div class="golden-box-highlight">
                        <p class="golden-label">RECOMMENDATION</p>
                        <p style="color: #8b6914; font-size: 1.5rem; text-align: center;">
                            {selection['recommendation']}
                        </p>
                        <p class="golden-text" style="text-align: center;">
                            {selection['reason']}
                        </p>
                        <p class="golden-text" style="text-align: center;">
                            <em>Strongest rejection: {selection['strongest_rejection']}</em>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Additional test: LSTR2 vs ESTAR if ESTAR recommended
                    if selection['recommendation'] == 'ESTAR':
                        st.markdown('<p class="golden-label">Additional Test: LSTR2 vs ESTAR</p>', unsafe_allow_html=True)
                        lstr2_test = LinearityTests.lstr2_vs_estar_test(y, ar_order, optimal_d)

                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"""
                            <div class="golden-box">
                                <p class="golden-text">
                                <strong>F (even powers):</strong> {lstr2_test['F_even']:.4f} (p = {lstr2_test['p_even']:.4f})<br>
                                <strong>F (odd powers):</strong> {lstr2_test['F_odd']:.4f} (p = {lstr2_test['p_odd']:.4f})
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"""
                            <div class="golden-box">
                                <p class="golden-text">
                                <strong>Refined Recommendation:</strong> {lstr2_test['recommendation']}<br>
                                <em>{lstr2_test['reason']}</em>
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("ℹ️ Cannot reject linearity. Consider using a linear AR model.")

    # Additional Section: Transition Variable Selection
    st.markdown('<h3 class="subsection-header">5. Transition Variable Selection</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        When multiple candidate transition variables are available, select the one with the 
        <strong>strongest rejection of linearity</strong> (lowest p-value). This heuristic is justified 
        because the test is most powerful when the alternative hypothesis is correctly specified.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔍 Test Multiple Transition Variables", expanded=False):
        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            This tool tests linearity against different candidate transition variables and ranks them 
            by the strength of rejection.
            </p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            n_trans = st.number_input("Sample Size", 200, 2000, 500, 50, key='n_trans_var')
            true_d = st.selectbox("True Delay Parameter", [1, 2, 3, 4], key='true_d_trans')
        with col2:
            p_trans = st.number_input("AR Order", 1, 4, 1, key='p_trans_var')
            d_max_trans = st.number_input("Max Delay to Test", 2, 8, 5, key='d_max_trans')

        if st.button("🔬 Test All Transition Variables", key='run_trans_test'):
            with st.spinner("Testing transition variables..."):
                # Generate data with known delay
                y_trans = generate_star_data(n_trans, 'LSTAR', phi1=0.6, phi2=-0.4, gamma=5, c=0)

                # Test all candidates
                trans_df, optimal_var = LinearityTests.transition_variable_selection(
                    y_trans, p=p_trans, d_max=d_max_trans
                )

                st.markdown('<p class="golden-label">Transition Variable Comparison</p>', unsafe_allow_html=True)

                # Highlight optimal
                def highlight_optimal(row):
                    if row['p_value'] == trans_df['p_value'].min():
                        return ['background-color: rgba(212, 175, 55, 0.3)'] * len(row)
                    return [''] * len(row)

                st.dataframe(
                    trans_df.style.apply(highlight_optimal, axis=1).format({
                        'F_stat': '{:.4f}',
                        'p_value': '{:.6f}'
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(f"""
                <div class="golden-box-highlight">
                    <p class="golden-label">OPTIMAL TRANSITION VARIABLE</p>
                    <p style="color: #8b6914; font-size: 1.3rem; text-align: center;">
                        {optimal_var['variable']} (p-value = {optimal_var['p_value']:.6f})
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # Robust LM Test Section
    st.markdown('<h3 class="subsection-header">6. Robust Linearity Test</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        The <strong>robust LM test</strong> uses heteroskedasticity-consistent standard errors, 
        making it valid even when the residuals exhibit conditional heteroskedasticity. This is 
        important because STAR models often exhibit regime-dependent volatility.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🛡️ Run Robust LM Test", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            n_robust = st.number_input("Sample Size", 200, 2000, 500, 50, key='n_robust')
            model_robust = st.selectbox("True Model", ['Linear', 'LSTAR', 'ESTAR'], key='model_robust')
        with col2:
            p_robust = st.number_input("AR Order", 1, 4, 1, key='p_robust')
            d_robust = st.number_input("Delay", 1, 4, 1, key='d_robust')

        if st.button("🔬 Run Robust LM Test", key='run_robust'):
            with st.spinner("Running robust test..."):
                if model_robust == 'Linear':
                    np.random.seed(42)
                    y_robust = np.zeros(n_robust)
                    e = np.random.normal(0, 0.5, n_robust)
                    for t in range(1, n_robust):
                        y_robust[t] = 0.5 * y_robust[t-1] + e[t]
                else:
                    y_robust = generate_star_data(n_robust, model_robust)

                # Standard and Robust tests
                standard = LinearityTests.lm_test(y_robust, p_robust, d_robust)
                robust = LinearityTests.lm_test_robust(y_robust, p_robust, d_robust)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class="golden-box">
                        <p class="golden-label">Standard LM Test</p>
                        <p class="golden-text">
                        <strong>LM Statistic:</strong> {standard['LM_statistic']:.4f}<br>
                        <strong>p-value:</strong> {standard['LM_p_value']:.4f}<br>
                        <strong>F Statistic:</strong> {standard['F_statistic']:.4f}<br>
                        <strong>p-value (F):</strong> {standard['F_p_value']:.4f}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown(f"""
                    <div class="golden-box">
                        <p class="golden-label">Robust LM Test (HC)</p>
                        <p class="golden-text">
                        <strong>Robust LM:</strong> {robust['Robust_LM']:.4f}<br>
                        <strong>p-value:</strong> {robust['p_value']:.4f}<br>
                        <strong>df:</strong> {robust['df']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                # Decision
                reject_standard = standard['LM_p_value'] < 0.05
                reject_robust = robust['p_value'] < 0.05 if not np.isnan(robust['p_value']) else False

                st.markdown(f"""
                <div class="golden-box-highlight">
                    <p class="golden-text" style="text-align: center;">
                    <strong>Standard Test:</strong> {'Reject H₀ (Nonlinear)' if reject_standard else 'Cannot reject H₀ (Linear)'}<br>
                    <strong>Robust Test:</strong> {'Reject H₀ (Nonlinear)' if reject_robust else 'Cannot reject H₀ (Linear)'}
                    </p>
                </div>
                """, unsafe_allow_html=True)


def show_estimation():
    """Display model estimation section"""
    st.markdown('<h2 class="section-header">Model Estimation</h2>', unsafe_allow_html=True)

    tabs = st.tabs(["📈 STAR Estimation", "📊 TAR Estimation", "📉 MTAR Estimation"])

    # STAR Estimation Tab
    with tabs[0]:
        st.markdown('<h3 class="subsection-header">STAR Model Estimation (NLS)</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            STAR models are estimated using <strong>Nonlinear Least Squares (NLS)</strong>. The optimization 
            minimizes the sum of squared residuals:
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.latex(r"""
        \hat{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}} \sum_{t=1}^{T} \left( y_t - 
        \phi_{10} - \sum_{j=1}^{p} \phi_{1j} y_{t-j} - 
        \left( \phi_{20} + \sum_{j=1}^{p} \phi_{2j} y_{t-j} \right) G(s_t; \gamma, c) \right)^2
        """)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Estimation Procedure</p>
            <p class="golden-text">
            <strong>Step 1:</strong> Specify AR order (p) and delay parameter (d)<br>
            <strong>Step 2:</strong> Choose starting values (grid search for γ and c)<br>
            <strong>Step 3:</strong> Optimize using gradient-based methods (L-BFGS-B, BFGS)<br>
            <strong>Step 4:</strong> Evaluate convergence and model fit
            </p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("⚙️ Estimate STAR Model", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                star_type = st.selectbox("Model Type", ['LSTAR', 'ESTAR'], key='star_type_est')
                n_sim = st.number_input("Sample Size", 200, 2000, 500, 50, key='n_sim_star')
                p_order = st.number_input("AR Order (p)", 1, 4, 1, key='p_order_star')

            with col2:
                d_delay = st.number_input("Delay (d)", 1, 4, 1, key='d_delay_star')
                gamma_true = st.slider("True γ", 1.0, 20.0, 5.0, key='gamma_true_star')
                c_true = st.slider("True c", -1.0, 1.0, 0.0, key='c_true_star')

            if st.button("🔄 Generate & Estimate STAR", key='est_star_btn'):
                with st.spinner("Estimating STAR model..."):
                    # Generate data
                    y = generate_star_data(n_sim, star_type, phi1=0.6, phi2=-0.4,
                                          gamma=gamma_true, c=c_true, sigma=0.5)

                    # Estimate model
                    model = STARModel(y, p=p_order, d=d_delay, model_type=star_type)
                    success = model.estimate(gamma_init=3.0, c_init=0.0)

                    if success:
                        st.success("✅ Estimation converged successfully!")

                        # Results
                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.gamma:.4f}</p>
                                <p class="metric-label">γ̂ (True: {gamma_true})</p>
                            </div>
                            """, unsafe_allow_html=True)

                        with col2:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.c:.4f}</p>
                                <p class="metric-label">ĉ (True: {c_true})</p>
                            </div>
                            """, unsafe_allow_html=True)

                        with col3:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.r2:.4f}</p>
                                <p class="metric-label">R²</p>
                            </div>
                            """, unsafe_allow_html=True)

                        with col4:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.sigma:.4f}</p>
                                <p class="metric-label">σ̂</p>
                            </div>
                            """, unsafe_allow_html=True)

                        # Parameter table
                        st.markdown('<p class="golden-label">Estimated Parameters</p>', unsafe_allow_html=True)

                        param_names = ['Constant'] + [f'φ₁,{i}' for i in range(1, p_order + 1)]
                        param_names += ['Constant (NL)'] + [f'φ₂,{i}' for i in range(1, p_order + 1)]
                        param_names += ['γ', 'c']

                        param_df = pd.DataFrame({
                            'Parameter': param_names,
                            'Estimate': model.params
                        })

                        st.dataframe(param_df.style.format({'Estimate': '{:.6f}'}))

                        # Plots
                        fig = make_subplots(
                            rows=2, cols=2,
                            subplot_titles=['<b>Actual vs Fitted</b>', '<b>Transition Function</b>',
                                          '<b>Residuals</b>', '<b>Residual Distribution</b>']
                        )

                        # Actual vs Fitted
                        t = np.arange(len(model.Y))
                        fig.add_trace(go.Scatter(x=t, y=model.Y, mode='lines', name='Actual',
                                               line=dict(color='#a67c00', width=1)), row=1, col=1)
                        fig.add_trace(go.Scatter(x=t, y=model.fitted_values, mode='lines', name='Fitted',
                                               line=dict(color='#8b6914', width=1.5)), row=1, col=1)

                        # Transition function
                        s_sort = np.sort(model.S)
                        G_est = model._transition_function(s_sort, model.gamma, model.c)
                        fig.add_trace(go.Scatter(x=s_sort, y=G_est, mode='lines', name='G(s)',
                                               line=dict(color='#8b6914', width=2.5),
                                               fill='tozeroy', fillcolor='rgba(212, 175, 55, 0.2)'),
                                    row=1, col=2)
                        fig.add_vline(x=model.c, line_dash="dash", line_color="#c5a028", row=1, col=2)

                        # Residuals
                        fig.add_trace(go.Scatter(x=t, y=model.residuals, mode='lines', name='Residuals',
                                               line=dict(color='#c5a028', width=1)), row=2, col=1)
                        fig.add_hline(y=0, line_dash="dash", line_color="#a67c00", row=2, col=1)

                        # Residual histogram
                        fig.add_trace(go.Histogram(x=model.residuals, nbinsx=30, name='Residuals',
                                                  marker_color='#a67c00', opacity=0.7), row=2, col=2)

                        fig.update_layout(height=700, showlegend=False)
                        fig = apply_golden_layout(fig)
                        st.plotly_chart(fig, use_container_width=True)

                        # Information criteria
                        st.markdown('<p class="golden-label">Information Criteria</p>', unsafe_allow_html=True)
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.aic:.2f}</p>
                                <p class="metric-label">AIC</p>
                            </div>
                            """, unsafe_allow_html=True)

                        with col2:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.bic:.2f}</p>
                                <p class="metric-label">BIC</p>
                            </div>
                            """, unsafe_allow_html=True)

                        with col3:
                            st.markdown(f"""
                            <div class="metric-card">
                                <p class="metric-value">{model.log_likelihood:.2f}</p>
                                <p class="metric-label">Log-Likelihood</p>
                            </div>
                            """, unsafe_allow_html=True)

    # TAR Estimation Tab
    with tabs[1]:
        st.markdown('<h3 class="subsection-header">TAR Model Estimation</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            The <strong>Threshold Autoregressive (TAR)</strong> model is estimated using a grid search 
            procedure to find the optimal threshold, followed by OLS estimation in each regime.
            </p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("⚙️ Estimate TAR Model", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                n_tar = st.number_input("Sample Size", 200, 2000, 500, 50, key='n_tar')
                rho1_tar = st.slider("ρ₁ (above threshold)", -0.9, 0.9, 0.3, key='rho1_tar')

            with col2:
                rho2_tar = st.slider("ρ₂ (below threshold)", -0.9, 0.9, -0.5, key='rho2_tar')
                c_tar = st.slider("True threshold (c)", -1.0, 1.0, 0.0, key='c_tar')

            if st.button("🔄 Generate & Estimate TAR", key='est_tar_btn'):
                with st.spinner("Estimating TAR model..."):
                    # Generate TAR data
                    np.random.seed(42)
                    y_tar = np.zeros(n_tar)
                    e = np.random.normal(0, 0.5, n_tar)

                    for t in range(1, n_tar):
                        if y_tar[t-1] > c_tar:
                            y_tar[t] = rho1_tar * y_tar[t-1] + e[t]
                        else:
                            y_tar[t] = rho2_tar * y_tar[t-1] + e[t]

                    # Estimate
                    tar_result = ThresholdModels.estimate_tar(y_tar)

                    st.success("✅ TAR estimation completed!")

                    # Results
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{tar_result['threshold']:.4f}</p>
                            <p class="metric-label">ĉ (True: {c_tar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{tar_result['rho1']:.4f}</p>
                            <p class="metric-label">ρ̂₁ (True: {rho1_tar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{tar_result['rho2']:.4f}</p>
                            <p class="metric-label">ρ̂₂ (True: {rho2_tar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col4:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{tar_result['r2']:.4f}</p>
                            <p class="metric-label">R²</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # Regime proportions
                    st.markdown('<p class="golden-label">Regime Analysis</p>', unsafe_allow_html=True)

                    col1, col2 = st.columns(2)

                    with col1:
                        # Pie chart of regime proportions
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=['Regime 1 (y > c)', 'Regime 2 (y ≤ c)'],
                            values=[tar_result['regime1_prop'], tar_result['regime2_prop']],
                            marker_colors=['#8b6914', '#c5a028'],
                            hole=0.4
                        )])
                        fig_pie.update_layout(title='Regime Proportions', height=350)
                        fig_pie = apply_golden_layout(fig_pie)
                        st.plotly_chart(fig_pie, use_container_width=True)

                    with col2:
                        # Time series with regime coloring
                        colors = ['#8b6914' if i == 1 else '#c5a028' for i in tar_result['indicator']]

                        fig_ts = go.Figure()
                        fig_ts.add_trace(go.Scatter(
                            x=np.arange(len(tar_result['fitted'])),
                            y=y_tar[1:],
                            mode='markers',
                            marker=dict(color=colors, size=4),
                            name='Data'
                        ))
                        fig_ts.add_hline(y=tar_result['threshold'], line_dash="dash",
                                        line_color="#a67c00", annotation_text="Threshold")
                        fig_ts.update_layout(title='Data by Regime', height=350,
                                           xaxis_title='Time', yaxis_title='y')
                        fig_ts = apply_golden_layout(fig_ts)
                        st.plotly_chart(fig_ts, use_container_width=True)

    # MTAR Estimation Tab
    with tabs[2]:
        st.markdown('<h3 class="subsection-header">MTAR Model Estimation</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            The <strong>Momentum Threshold Autoregressive (MTAR)</strong> model uses the change 
            (Δy<sub>t-1</sub>) rather than the level as the switching variable. This captures 
            asymmetric adjustment speeds depending on the direction of movement.
            </p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("⚙️ Estimate MTAR Model", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                n_mtar = st.number_input("Sample Size", 200, 2000, 500, 50, key='n_mtar')
                rho1_mtar = st.slider("ρ₁ (increasing)", -0.9, 0.0, -0.3, key='rho1_mtar')

            with col2:
                rho2_mtar = st.slider("ρ₂ (decreasing)", -0.9, 0.0, -0.6, key='rho2_mtar')
                tau_mtar = st.slider("Threshold (τ)", -0.5, 0.5, 0.0, key='tau_mtar')

            if st.button("🔄 Generate & Estimate MTAR", key='est_mtar_btn'):
                with st.spinner("Estimating MTAR model..."):
                    # Generate MTAR data
                    np.random.seed(42)
                    y_mtar = np.zeros(n_mtar)
                    e = np.random.normal(0, 0.5, n_mtar)

                    for t in range(2, n_mtar):
                        delta_y = y_mtar[t-1] - y_mtar[t-2]
                        if delta_y > tau_mtar:
                            y_mtar[t] = y_mtar[t-1] + rho1_mtar * y_mtar[t-1] + e[t]
                        else:
                            y_mtar[t] = y_mtar[t-1] + rho2_mtar * y_mtar[t-1] + e[t]

                    # Estimate
                    mtar_result = ThresholdModels.estimate_mtar(y_mtar)

                    st.success("✅ MTAR estimation completed!")

                    # Results
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{mtar_result['threshold']:.4f}</p>
                            <p class="metric-label">τ̂ (True: {tau_mtar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{mtar_result['rho1']:.4f}</p>
                            <p class="metric-label">ρ̂₁ (True: {rho1_mtar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <p class="metric-value">{mtar_result['rho2']:.4f}</p>
                            <p class="metric-label">ρ̂₂ (True: {rho2_mtar})</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # Asymmetry test
                    st.markdown('<p class="golden-label">Test for Asymmetry</p>', unsafe_allow_html=True)

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown(f"""
                        <div class="golden-box">
                            <p class="golden-text">
                            <strong>H₀:</strong> ρ₁ = ρ₂ (Symmetric adjustment)<br>
                            <strong>H₁:</strong> ρ₁ ≠ ρ₂ (Asymmetric adjustment)<br><br>
                            <strong>F-statistic:</strong> {mtar_result['F_asymmetry']:.4f}<br>
                            <strong>p-value:</strong> {mtar_result['F_asymmetry_pvalue']:.4f}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        if mtar_result['F_asymmetry_pvalue'] < 0.05:
                            st.markdown("""
                            <div class="golden-box-highlight">
                                <p style="color: #4caf50; font-size: 1.2rem; text-align: center;">
                                    ✅ ASYMMETRY DETECTED<br>
                                    <span style="font-size: 0.9rem;">Different adjustment speeds</span>
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="golden-box">
                                <p style="color: #ff9800; font-size: 1.2rem; text-align: center;">
                                    ⚠️ NO ASYMMETRY<br>
                                    <span style="font-size: 0.9rem;">Symmetric adjustment</span>
                                </p>
                            </div>
                            """, unsafe_allow_html=True)


def show_posttests():
    """Display post-estimation diagnostic tests"""
    st.markdown('<h2 class="section-header">Post-Estimation Diagnostic Tests</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        After estimating a STAR model, several diagnostic tests should be performed to validate the model 
        specification and ensure that the residuals are well-behaved. Based on <strong>Eitrheim & Teräsvirta (1996)</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Test descriptions - expanded list
    tests_info = [
        {
            "name": "1. Ljung-Box Test (Serial Correlation)",
            "formula": r"Q = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{T-k} \sim \chi^2(m)",
            "null": "H₀: No serial correlation in residuals",
            "alt": "H₁: Serial correlation present",
            "desc": "Tests for remaining autocorrelation in the residuals up to lag m"
        },
        {
            "name": "2. Breusch-Godfrey LM Test",
            "formula": r"LM = (T-p) \cdot R^2 \sim \chi^2(p)",
            "null": "H₀: No serial correlation",
            "alt": "H₁: Serial correlation up to order p",
            "desc": "More general than Durbin-Watson, valid with lagged dependent variables"
        },
        {
            "name": "3. ARCH-LM Test (Heteroskedasticity)",
            "formula": r"LM = TR^2 \sim \chi^2(q)",
            "null": "H₀: No ARCH effects (homoskedasticity)",
            "alt": "H₁: ARCH effects present",
            "desc": "Tests for autoregressive conditional heteroskedasticity (Engle, 1982)"
        },
        {
            "name": "4. White's Test (General Heteroskedasticity)",
            "formula": r"LM = nR^2 \sim \chi^2(k)",
            "null": "H₀: Homoskedasticity",
            "alt": "H₁: Heteroskedasticity of unknown form",
            "desc": "General test for heteroskedasticity without assuming specific form"
        },
        {
            "name": "5. Jarque-Bera Test (Normality)",
            "formula": r"JB = \frac{T}{6}\left(S^2 + \frac{(K-3)^2}{4}\right) \sim \chi^2(2)",
            "null": "H₀: Residuals are normally distributed",
            "alt": "H₁: Non-normal distribution",
            "desc": "Tests whether residuals follow a normal distribution (Lomnicki-Jarque-Bera)"
        },
        {
            "name": "6. Shapiro-Wilk Test (Normality)",
            "formula": r"W = \frac{\left(\sum a_i x_{(i)}\right)^2}{\sum (x_i - \bar{x})^2}",
            "null": "H₀: Data is normally distributed",
            "alt": "H₁: Data is not normally distributed",
            "desc": "Better power for small samples compared to Jarque-Bera"
        },
        {
            "name": "7. No Remaining Nonlinearity Test",
            "formula": r"F = \frac{(SSR_0 - SSR_1)/q}{SSR_1/(T - k - q)}",
            "null": "H₀: No remaining nonlinearity in residuals",
            "alt": "H₁: Additional nonlinear structure remains",
            "desc": "Tests whether the estimated STAR model has captured all nonlinearity (Eitrheim & Teräsvirta, 1996)"
        },
        {
            "name": "8. Parameter Constancy Test",
            "formula": r"F = \frac{(SSR - SSR_1 - SSR_2)/k}{(SSR_1 + SSR_2)/(T - 2k)}",
            "null": "H₀: Parameters are constant over time",
            "alt": "H₁: Parameters change over time (structural break)",
            "desc": "Chow-type test for stability of model parameters (Lin & Teräsvirta, 1994)"
        },
        {
            "name": "9. Smooth Parameter Constancy Test",
            "formula": r"F\text{-test on time polynomials}",
            "null": "H₀: Parameters constant over time",
            "alt": "H₁: Parameters vary smoothly over time",
            "desc": "Tests if parameters evolve smoothly using time as transition variable"
        },
        {
            "name": "10. Ramsey RESET Test",
            "formula": r"F = \frac{(SSR_R - SSR_U)/q}{SSR_U/(T-k-q)}",
            "null": "H₀: Model is correctly specified",
            "alt": "H₁: Functional form misspecification",
            "desc": "Tests for omitted nonlinearities using powers of fitted values"
        },
        {
            "name": "11. CUSUM Test (Stability)",
            "formula": r"CUSUM_t = \sum_{j=1}^{t} \frac{e_j}{\hat{\sigma}}",
            "null": "H₀: Parameters stable over sample",
            "alt": "H₁: Structural instability",
            "desc": "Detects systematic parameter changes using cumulative sum of residuals"
        }
    ]

    # Display test descriptions in expandable sections
    for test in tests_info:
        with st.expander(f"📋 {test['name']}", expanded=False):
            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown(f"""
                <div class="golden-box">
                    <p class="golden-text">{test['desc']}</p>
                    <br>
                    <p class="golden-text"><strong>{test['null']}</strong></p>
                    <p class="golden-text"><strong>{test['alt']}</strong></p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="equation-box">
                    <p class="golden-label">Test Statistic</p>
                </div>
                """, unsafe_allow_html=True)
                st.latex(test['formula'])

    # Interactive diagnostic testing - COMPREHENSIVE
    st.markdown('<h3 class="subsection-header">Run Comprehensive Diagnostic Tests</h3>', unsafe_allow_html=True)

    with st.expander("🧪 Interactive Diagnostics - Full Battery", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            diag_model = st.selectbox("Model Type", ['LSTAR', 'ESTAR'], key='diag_model')
            n_diag = st.number_input("Sample Size", 300, 2000, 500, 50, key='n_diag')

        with col2:
            gamma_diag = st.slider("γ", 1.0, 15.0, 5.0, key='gamma_diag')
            c_diag = st.slider("c", -1.0, 1.0, 0.0, key='c_diag')

        with col3:
            lags_autocorr = st.number_input("Autocorrelation Lags", 5, 20, 10, key='lags_autocorr')
            lags_arch = st.number_input("ARCH Lags", 1, 10, 5, key='lags_arch')

        if st.button("🔬 Run All Diagnostic Tests", key='run_diag'):
            with st.spinner("Running comprehensive diagnostics..."):
                # Generate and estimate
                y = generate_star_data(n_diag, diag_model, phi1=0.6, phi2=-0.4,
                                       gamma=gamma_diag, c=c_diag, sigma=0.5)

                model = STARModel(y, p=1, d=1, model_type=diag_model)
                model.estimate()

                residuals = model.residuals
                n = len(residuals)

                # Run ALL tests
                st.markdown('<h4 style="color: #5c4a1f;">📊 Serial Correlation Tests</h4>', unsafe_allow_html=True)

                ljung_box = DiagnosticTests.ljung_box_test(residuals, lags=lags_autocorr)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{ljung_box['Q_statistic']:.4f}</p>
                        <p class="metric-label">Ljung-Box Q</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{ljung_box['p_value']:.4f}</p>
                        <p class="metric-label">p-value</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{ljung_box['critical_5pct']:.4f}</p>
                        <p class="metric-label">Critical (5%)</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    result_color = '#228B22' if ljung_box['p_value'] > 0.05 else '#DC143C'
                    result_text = '✅ Pass' if ljung_box['p_value'] > 0.05 else '❌ Fail'
                    st.markdown(f"""
                    <div class="metric-card" style="border-color: {result_color};">
                        <p class="metric-value" style="color: {result_color};">{result_text}</p>
                        <p class="metric-label">Result (α=0.05)</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown('<h4 style="color: #5c4a1f;">📊 Heteroskedasticity Tests</h4>', unsafe_allow_html=True)

                arch_test = DiagnosticTests.arch_test(residuals, lags=lags_arch)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{arch_test['LM_statistic']:.4f}</p>
                        <p class="metric-label">ARCH-LM</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{arch_test['LM_p_value']:.4f}</p>
                        <p class="metric-label">p-value (LM)</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{arch_test['F_statistic']:.4f}</p>
                        <p class="metric-label">F-statistic</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    result_color = '#228B22' if arch_test['LM_p_value'] > 0.05 else '#DC143C'
                    result_text = '✅ Pass' if arch_test['LM_p_value'] > 0.05 else '❌ Fail'
                    st.markdown(f"""
                    <div class="metric-card" style="border-color: {result_color};">
                        <p class="metric-value" style="color: {result_color};">{result_text}</p>
                        <p class="metric-label">Result (α=0.05)</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown('<h4 style="color: #5c4a1f;">📊 Normality Tests</h4>', unsafe_allow_html=True)

                jb_test = DiagnosticTests.jarque_bera_test(residuals)
                sw_test = DiagnosticTests.shapiro_wilk_test(residuals)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['JB_statistic']:.4f}</p>
                        <p class="metric-label">Jarque-Bera</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['p_value']:.4f}</p>
                        <p class="metric-label">p-value (JB)</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{sw_test['W_statistic']:.4f}</p>
                        <p class="metric-label">Shapiro-Wilk W</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    result_color = '#228B22' if jb_test['p_value'] > 0.05 else '#DC143C'
                    result_text = '✅ Pass' if jb_test['p_value'] > 0.05 else '❌ Fail'
                    st.markdown(f"""
                    <div class="metric-card" style="border-color: {result_color};">
                        <p class="metric-value" style="color: {result_color};">{result_text}</p>
                        <p class="metric-label">Result (α=0.05)</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Skewness and Kurtosis breakdown
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['skewness']:.4f}</p>
                        <p class="metric-label">Skewness</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['skewness_p']:.4f}</p>
                        <p class="metric-label">Skewness p-value</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['excess_kurtosis']:.4f}</p>
                        <p class="metric-label">Excess Kurtosis</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{jb_test['kurtosis_p']:.4f}</p>
                        <p class="metric-label">Kurtosis p-value</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown('<h4 style="color: #5c4a1f;">📊 Parameter Stability Tests</h4>', unsafe_allow_html=True)

                smooth_const = DiagnosticTests.parameter_constancy_smooth_test(residuals)
                cusum = DiagnosticTests.cusum_test(residuals)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{smooth_const['F_statistic']:.4f}</p>
                        <p class="metric-label">Smooth Constancy F</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{smooth_const['p_value']:.4f}</p>
                        <p class="metric-label">p-value</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <p class="metric-value">{cusum['max_deviation']:.4f}</p>
                        <p class="metric-label">CUSUM Max Dev</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    result_color = '#228B22' if cusum['stable'] else '#DC143C'
                    result_text = '✅ Stable' if cusum['stable'] else '❌ Unstable'
                    st.markdown(f"""
                    <div class="metric-card" style="border-color: {result_color};">
                        <p class="metric-value" style="color: {result_color};">{result_text}</p>
                        <p class="metric-label">CUSUM Result</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Summary Table
                st.markdown('<h4 style="color: #5c4a1f;">📋 Complete Test Summary</h4>', unsafe_allow_html=True)

                summary_data = {
                    'Test': [
                        'Ljung-Box Q',
                        'ARCH-LM',
                        'Jarque-Bera',
                        'Shapiro-Wilk',
                        'Smooth Constancy',
                        'CUSUM Stability'
                    ],
                    'Statistic': [
                        ljung_box['Q_statistic'],
                        arch_test['LM_statistic'],
                        jb_test['JB_statistic'],
                        sw_test['W_statistic'],
                        smooth_const['F_statistic'],
                        cusum['max_deviation']
                    ],
                    'p-value': [
                        ljung_box['p_value'],
                        arch_test['LM_p_value'],
                        jb_test['p_value'],
                        sw_test['p_value'],
                        smooth_const['p_value'],
                        np.nan  # CUSUM doesn't have traditional p-value
                    ],
                    'Decision (α=0.05)': [
                        '✅ No Autocorrelation' if ljung_box['p_value'] > 0.05 else '❌ Autocorrelation Present',
                        '✅ No ARCH Effects' if arch_test['LM_p_value'] > 0.05 else '❌ ARCH Effects Present',
                        '✅ Normal' if jb_test['p_value'] > 0.05 else '❌ Non-Normal',
                        '✅ Normal' if sw_test['p_value'] > 0.05 else '❌ Non-Normal',
                        '✅ Constant' if smooth_const['p_value'] > 0.05 else '❌ Time-Varying',
                        '✅ Stable' if cusum['stable'] else '❌ Unstable'
                    ]
                }

                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df.style.format({'Statistic': '{:.4f}', 'p-value': '{:.4f}'}),
                           use_container_width=True, hide_index=True)

                # Diagnostic plots
                st.markdown('<h4 style="color: #5c4a1f;">📈 Diagnostic Plots</h4>', unsafe_allow_html=True)

                fig = make_subplots(
                    rows=2, cols=3,
                    subplot_titles=['<b>Residuals</b>', '<b>ACF of Residuals</b>', '<b>PACF of Residuals</b>',
                                  '<b>Squared Residuals</b>', '<b>QQ Plot</b>', '<b>CUSUM</b>']
                )

                t = np.arange(len(residuals))

                # Residuals
                fig.add_trace(go.Scatter(x=t, y=residuals, mode='lines',
                                        line=dict(color='#a67c00', width=1), name='Residuals'), row=1, col=1)
                fig.add_hline(y=0, line_dash="dash", line_color="#8b6914", row=1, col=1)

                # ACF
                acf_vals = [np.corrcoef(residuals[k:], residuals[:-k])[0, 1] for k in range(1, 21)]
                fig.add_trace(go.Bar(x=list(range(1, 21)), y=acf_vals,
                                    marker_color='#a67c00', name='ACF'), row=1, col=2)
                ci = 1.96 / np.sqrt(n)
                fig.add_hline(y=ci, line_dash="dash", line_color="#8b6914", row=1, col=2)
                fig.add_hline(y=-ci, line_dash="dash", line_color="#8b6914", row=1, col=2)

                # PACF (approximation using OLS)
                pacf_vals = []
                for k in range(1, 21):
                    if k == 1:
                        pacf_vals.append(acf_vals[0])
                    else:
                        X_pacf = np.column_stack([residuals[k-i:-i] for i in range(1, k+1)])
                        Y_pacf = residuals[k:]
                        try:
                            beta = np.linalg.lstsq(X_pacf, Y_pacf, rcond=None)[0]
                            pacf_vals.append(beta[-1])
                        except:
                            pacf_vals.append(0)

                fig.add_trace(go.Bar(x=list(range(1, 21)), y=pacf_vals,
                                    marker_color='#c5a028', name='PACF'), row=1, col=3)
                fig.add_hline(y=ci, line_dash="dash", line_color="#8b6914", row=1, col=3)
                fig.add_hline(y=-ci, line_dash="dash", line_color="#8b6914", row=1, col=3)

                # Squared residuals
                fig.add_trace(go.Scatter(x=t, y=residuals**2, mode='lines',
                                        line=dict(color='#c5a028', width=1), name='Squared Resid'), row=2, col=1)

                # QQ plot
                sorted_resid = np.sort(residuals)
                theoretical = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_resid)))
                fig.add_trace(go.Scatter(x=theoretical, y=sorted_resid, mode='markers',
                                        marker=dict(color='#d4af37', size=4), name='QQ'), row=2, col=2)
                qq_line = np.polyfit(theoretical, sorted_resid, 1)
                fig.add_trace(go.Scatter(x=[-3, 3], y=np.polyval(qq_line, [-3, 3]), mode='lines',
                                        line=dict(color='#8b6914', dash='dash'), name='45° line'), row=2, col=2)

                # CUSUM plot
                fig.add_trace(go.Scatter(x=t, y=cusum['CUSUM'], mode='lines',
                                        line=dict(color='#a67c00', width=2), name='CUSUM'), row=2, col=3)
                fig.add_trace(go.Scatter(x=t, y=cusum['upper_bound'], mode='lines',
                                        line=dict(color='#8b6914', dash='dash'), name='Upper'), row=2, col=3)
                fig.add_trace(go.Scatter(x=t, y=cusum['lower_bound'], mode='lines',
                                        line=dict(color='#8b6914', dash='dash'), name='Lower'), row=2, col=3)

                fig.update_layout(height=700, showlegend=False)
                fig = apply_golden_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

                # Overall Assessment
                tests_passed = sum([
                    ljung_box['p_value'] > 0.05,
                    arch_test['LM_p_value'] > 0.05,
                    jb_test['p_value'] > 0.05,
                    smooth_const['p_value'] > 0.05,
                    cusum['stable']
                ])

                if tests_passed >= 4:
                    overall_status = "✅ Model passes most diagnostic tests - Good specification"
                    status_color = "#228B22"
                elif tests_passed >= 3:
                    overall_status = "⚠️ Model passes some tests - Consider refinements"
                    status_color = "#FFA500"
                else:
                    overall_status = "❌ Model fails multiple tests - Reconsider specification"
                    status_color = "#DC143C"

                st.markdown(f"""
                <div class="golden-box-highlight" style="border-color: {status_color};">
                    <p class="golden-label">OVERALL ASSESSMENT</p>
                    <p style="color: {status_color}; font-size: 1.3rem; text-align: center; font-weight: bold;">
                        {overall_status}
                    </p>
                    <p class="golden-text" style="text-align: center;">
                        Tests Passed: {tests_passed}/5
                    </p>
                </div>
                """, unsafe_allow_html=True)


def show_data_analysis():
    """Display data analysis section"""
    st.markdown('<h2 class="section-header">Data Analysis</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Upload your own time series data or use built-in examples to analyze using STAR models. 
        The application will guide you through the complete modeling procedure.
        </p>
    </div>
    """, unsafe_allow_html=True)

    data_source = st.radio("Data Source", ["📤 Upload CSV", "📊 Built-in Examples", "🎲 Simulated Data"],
                          horizontal=True, key='data_source')

    data = None

    if data_source == "📤 Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'], key='csv_upload')

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.dataframe(df.head(10))

                col_select = st.selectbox("Select variable column", df.columns)
                data = df[col_select].dropna().values

            except Exception as e:
                st.error(f"Error reading file: {e}")

    elif data_source == "📊 Built-in Examples":
        example = st.selectbox("Select Example",
                              ["Sunspot Numbers (LSTAR)", "Exchange Rate (ESTAR)", "Interest Rate (TAR)"],
                              key='example_select')

        # Generate example-like data
        np.random.seed(123)
        if example == "Sunspot Numbers (LSTAR)":
            data = generate_star_data(300, 'LSTAR', phi1=0.7, phi2=-0.3, gamma=3, c=0, sigma=0.8)
            st.info("📈 Simulated sunspot-like data with LSTAR dynamics")
        elif example == "Exchange Rate (ESTAR)":
            data = generate_star_data(300, 'ESTAR', phi1=0.4, phi2=-0.4, gamma=5, c=0, sigma=0.3)
            st.info("📈 Simulated exchange rate-like data with ESTAR dynamics")
        else:
            y = np.zeros(300)
            e = np.random.normal(0, 0.3, 300)
            for t in range(1, 300):
                if y[t-1] > 0.5:
                    y[t] = 0.2 * y[t-1] + e[t]
                else:
                    y[t] = -0.3 * y[t-1] + e[t]
            data = y
            st.info("📈 Simulated interest rate-like data with TAR dynamics")

    else:
        col1, col2 = st.columns(2)
        with col1:
            sim_type = st.selectbox("Model Type", ['LSTAR', 'ESTAR', 'TAR'], key='sim_type_data')
            n_sim_data = st.number_input("Sample Size", 100, 2000, 500, key='n_sim_data')

        with col2:
            gamma_sim_data = st.slider("γ", 1.0, 20.0, 5.0, key='gamma_sim_data')
            c_sim_data = st.slider("c", -1.0, 1.0, 0.0, key='c_sim_data')

        if sim_type == 'TAR':
            np.random.seed(42)
            data = np.zeros(n_sim_data)
            e = np.random.normal(0, 0.5, n_sim_data)
            for t in range(1, n_sim_data):
                if data[t-1] > c_sim_data:
                    data[t] = 0.3 * data[t-1] + e[t]
                else:
                    data[t] = -0.4 * data[t-1] + e[t]
        else:
            data = generate_star_data(n_sim_data, sim_type, gamma=gamma_sim_data, c=c_sim_data)

    if data is not None and len(data) > 50:
        st.markdown('<h3 class="subsection-header">Complete Analysis Pipeline</h3>', unsafe_allow_html=True)

        # Preliminary analysis
        with st.expander("📊 Step 1: Preliminary Data Analysis", expanded=True):
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{len(data)}</p>
                    <p class="metric-label">Observations</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{np.mean(data):.4f}</p>
                    <p class="metric-label">Mean</p>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{np.std(data):.4f}</p>
                    <p class="metric-label">Std. Dev.</p>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <p class="metric-value">{stats.skew(data):.4f}</p>
                    <p class="metric-label">Skewness</p>
                </div>
                """, unsafe_allow_html=True)

            # Time series plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=np.arange(len(data)), y=data, mode='lines',
                                    line=dict(color='#8b6914', width=1.5)))
            fig.update_layout(title='Time Series Plot', xaxis_title='Time', yaxis_title='Value', height=400)
            fig = apply_golden_layout(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Linearity testing
        with st.expander("🔬 Step 2: Linearity Testing", expanded=True):
            p_test = st.number_input("AR order for testing", 1, 4, 1, key='p_test_data')
            d_max_test = st.number_input("Maximum delay", 1, 8, 4, key='d_max_test_data')

            if st.button("Run Linearity Tests", key='run_lin_test_data'):
                delay_df, optimal_d = LinearityTests.delay_parameter_selection(data, p_test, d_max_test)
                lm_result = LinearityTests.lm_test(data, p_test, optimal_d)
                selection = LinearityTests.model_selection_test(data, p_test, optimal_d)

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"""
                    <div class="golden-box">
                        <p class="golden-label">Linearity Test Results</p>
                        <p class="golden-text">
                        <strong>Optimal delay:</strong> d = {optimal_d}<br>
                        <strong>LM statistic:</strong> {lm_result['LM_statistic']:.4f}<br>
                        <strong>p-value:</strong> {lm_result['LM_p_value']:.4f}<br>
                        <strong>Conclusion:</strong> {"Reject linearity ✅" if lm_result['LM_p_value'] < 0.05 else "Cannot reject linearity"}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown(f"""
                    <div class="golden-box-highlight">
                        <p class="golden-label">Model Selection</p>
                        <p style="color: #8b6914; font-size: 1.5rem; text-align: center;">
                        {selection['recommendation']}
                        </p>
                        <p class="golden-text" style="text-align: center;">
                        F₃ (LSTAR): {selection['F3']:.4f} (p = {selection['p3']:.4f})<br>
                        F₄ (ESTAR): {selection['F4']:.4f} (p = {selection['p4']:.4f})
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                # Store for later use
                st.session_state['optimal_d'] = optimal_d
                st.session_state['recommended_model'] = selection['recommendation']

        # Model estimation
        with st.expander("⚙️ Step 3: Model Estimation", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                est_model = st.selectbox("Model to Estimate", ['LSTAR', 'ESTAR', 'TAR', 'MTAR'], key='est_model_data')
                p_est = st.number_input("AR order", 1, 4, 1, key='p_est_data')

            with col2:
                d_est = st.number_input("Delay", 1, 4,
                                       st.session_state.get('optimal_d', 1), key='d_est_data')

            if st.button("Estimate Model", key='est_model_btn_data'):
                with st.spinner("Estimating model..."):
                    if est_model in ['LSTAR', 'ESTAR']:
                        model = STARModel(data, p=p_est, d=d_est, model_type=est_model)
                        success = model.estimate()

                        if success:
                            st.success(f"✅ {est_model} model estimated successfully!")

                            # Display results
                            col1, col2, col3, col4 = st.columns(4)

                            with col1:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <p class="metric-value">{model.gamma:.4f}</p>
                                    <p class="metric-label">γ̂</p>
                                </div>
                                """, unsafe_allow_html=True)

                            with col2:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <p class="metric-value">{model.c:.4f}</p>
                                    <p class="metric-label">ĉ</p>
                                </div>
                                """, unsafe_allow_html=True)

                            with col3:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <p class="metric-value">{model.r2:.4f}</p>
                                    <p class="metric-label">R²</p>
                                </div>
                                """, unsafe_allow_html=True)

                            with col4:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <p class="metric-value">{model.aic:.2f}</p>
                                    <p class="metric-label">AIC</p>
                                </div>
                                """, unsafe_allow_html=True)

                            # Plots
                            fig = make_subplots(rows=2, cols=2,
                                              subplot_titles=['<b>Actual vs Fitted</b>',
                                                            '<b>Transition Function</b>',
                                                            '<b>Residuals</b>',
                                                            '<b>Regime Probability</b>'])

                            t = np.arange(len(model.Y))
                            fig.add_trace(go.Scatter(x=t, y=model.Y, name='Actual',
                                                    line=dict(color='#c5a028')), row=1, col=1)
                            fig.add_trace(go.Scatter(x=t, y=model.fitted_values, name='Fitted',
                                                    line=dict(color='#8b6914')), row=1, col=1)

                            s_sort_idx = np.argsort(model.S)
                            fig.add_trace(go.Scatter(x=model.S[s_sort_idx],
                                                    y=model.transition_values[s_sort_idx],
                                                    mode='lines', line=dict(color='#8b6914', width=2),
                                                    fill='tozeroy', fillcolor='rgba(212,175,55,0.2)'),
                                        row=1, col=2)

                            fig.add_trace(go.Scatter(x=t, y=model.residuals,
                                                    line=dict(color='#a67c00')), row=2, col=1)

                            fig.add_trace(go.Scatter(x=t, y=model.transition_values,
                                                    mode='lines', line=dict(color='#8b6914'),
                                                    fill='tozeroy', fillcolor='rgba(212,175,55,0.3)'),
                                        row=2, col=2)

                            fig.update_layout(height=600, showlegend=False)
                            fig = apply_golden_layout(fig)
                            st.plotly_chart(fig, use_container_width=True)

                            # Store model for diagnostics
                            st.session_state['fitted_model'] = model

                    elif est_model == 'TAR':
                        result = ThresholdModels.estimate_tar(data)
                        st.success("✅ TAR model estimated successfully!")

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Threshold (c)", f"{result['threshold']:.4f}")
                        with col2:
                            st.metric("ρ₁ (above)", f"{result['rho1']:.4f}")
                        with col3:
                            st.metric("ρ₂ (below)", f"{result['rho2']:.4f}")

                    else:  # MTAR
                        result = ThresholdModels.estimate_mtar(data)
                        st.success("✅ MTAR model estimated successfully!")

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Threshold (τ)", f"{result['threshold']:.4f}")
                        with col2:
                            st.metric("ρ₁ (Δy > τ)", f"{result['rho1']:.4f}")
                        with col3:
                            st.metric("ρ₂ (Δy ≤ τ)", f"{result['rho2']:.4f}")

                        if result['F_asymmetry_pvalue'] < 0.05:
                            st.success(f"Asymmetry detected (F = {result['F_asymmetry']:.4f}, p = {result['F_asymmetry_pvalue']:.4f})")


def show_simulation():
    """Display interactive simulation"""
    st.markdown('<h2 class="section-header">Interactive STAR Simulation</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Explore how different parameter values affect the behavior of STAR models. Adjust the parameters 
        below and observe the resulting time series dynamics in real-time.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<p class="golden-label">Model Parameters</p>', unsafe_allow_html=True)

        model_sim = st.selectbox("Model Type", ['LSTAR', 'ESTAR'], key='model_sim_interactive')
        n_sim = st.slider("Sample Size (T)", 100, 1000, 500, 50, key='n_sim_interactive')

        st.markdown("---")
        st.markdown('<p class="golden-label">Regime 1 (Linear)</p>', unsafe_allow_html=True)
        phi10 = st.slider("φ₁₀ (constant)", -1.0, 1.0, 0.0, 0.1, key='phi10_sim')
        phi11 = st.slider("φ₁₁ (AR coef)", -0.95, 0.95, 0.5, 0.05, key='phi11_sim')

        st.markdown("---")
        st.markdown('<p class="golden-label">Regime 2 (Nonlinear)</p>', unsafe_allow_html=True)
        phi20 = st.slider("φ₂₀ (constant)", -1.0, 1.0, 0.0, 0.1, key='phi20_sim')
        phi21 = st.slider("φ₂₁ (AR coef)", -0.95, 0.95, -0.3, 0.05, key='phi21_sim')

        st.markdown("---")
        st.markdown('<p class="golden-label">Transition Function</p>', unsafe_allow_html=True)
        gamma_sim = st.slider("γ (smoothness)", 0.5, 30.0, 5.0, 0.5, key='gamma_sim_interactive')
        c_sim = st.slider("c (threshold)", -2.0, 2.0, 0.0, 0.1, key='c_sim_interactive')

        st.markdown("---")
        sigma_sim = st.slider("σ (error std)", 0.1, 2.0, 0.5, 0.1, key='sigma_sim_interactive')
        seed_sim = st.number_input("Random Seed", 1, 9999, 42, key='seed_sim_interactive')

    with col2:
        # Generate data
        np.random.seed(seed_sim)
        y_sim = np.zeros(n_sim)
        G_sim = np.zeros(n_sim)
        e = np.random.normal(0, sigma_sim, n_sim)

        for t in range(1, n_sim):
            s = y_sim[t-1]

            if model_sim == 'LSTAR':
                G = TransitionFunctions.logistic(s, gamma_sim, c_sim)
            else:
                G = TransitionFunctions.exponential(s, gamma_sim, c_sim)

            G_sim[t] = G
            y_sim[t] = (phi10 + phi11 * y_sim[t-1]) * (1 - G) + (phi20 + phi21 * y_sim[t-1]) * G + e[t]

        # Main plot
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['<b>Simulated Time Series</b>', '<b>Transition Function</b>',
                          '<b>Regime Probability Over Time</b>', '<b>Phase Diagram</b>',
                          '<b>Distribution of y</b>', '<b>y vs G(y)</b>'],
            vertical_spacing=0.1
        )

        t = np.arange(n_sim)

        # Time series
        fig.add_trace(go.Scatter(x=t, y=y_sim, mode='lines',
                                line=dict(color='#8b6914', width=1)),
                     row=1, col=1)
        fig.add_hline(y=c_sim, line_dash="dash", line_color="#a67c00",
                     annotation_text="c", row=1, col=1)

        # Transition function
        s_range = np.linspace(y_sim.min() - 0.5, y_sim.max() + 0.5, 200)
        if model_sim == 'LSTAR':
            G_range = TransitionFunctions.logistic(s_range, gamma_sim, c_sim)
        else:
            G_range = TransitionFunctions.exponential(s_range, gamma_sim, c_sim)

        fig.add_trace(go.Scatter(x=s_range, y=G_range, mode='lines',
                                line=dict(color='#8b6914', width=2.5),
                                fill='tozeroy', fillcolor='rgba(212,175,55,0.2)'),
                     row=1, col=2)
        fig.add_vline(x=c_sim, line_dash="dash", line_color="#a67c00", row=1, col=2)

        # Regime probability over time
        colors_regime = [f'rgba({int(245*(1-g))}, {int(208*(1-g) + 175*g)}, {int(55*g)}, 0.8)'
                        for g in G_sim[1:]]
        fig.add_trace(go.Scatter(x=t[1:], y=G_sim[1:], mode='lines',
                                line=dict(color='#8b6914', width=1.5),
                                fill='tozeroy', fillcolor='rgba(212,175,55,0.3)'),
                     row=2, col=1)

        # Phase diagram
        fig.add_trace(go.Scatter(x=y_sim[:-1], y=y_sim[1:], mode='markers',
                                marker=dict(color=G_sim[1:], colorscale=[[0, '#c5a028'], [1, '#8b6914']],
                                          size=3, opacity=0.6)),
                     row=2, col=2)

        # Distribution
        fig.add_trace(go.Histogram(x=y_sim, nbinsx=40, marker_color='#a67c00', opacity=0.7),
                     row=3, col=1)

        # y vs G(y) scatter
        fig.add_trace(go.Scatter(x=y_sim[:-1], y=G_sim[1:], mode='markers',
                                marker=dict(color='#8b6914', size=4, opacity=0.5)),
                     row=3, col=2)

        fig.update_layout(height=900, showlegend=False)
        fig = apply_golden_layout(fig)

        fig.update_xaxes(title_text='Time', row=1, col=1)
        fig.update_xaxes(title_text='s<sub>t</sub>', row=1, col=2)
        fig.update_xaxes(title_text='Time', row=2, col=1)
        fig.update_xaxes(title_text='y<sub>t-1</sub>', row=2, col=2)
        fig.update_xaxes(title_text='y', row=3, col=1)
        fig.update_xaxes(title_text='y<sub>t-1</sub>', row=3, col=2)

        fig.update_yaxes(title_text='y<sub>t</sub>', row=1, col=1)
        fig.update_yaxes(title_text='G(s)', row=1, col=2)
        fig.update_yaxes(title_text='G<sub>t</sub>', row=2, col=1)
        fig.update_yaxes(title_text='y<sub>t</sub>', row=2, col=2)
        fig.update_yaxes(title_text='Frequency', row=3, col=1)
        fig.update_yaxes(title_text='G(y<sub>t-1</sub>)', row=3, col=2)

        st.plotly_chart(fig, use_container_width=True)

        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{np.mean(y_sim):.4f}</p>
                <p class="metric-label">Mean</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{np.std(y_sim):.4f}</p>
                <p class="metric-label">Std. Dev.</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{np.mean(G_sim):.2%}</p>
                <p class="metric-label">Avg. Regime 2 Prob.</p>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-value">{stats.skew(y_sim):.4f}</p>
                <p class="metric-label">Skewness</p>
            </div>
            """, unsafe_allow_html=True)


def show_pstr():
    """Display Panel Smooth Transition Regression (PSTR) content"""
    st.markdown('<h2 class="section-header">Panel Smooth Transition Regression (PSTR)</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        <strong>PSTR models</strong> extend STR methodology to <em>panel data</em> with heterogeneity across 
        panel members and over time. First developed by Hansen (1999) for threshold models and generalized by 
        González, Teräsvirta, and van Dijk (2005) to include smooth transitions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Model Specification
    st.markdown('<h3 class="subsection-header">1. General PSTR Model</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">PSTR Model Specification (González et al., 2005)</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_{it} = \mu_i + \boldsymbol{\phi}' \mathbf{x}_{it} + \sum_{j=1}^{r} \boldsymbol{\theta}_j' \mathbf{x}_{it} \cdot G_j(s_{it}^{(j)}; \gamma_j, \mathbf{c}_j) + u_{it}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Where:
        </p>
        <ul class="golden-text">
            <li><strong>i = 1, ..., N</strong> : Panel members (cross-sectional units)</li>
            <li><strong>t = 1, ..., T</strong> : Time periods</li>
            <li><strong>μ<sub>i</sub></strong> : Individual fixed effects</li>
            <li><strong>x<sub>it</sub></strong> : Vector of explanatory variables</li>
            <li><strong>r</strong> : Number of transition functions (regimes = r+1)</li>
            <li><strong>G<sub>j</sub>(·)</strong> : Transition function for regime j</li>
            <li><strong>s<sub>it</sub><sup>(j)</sup></strong> : Transition variable (may vary by j)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Transition Function
    st.markdown('<h3 class="subsection-header">2. PSTR Transition Function</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">Generalized Logistic Transition Function</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    G_j(s_{it}; \gamma_j, \mathbf{c}_j) = \frac{1}{1 + \exp\left(-\gamma_j \prod_{k=1}^{m}(s_{it} - c_{jk})\right)}
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Key Features</p>
            <p class="golden-text">
            ✦ <strong>m = 1</strong>: Two-regime model (simple logistic)<br>
            ✦ <strong>m = 2</strong>: Three-regime model (two thresholds)<br>
            ✦ <strong>γ → ∞</strong>: Reduces to Hansen (1999) panel threshold model<br>
            ✦ <strong>Allows heterogeneity</strong> across panel members<br>
            ✦ <strong>Tests remaining heterogeneity</strong> via r > 1
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Advantages over Threshold Models</p>
            <p class="golden-text">
            ✦ Smooth transition between regimes<br>
            ✦ More realistic for economic dynamics<br>
            ✦ Gradual parameter adjustment<br>
            ✦ Better captures time-varying relationships<br>
            ✦ Tests for remaining nonlinearity
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Testing Homogeneity
    st.markdown('<h3 class="subsection-header">3. Testing for Homogeneity</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>Step 1: Test for Homogeneity</strong><br>
        If the data generating process is homogeneous, PSTR is not identified. Test H₀: γ = 0 against PSTR alternative.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    H_0: \gamma = 0 \quad \text{(no heterogeneity - linear panel)}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Using Taylor expansion around γ = 0, the auxiliary regression yields:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    H_0: \boldsymbol{\beta}_1 = \boldsymbol{\beta}_2 = \cdots = \boldsymbol{\beta}_m = \mathbf{0}
    """)

    # Estimation
    st.markdown('<h3 class="subsection-header">4. Estimation Procedure</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-label">Two-Step Estimation</p>
        <p class="golden-text">
        <strong>Step 1: Eliminate Fixed Effects</strong><br>
        Subtract panel member-specific means from the data (within transformation):
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_{it}^* = y_{it} - \bar{y}_i, \quad x_{it}^* = x_{it} - \bar{x}_i
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>Step 2: Concentrated NLS</strong><br>
        Apply NLS to transformed variables. Conditionally on γ and c, the model is linear in β, so use concentration:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \hat{\boldsymbol{\beta}}(\gamma, \mathbf{c}) = \left(\mathbf{X}^{*'}(\gamma, \mathbf{c}) \mathbf{X}^{*}(\gamma, \mathbf{c})\right)^{-1} \mathbf{X}^{*'}(\gamma, \mathbf{c}) \mathbf{y}^*
    """)

    # Multi-level Panel STR
    st.markdown('<h3 class="subsection-header">5. Multi-Level Panel STAR Models</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        <strong>Fok, van Dijk, and Franses (2005)</strong> developed a two-level STAR model for panels, allowing 
        transition function parameters (γ and c) to depend on observable characteristics across panel members.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    y_{it} = \mu_i + \boldsymbol{\phi}' \mathbf{x}_{it} + \boldsymbol{\theta}' \mathbf{x}_{it} \cdot G(s_t; \gamma_i, c_i) + u_{it}
    """)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">Second-Level Regression</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \begin{pmatrix} \log(\gamma_i) \\ c_i \end{pmatrix} = \boldsymbol{\delta}' \mathbf{w}_i + \boldsymbol{\eta}_i
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Where <strong>w<sub>i</sub></strong> contains observable variables (related to y<sub>it</sub>) that explain 
        cross-sectional variation in transition parameters. This places the model between two extremes:
        </p>
        <ul class="golden-text">
            <li><strong>Completely heterogeneous panel</strong>: No cross restrictions</li>
            <li><strong>Fully pooled panel</strong>: Equal regime switching across members</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Applications
    st.markdown('<h3 class="subsection-header">6. PSTR Applications</h3>', unsafe_allow_html=True)

    applications = [
        {
            "title": "Investment Decisions & Capital Market Imperfections",
            "author": "González et al. (2005)",
            "description": "565 US firms (1973-1987): Investment depends on Tobin's q, debt, cash flow. ~10% of firms switch regimes annually.",
            "finding": "Clear nonlinear relationship between investment and Tobin's q"
        },
        {
            "title": "US Manufacturing Sectors & Business Cycles",
            "author": "Fok et al. (2005a)",
            "description": "19 NAICS sectors: Interest rate as transition variable, capturing recession timing differences across industries.",
            "finding": "Conditional expectations align well with NBER recession dates"
        },
        {
            "title": "Industry-Specific Wages",
            "author": "Johansen (2002)",
            "description": "117 industries: Relative wages as transition variable. Strong nonlinearity in wage responses.",
            "finding": "Low-wage industries show stronger insider weight and unemployment effects"
        }
    ]

    for app in applications:
        st.markdown(f"""
        <div class="golden-box" style="margin: 0.5rem 0;">
            <p class="golden-label">{app['title']}</p>
            <p class="golden-text" style="margin: 0.3rem 0;"><em>{app['author']}</em></p>
            <p class="golden-text" style="margin: 0.3rem 0;">{app['description']}</p>
            <p class="golden-text" style="margin: 0.3rem 0;"><strong>Key Finding:</strong> {app['finding']}</p>
        </div>
        """, unsafe_allow_html=True)


def show_stvar():
    """Display Smooth Transition Vector Autoregressive (STVAR) content"""
    st.markdown('<h2 class="section-header">Smooth Transition Vector Autoregression (STVAR)</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        <strong>STVAR models</strong> extend STR methodology to <em>systems of equations</em>, enabling nonlinear 
        analysis of multiple interrelated economic variables. Key contributions from Weise (1999), van Dijk (2001), 
        and Camacho (2004).
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Model Specification
    st.markdown('<h3 class="subsection-header">1. STVAR Model Specification</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="equation-box">
        <p class="golden-label">Two-Dimensional STVAR (Camacho, 2004)</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \begin{aligned}
    y_t &= \boldsymbol{\phi}_y' \mathbf{X}_t + \boldsymbol{\theta}_y' \mathbf{X}_t \cdot G(s_t; \gamma, c) + u_{yt} \\
    x_t &= \boldsymbol{\phi}_x' \mathbf{X}_t + \boldsymbol{\theta}_x' \mathbf{X}_t \cdot G(s_t; \gamma, c) + u_{xt}
    \end{aligned}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Where:
        </p>
        <ul class="golden-text">
            <li><strong>X<sub>t</sub></strong> = (1, y<sub>t-1</sub>, ..., y<sub>t-p</sub>, x<sub>t-1</sub>, ..., x<sub>t-p</sub>)'</li>
            <li><strong>U<sub>t</sub></strong> = (u<sub>yt</sub>, u<sub>xt</sub>)' ~ N(0, Ω)</li>
            <li><strong>Same transition variable s<sub>t</sub></strong> and function G in both equations</li>
            <li><strong>Common regime switching</strong> across all equations (economic practice)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Why common switching?
    st.markdown('<h3 class="subsection-header">2. Common Nonlinearities</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Theoretical Justification</p>
            <p class="golden-text">
            Anderson and Vahid (1998) developed procedures for detecting <strong>common nonlinear components</strong> 
            in multivariate systems. The approach:
            </p>
            <ul class="golden-text">
                <li>Based on canonical correlations</li>
                <li>Reduces dimension of nonlinear components</li>
                <li>Enables parsimony in estimation</li>
                <li>Important for shorter macroeconomic series</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Economic Interpretation</p>
            <p class="golden-text">
            Economic variables often share <strong>common regime switches</strong> due to:
            </p>
            <ul class="golden-text">
                <li>Business cycle phases</li>
                <li>Policy regime changes</li>
                <li>Common external shocks</li>
                <li>Institutional structural breaks</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Testing Linearity
    st.markdown('<h3 class="subsection-header">3. Linearity Testing in STVAR</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        If s<sub>t</sub> ∈ X<sub>t</sub>, the auxiliary regression for testing becomes:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \begin{aligned}
    y_t &= \boldsymbol{\eta}_{y0}' \mathbf{X}_t + \sum_{h=1}^{3} \boldsymbol{\eta}_{yh}' \tilde{\mathbf{X}}_t s_t^h + v_{yt} \\
    x_t &= \boldsymbol{\eta}_{x0}' \mathbf{X}_t + \sum_{h=1}^{3} \boldsymbol{\eta}_{xh}' \tilde{\mathbf{X}}_t s_t^h + v_{xt}
    \end{aligned}
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-label">Null Hypothesis</p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    H_0: \boldsymbol{\eta}_{i1} = \boldsymbol{\eta}_{i2} = \boldsymbol{\eta}_{i3} = \mathbf{0}, \quad i = y, x
    """)

    # Estimation
    st.markdown('<h3 class="subsection-header">4. Maximum Likelihood Estimation</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        Parameters estimated via ML under the assumption of normally distributed errors:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.latex(r"""
    \mathbf{U}_t = (u_{yt}, u_{xt})' \sim N(\mathbf{0}, \boldsymbol{\Omega})
    """)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>Estimation Steps:</strong><br>
        1. Specify linear VAR and test for linearity<br>
        2. If rejected, select transition function type (F4, F3, F2 tests)<br>
        3. Estimate parameters via concentrated ML<br>
        4. Apply diagnostic tests
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Model Adequacy Tests
    st.markdown('<h3 class="subsection-header">5. Model Adequacy Tests</h3>', unsafe_allow_html=True)

    tests = [
        ("No Error Autocorrelation", "Tests whether residuals are serially uncorrelated across equations"),
        ("No Remaining Nonlinearity", "Tests whether additional nonlinear terms would improve the model"),
        ("Parameter Constancy", "Tests whether parameters are stable over time")
    ]

    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]

    for i, (test_name, description) in enumerate(tests):
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <p class="golden-label" style="font-size: 0.9rem;">{test_name}</p>
                <p class="golden-text" style="font-size: 0.85rem; margin-top: 0.5rem;">{description}</p>
            </div>
            """, unsafe_allow_html=True)

    # Applications
    st.markdown('<h3 class="subsection-header">6. STVAR Applications</h3>', unsafe_allow_html=True)

    applications = [
        {
            "title": "US GDP & Leading Indicators",
            "author": "Camacho (2004)",
            "description": "VAR of output growth and composite index of leading indicators. Tests nonlinear forecasting power for business cycle phases.",
            "variables": "US GDP growth, CLI (Composite Leading Index)"
        },
        {
            "title": "FTSE100 Spot & Futures Prices",
            "author": "van Dijk (2001)",
            "description": "Intraday analysis of stock index spot rates and futures prices with smooth transition dynamics.",
            "variables": "FTSE100 spot, FTSE100 futures"
        },
        {
            "title": "Exchange Rate & Labor Market",
            "author": "Legrenzi & Milas (2004)",
            "description": "VAR including exchange rate, unemployment rate, and real wages. Asymmetric adjustment to exchange rate disequilibria.",
            "finding": "Prices and wages more flexible when real output is high"
        }
    ]

    for app in applications:
        st.markdown(f"""
        <div class="golden-box" style="margin: 0.5rem 0;">
            <p class="golden-label">{app['title']}</p>
            <p class="golden-text" style="margin: 0.3rem 0;"><em>{app['author']}</em></p>
            <p class="golden-text" style="margin: 0.3rem 0;">{app['description']}</p>
            <p class="golden-text" style="margin: 0.3rem 0;"><strong>Variables:</strong> {app.get('variables', app.get('finding', ''))}</p>
        </div>
        """, unsafe_allow_html=True)

    # Comparison with other models
    st.markdown('<h3 class="subsection-header">7. Related Multivariate Approaches</h3>', unsafe_allow_html=True)

    comparison = {
        'Model': ['STVAR', 'MS-VAR', 'TVAR', 'Factor STAR'],
        'Transition': ['Smooth (continuous)', 'Markov switching', 'Threshold (abrupt)', 'Latent factors'],
        'Key Reference': ['Camacho (2004)', 'Krolzig (1997)', 'Tsay (1998)', 'Anderson & Vahid (1998)'],
        'Advantage': ['Economic interpretability', 'Probabilistic regimes', 'Simplicity', 'Dimension reduction']
    }

    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)


def show_applications():
    """Display economic applications of STR models"""
    st.markdown('<h2 class="section-header">Economic Applications</h2>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box-highlight">
        <p class="golden-text">
        STR models have been successfully applied to numerous economic problems including exchange rates, 
        Phillips curve, Okun's Law, money demand, and business cycle analysis. This section reviews key 
        applications from the literature.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Tabs for different application areas
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Exchange Rates", "📊 Phillips Curve & Okun's Law",
                                      "💵 Money Demand", "🔄 Business Cycles"])

    with tab1:
        st.markdown('<h3 class="subsection-header">Nonlinearities in Real Exchange Rates</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong>Key Research Questions:</strong><br>
            ✦ Is Purchasing Power Parity (PPP) valid?<br>
            ✦ Are real exchange rates mean-reverting?<br>
            ✦ Is the adjustment symmetric or asymmetric?
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Why STR for Exchange Rates?</p>
            <p class="golden-text">
            Traditional linear models often fail to reject unit roots in real exchange rates. 
            <strong>Potential reasons for nonlinearities</strong> (Taylor, 2006):
            </p>
            <ul class="golden-text">
                <li>Transport costs, tariffs, non-tariff barriers (transaction costs)</li>
                <li>Heterogeneous agents in forex market (micro-structural)</li>
                <li>Official intervention in forex market</li>
                <li>Non-constant equilibrium from productivity differentials</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<h4 style="color: #5c4a1f;">Key Studies</h4>', unsafe_allow_html=True)

        studies_fx = [
            {
                "authors": "Sarno & Taylor (2002)",
                "finding": "Four major real dollar exchange rates show increasing mean reversion with deviation size",
                "model": "STAR"
            },
            {
                "authors": "Taylor, Peel & Sarno (2001)",
                "finding": "Fastest adjustment when transaction costs and nonlinearities present; shorter half-lives than linear models",
                "model": "ESTAR"
            },
            {
                "authors": "Paya, Venetis & Peel (2003)",
                "finding": "Real exchange rates show symmetric, nonlinear adjustment; much shorter shock half-lives",
                "model": "ESTAR"
            },
            {
                "authors": "Kilian & Taylor (2003)",
                "finding": "Evidence of exchange rate predictability at 2-3 year horizons",
                "model": "ESTAR"
            },
            {
                "authors": "Arghyrou, Boinet & Martin (2005)",
                "finding": "Central European countries: nonlinear, asymmetric short-run dynamics; speed depends on deviation size and sign",
                "model": "STR"
            }
        ]

        for study in studies_fx:
            st.markdown(f"""
            <div class="golden-box" style="margin: 0.5rem 0; padding: 0.8rem;">
                <p class="golden-text" style="margin: 0;">
                <strong>{study['authors']}</strong> ({study['model']}): {study['finding']}
                </p>
            </div>
            """, unsafe_allow_html=True)

    with tab2:
        st.markdown('<h3 class="subsection-header">Phillips Curve & Okun\'s Law</h3>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="golden-box">
                <p class="golden-label">Nonlinear Phillips Curve</p>
                <p class="golden-text">
                <strong>Key Finding:</strong> Output-inflation relationship is often <em>convex</em>:<br>
                ✦ Positive output deviations are more inflationary<br>
                ✦ Negative deviations are less disinflationary<br>
                ✦ Implies asymmetric optimal monetary policy
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="golden-box">
                <p class="golden-text">
                <strong>Studies:</strong><br>
                ✦ <em>Dolado, Ramon & Naveira (2005)</em>: Optimal policy also nonlinear with convex Phillips curve<br>
                ✦ <em>Schaling (2004)</em>: Convex Phillips curve model<br>
                ✦ <em>Corrado & Holly (2003)</em>: Piecewise linear rules to approximate nonlinear optimal policy<br>
                ✦ <em>Huh (2002)</em>: Output costs of disinflation vary with economy state
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="golden-box">
                <p class="golden-label">Nonlinear Okun's Law</p>
                <p class="golden-text">
                <strong>Traditional Okun's Law:</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.latex(r"""
            u - u^* = -a \cdot \frac{X - X^*}{X^*}
            """)

            st.markdown("""
            <div class="golden-box">
                <p class="golden-text">
                <strong>Nonlinear Extension:</strong><br>
                ✦ <em>Cuaresma (2003)</em>: Linear specification rejected for US; Okun coefficient higher in expansions<br>
                ✦ <em>Mayes & Viren (2002)</em>: EU/OECD countries show asymmetric unemployment-output relationship<br>
                ✦ High unemployment has limited effect pulling inflation down<br>
                ✦ Low unemployment drives inflation up more effectively
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Okun's Law Example from the paper
        st.markdown('<h4 style="color: #5c4a1f;">Illustration: Nonlinear Okun\'s Law for Germany</h4>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box-highlight">
            <p class="golden-text">
            <strong>Kavkler & Böhm (2005)</strong> applied STR to German quarterly data (1969-2000), 
            including the reunification period. Key findings:
            </p>
            <ul class="golden-text">
                <li>ESTAR model selected (transition variable: Δu<sub>t-1</sub>)</li>
                <li>Threshold parameter c ≈ 0.11 (close to zero)</li>
                <li>Two extreme regimes: linear for small Δu, nonlinear otherwise</li>
                <li>R² improved from 0.63 (linear) to 0.73 (STR)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.latex(r"""
        \Delta u_t = -0.042 \cdot gap + \left[-0.174 + 0.040 \cdot gap^2 - 0.238 \cdot u_{t-1} - 0.588 \cdot \Delta u_{t-4}\right] \cdot G
        """)

        st.latex(r"""
        G = 1 - \exp\left(-1.27(\Delta u_{t-1} - 0.114)^2\right)
        """)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong>Interpretation:</strong> Major changes in transition function coincide with sharp rises in unemployment:
            </p>
            <ul class="golden-text">
                <li><strong>1970s</strong>: Oil shocks</li>
                <li><strong>1980s</strong>: Restrictive monetary policy (Germany and US)</li>
                <li><strong>1990-1995</strong>: German reunification</li>
            </ul>
            <p class="golden-text">
            Labour market rigidities (centralized bargaining, low mobility, high firing protection) caused asymmetric 
            interactions between shocks and institutions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        st.markdown('<h3 class="subsection-header">Nonlinear Money Demand</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong>Theoretical Motivation:</strong><br>
            Transaction costs and menu costs imply nonlinear functional forms for aggregate money demand, 
            characterized by smooth adjustment toward long-run equilibrium.
            </p>
        </div>
        """, unsafe_allow_html=True)

        studies_money = [
            {
                "authors": "Chen & Wu (2005)",
                "finding": "Deviations from equilibrium money demand follow ESTAR process: mean-reverting outside a range, unit root inside",
                "period": "Various"
            },
            {
                "authors": "Sarno, Taylor & Peel (2003)",
                "finding": "Nonlinear ECM stable over 1869-1997; faster adjustment for larger deviations",
                "period": "US 1869-1997"
            },
            {
                "authors": "Sarno (1999)",
                "finding": "Stable narrow money demand model using ESTR; smooth adjustment to equilibrium",
                "period": "Italy 1861-1991"
            }
        ]

        for study in studies_money:
            st.markdown(f"""
            <div class="golden-box" style="margin: 0.5rem 0; padding: 0.8rem;">
                <p class="golden-text" style="margin: 0;">
                <strong>{study['authors']}</strong> ({study['period']}): {study['finding']}
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-label">Common Feature: ESTAR with ECM</p>
            <p class="golden-text">
            The transition variable is typically the <strong>lagged equilibrium error</strong> from a 
            cointegrating relationship. Larger deviations from equilibrium trigger faster adjustment.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        st.markdown('<h3 class="subsection-header">Business Cycle Analysis</h3>', unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box">
            <p class="golden-text">
            <strong>Why STR for Business Cycles?</strong><br>
            ✦ Recessions are typically short and sharp<br>
            ✦ Expansions are longer and gradual<br>
            ✦ Asymmetric behavior requires nonlinear modeling<br>
            ✦ Different sectors may experience different timing
            </p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="golden-box">
                <p class="golden-label">Fok et al. (2005a) - Manufacturing Sectors</p>
                <p class="golden-text">
                ✦ 19 US manufacturing sectors<br>
                ✦ Interest rate as transition variable<br>
                ✦ Two-level panel STAR model<br>
                ✦ Conditional expectations align with NBER recession dates<br>
                ✦ Superior out-of-sample predictions vs. univariate STR
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="golden-box">
                <p class="golden-label">Fok et al. (2005b) - State-Level Data</p>
                <p class="golden-text">
                ✦ US state coincidence indices<br>
                ✦ Multi-level panel STR forecasting<br>
                ✦ Panel STR outperforms aggregate STR<br>
                ✦ Disaggregated data captures industry-specific nonlinear dynamics<br>
                ✦ Better business cycle forecasts
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="golden-box-highlight">
            <p class="golden-text">
            <strong>Key Insight:</strong> Forecasting business cycles using disaggregated panel data with nonlinear 
            dynamics outperforms forecasts based on aggregate time series alone.
            </p>
        </div>
        """, unsafe_allow_html=True)


def show_references():
    """Display references and bibliography"""
    st.markdown('<h2 class="section-header">References & Bibliography</h2>', unsafe_allow_html=True)

    references = [
        {
            "category": "Foundational STAR Papers",
            "refs": [
                "Teräsvirta, T. (1994). Specification, Estimation, and Evaluation of Smooth Transition Autoregressive Models. *Journal of the American Statistical Association*, 89(425), 208-218.",
                "Teräsvirta, T. (1998). Modelling Economic Relationships with Smooth Transition Regression. In *Handbook of Applied Economic Statistics*. Marcel Dekker: New York, pp. 507-522.",
                "Luukkonen, R., Saikkonen, P., & Teräsvirta, T. (1988). Testing Linearity Against Smooth Transition Autoregressive Models. *Biometrika*, 75(3), 491-499.",
                "Granger, C. W. J., & Teräsvirta, T. (1993). *Modelling Non-linear Economic Relationships*. Oxford University Press.",
                "van Dijk, D., Teräsvirta, T., & Franses, P. H. (2002). Smooth Transition Autoregressive Models — A Survey of Recent Developments. *Econometric Reviews*, 21(1), 1-47.",
                "Eitrheim, O., & Teräsvirta, T. (1996). Testing the Adequacy of Smooth Transition Autoregressive Models. *Journal of Econometrics*, 74, 59-76.",
                "Lin, C.F., & Teräsvirta, T. (1994). Testing the Constancy of Regression Parameters Against Continuous Structural Change. *Journal of Econometrics*, 6, 211-228."
            ]
        },
        {
            "category": "Threshold Models (TAR/MTAR)",
            "refs": [
                "Tong, H. (1978). On a Threshold Model. In *Pattern Recognition and Signal Processing*. Sijthoff & Noordhoff.",
                "Tong, H., & Lim, K. S. (1980). Threshold Autoregression, Limit Cycles and Cyclical Data. *Journal of the Royal Statistical Society: Series B*, 42(3), 245-292.",
                "Enders, W., & Granger, C. W. J. (1998). Unit-Root Tests and Asymmetric Adjustment with an Example Using the Term Structure of Interest Rates. *Journal of Business & Economic Statistics*, 16(3), 304-311.",
                "Enders, W., & Siklos, P. L. (2001). Cointegration and Threshold Adjustment. *Journal of Business & Economic Statistics*, 19(2), 166-176.",
                "Hansen, B. E. (1999). Threshold Effects in Non-Dynamic Panels. *Journal of Econometrics*, 93, 345-368.",
                "Hansen, B. E. (2000). Sample Splitting and Threshold Estimation. *Econometrica*, 68(3), 575-603.",
                "Tsay, R.S. (1998). Testing and Modeling Multivariate Threshold Models. *Journal of the American Statistical Association*, 93, 1188-1202."
            ]
        },
        {
            "category": "Panel STR & Vector STAR",
            "refs": [
                "González, A., Teräsvirta, T., & van Dijk, D. (2005). Panel Smooth Transition Regression Models. SSE/EFI Working Paper Series in Economics and Finance No. 604.",
                "Fok, D., van Dijk, D., & Franses, P. H. (2005a). A Multi-Level Panel STAR Model for US Manufacturing Sectors. *Journal of Applied Econometrics*, 20(6), 811-827.",
                "Fok, D., van Dijk, D., & Franses, P. H. (2005b). Forecasting Aggregates Using Panels of Nonlinear Time Series. *International Journal of Forecasting*, 21(4), 785-794.",
                "Anderson, H. M., & Vahid, F. (1998). Testing Multiple Equation Systems for Common Nonlinear Components. *Journal of Econometrics*, 84, 1-36.",
                "Weise, C.L. (1999). The Asymmetric Effects of Monetary Policy: A Nonlinear Vector Autoregression Approach. *Journal of Money, Credit and Banking*, 31, 85-108.",
                "van Dijk, D. (2001). *Smooth Transition Models: Extensions and Outlier Robust Inference*. Tinbergen Institute: Amsterdam.",
                "Camacho, M. (2004). Vector Smooth Transition Regression Models for US GDP and the Composite Index of Leading Indicators. *Journal of Forecasting*, 23, 173-196."
            ]
        },
        {
            "category": "Exchange Rate Applications",
            "refs": [
                "Sarno, L., & Taylor, M. P. (2002). Purchasing Power Parity and the Real Exchange Rate. *IMF Staff Papers*, 49, 65-105.",
                "Taylor, M. P., Peel, D. A., & Sarno, L. (2001). Nonlinear Mean-Reversion in Real Exchange Rates: Toward a Solution to the Purchasing Power Parity Puzzles. *International Economic Review*, 42(4), 1015-1042.",
                "Taylor, M. P. (2006). Real Exchange Rates and Purchasing Power Parity: Mean-Reversion in Economic Thought. *Applied Financial Economics*, 16(1/2), 1-17.",
                "Kilian, L., & Taylor, M. P. (2003). Why is it so Difficult to Beat the Random Walk of Exchange Rates? *Journal of International Economics*, 60(1), 85-107.",
                "Paya, I., Venetis, I. A., & Peel, D. A. (2003). Further Evidence on PPP Adjustment Speeds: The Case of Effective Real Exchange Rates and the EMS. *Oxford Bulletin of Economics and Statistics*, 65(4), 421-437.",
                "Leon, H., & Najarian, S. (2005). Asymmetric Adjustment and Nonlinear Dynamics of Real Exchange Rates. *International Journal of Finance & Economics*, 10(1), 15-39.",
                "Arghyrou, M. G., Boinet, V., & Martin, C. (2005). Beyond Purchasing Power Parity: Nominal Exchange Rates, Output Shocks and Non-Linear/Asymmetric Adjustment in Central Europe. *Money Macro and Finance Research Group Conference*, Paper No. 35."
            ]
        },
        {
            "category": "Phillips Curve, Okun's Law & Money Demand",
            "refs": [
                "Dolado, J. J., Ramon, M. D., & Naveira, M. (2005). Are Monetary-Policy Reaction Functions Asymmetric? The Role of Nonlinearity in the Phillips Curve. *European Economic Review*, 49, 485-503.",
                "Schaling, E. (2004). The Nonlinear Phillips Curve and Inflation Forecast Targeting: Symmetric versus Asymmetric Monetary Policy Rules. *Journal of Money, Credit, and Banking*, 36, 361-386.",
                "Corrado, L., & Holly, S. (2003). Nonlinear Phillips Curves, Mixing Feedback Rules and the Distribution of Inflation and Output. *Journal of Economic Dynamics and Control*, 28, 467-492.",
                "Huh, H.S. (2002). Estimating Asymmetric Output Cost of Lowering Inflation for Australia. *Southern Economic Journal*, 68, 600-616.",
                "Cuaresma, J.C. (2003). Okun's Law Revisited. *Oxford Bulletin of Economics and Statistics*, 65, 439-451.",
                "Mayes, D.G., & Viren, M. (2002). Asymmetry and the Problem of Aggregation in the Euro Area. *Empirica*, 29, 47-73.",
                "Kavkler, A., & Böhm, B. (2005). Nonlinear Okun's Law: A Smooth Transition Regression Approach. *Proceedings of 4th International Symposium Economy & Business*.",
                "Chen, S.L., & Wu, J.L. (2005). Long-run Money Demand Revisited: Evidence from a Non-linear Approach. *Journal of International Money and Finance*, 24, 19-37.",
                "Sarno, L., Taylor, M.P., & Peel, D.A. (2003). Nonlinear Equilibrium Correction in US Real Money Balances, 1869-1997. *Journal of Money, Credit, and Banking*, 35, 787-799.",
                "Sarno, L. (1999). Adjustment Costs and Nonlinear Dynamics in the Demand for Money: Italy, 1861-1991. *International Journal of Finance and Economics*, 4, 155-177."
            ]
        },
        {
            "category": "Additional Applications",
            "refs": [
                "Johansen, S. (2002). Industry-Specific Wages: Evidence from Panel STR. *Econometrics Journal*, 117 Industries Study.",
                "Legrenzi, G., & Milas, C. (2004). Non-linear Real Exchange Rate Effects in the UK Labour Market. Keele University Working Paper.",
                "Böhm, B. (2001). Structural Change in the Austrian Inflation Process. In G. Chaloupek et al. (eds.). *Ökonomie in Theorie und Praxis*, Berlin: Springer Verlag, pp. 31-46.",
                "Sögner, L., & Stiassny, A. (2002). An Analysis on the Structural Stability of the Okun's Law - a Cross-Country Study. *Applied Economics*, 14, 1775-1787.",
                "Boucher, C. (2007). Asymmetric Adjustment of Stock Prices to Their Fundamental Value and the Predictability of US Stock Returns. *Economics Letters*, 95(3), 339-347.",
                "Skalin, J., & Teräsvirta, T. (1999). Another Look at Swedish Business Cycles, 1861-1988. *Journal of Applied Econometrics*, 14(4), 359-378."
            ]
        }
    ]

    for category in references:
        st.markdown(f'<h3 class="subsection-header">{category["category"]}</h3>', unsafe_allow_html=True)

        for ref in category["refs"]:
            st.markdown(f"""
            <div class="golden-box" style="margin: 0.5rem 0; padding: 1rem;">
                <p class="golden-text" style="margin: 0; font-size: 1rem;">{ref}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<h3 class="subsection-header">Software & Implementation</h3>', unsafe_allow_html=True)

    st.markdown("""
    <div class="golden-box">
        <p class="golden-text">
        <strong>R Packages:</strong><br>
        ✦ <code>tsDyn</code> - Nonlinear time series models including STAR<br>
        ✦ <code>starvars</code> - Vector STAR models<br>
        ✦ <code>tseries</code> - Teräsvirta's neural network test<br><br>
        
        <strong>Python Libraries:</strong><br>
        ✦ <code>statsmodels</code> - General time series tools<br>
        ✦ <code>scipy</code> - Optimization routines for NLS<br>
        ✦ <code>arch</code> - ARCH effects testing<br><br>
        
        <strong>Other Software:</strong><br>
        ✦ JMulTi - Java-based multivariate time series analysis<br>
        ✦ OxMetrics - Comprehensive econometric package
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Footer
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align: center; padding: 2rem 0;">
        <p style="font-family: 'Cinzel', serif; color: #d4af37; font-size: 1.2rem;">
            ⚜️ Smooth Transition Models Application ⚜️
        </p>
        <p style="font-family: 'Cormorant Garamond', serif; color: #c5a028; font-size: 0.9rem;">
            Developed for Econometric Research & Education
        </p>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RUN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
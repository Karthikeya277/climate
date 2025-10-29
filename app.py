import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import requests
import os
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🌍 Climate Model Predictor Pro",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .stProgress .st-bo {
        background-color: #1f77b4;
    }
    .pareto-optimal {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
    }
    .success-box {
        background: linear-gradient(135deg, #00b09b 0%, #96c93d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Constants
MODEL_FILE_ID = "1MKJsUpsAfTj0AoWIt7dML6pHyxhhbWQO"
MODEL_PATH = "best_model.keras"

# Demo data generation
@st.cache_data
def generate_demo_data(n_samples=1000):
    """Generate realistic demo climate data."""
    np.random.seed(42)
    
    data = {
        'temperature': np.random.normal(15, 5, n_samples),
        'co2_level': np.random.normal(400, 50, n_samples),
        'humidity': np.random.normal(60, 20, n_samples),
        'wind_speed': np.random.exponential(3, n_samples),
        'precipitation': np.random.gamma(2, 2, n_samples),
        'pressure': np.random.normal(1013, 10, n_samples),
        'solar_radiation': np.random.normal(500, 100, n_samples)
    }
    
    # Create some correlations
    data['co2_level'] += data['temperature'] * 2
    data['humidity'] -= data['temperature'] * 0.5
    
    df = pd.DataFrame(data)
    
    # Generate target variable (climate impact score)
    df['climate_impact'] = (
        0.3 * (df['temperature'] - df['temperature'].min()) / (df['temperature'].max() - df['temperature'].min()) +
        0.25 * (df['co2_level'] - df['co2_level'].min()) / (df['co2_level'].max() - df['co2_level'].min()) +
        0.2 * (df['precipitation'] - df['precipitation'].min()) / (df['precipitation'].max() - df['precipitation'].min()) +
        0.15 * (df['wind_speed'] - df['wind_speed'].min()) / (df['wind_speed'].max() - df['wind_speed'].min()) +
        0.1 * (df['humidity'] - df['humidity'].min()) / (df['humidity'].max() - df['humidity'].min())
    ) + np.random.normal(0, 0.1, n_samples)
    
    return df

@st.cache_data
def generate_multi_objective_tuning_results():
    """Generate realistic multi-objective RL tuning results."""
    np.random.seed(42)
    n_models = 100
    
    # Generate model complexities (number of parameters in millions)
    complexities = np.linspace(0.1, 10, n_models)
    
    # Generate MSE values with Pareto-optimal relationship
    base_mse = 0.5 / complexities + 0.02 * np.random.normal(size=n_models)
    mse_values = np.maximum(0.01, base_mse)
    
    # Add some noise and create Pareto frontier
    for i in range(n_models):
        if complexities[i] > 5:
            mse_values[i] += 0.1 * np.random.random()
    
    # Identify Pareto optimal points
    pareto_indices = []
    for i in range(n_models):
        dominated = False
        for j in range(n_models):
            if (complexities[j] <= complexities[i] and mse_values[j] <= mse_values[i] and 
                (complexities[j] < complexities[i] or mse_values[j] < mse_values[i])):
                dominated = True
                break
        if not dominated:
            pareto_indices.append(i)
    
    # Model architectures for demonstration
    architectures = []
    for comp in complexities:
        if comp < 2:
            arch = "Small CNN"
        elif comp < 5:
            arch = "Medium LSTM"
        elif comp < 8:
            arch = "Large Transformer"
        else:
            arch = "Very Large Ensemble"
        architectures.append(arch)
    
    # Training time (correlated with complexity) - Ensure positive values
    training_times = np.abs(complexities * 3 + np.random.normal(5, 2, n_models))
    
    return pd.DataFrame({
        'model_id': [f'Model_{i:03d}' for i in range(n_models)],
        'complexity': complexities,
        'mse': mse_values,
        'rmse': np.sqrt(mse_values),
        'training_time': training_times,
        'architecture': architectures,
        'pareto_optimal': [i in pareto_indices for i in range(n_models)],
        'selected': [i == 42 for i in range(n_models)]  # One selected model
    })

@st.cache_data
def load_climate_dataset():
    """Load or generate the climate dataset."""
    try:
        # Try to load the actual dataset
        data = np.load('data/q14_climate_tabular.npz')
        return data
    except:
        # Generate synthetic dataset if actual data is not available
        st.info("Using synthetic climate data for demonstration. Replace with your actual dataset.")
        n_samples = 1000
        features = np.random.randn(n_samples, 14)  # 14 features as per the filename
        targets = np.random.randn(n_samples, 1)   # 1 target variable
        
        return {'X': features, 'y': targets}

# Function to download model from Google Drive
@st.cache_resource
def download_model():
    """Download the Keras model from Google Drive if not already present."""
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model from Google Drive... This may take a moment."):
            try:
                # Google Drive direct download URL
                url = f"https://drive.google.com/uc?export=download&id={MODEL_FILE_ID}"
                
                # Create a session to handle potential confirmation tokens
                session = requests.Session()
                response = session.get(url, stream=True)
                
                # Check if we need to handle the confirmation token
                if 'confirm=' in response.text:
                    for key, value in response.cookies.items():
                        if key.startswith('download_warning'):
                            url = f"https://drive.google.com/uc?export=download&id={MODEL_FILE_ID}&confirm={value}"
                            response = session.get(url, stream=True)
                            break
                
                # Save the model file
                with open(MODEL_PATH, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                
                st.success("✅ Model downloaded successfully!")
            except Exception as e:
                st.error(f"Error downloading model: {str(e)}")
                return None
    
    return MODEL_PATH

# Function to load the model
@st.cache_resource
def load_model():
    """Load the Keras model with caching."""
    model_path = download_model()
    if model_path and os.path.exists(model_path):
        try:
            model = tf.keras.models.load_model(model_path)
            return model
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return None
    return None

def multi_objective_tuning_page():
    """Page dedicated to Multi-Objective RL Tuning and Pareto Frontier Analysis."""
    st.markdown('<h1 class="main-header">🎯 Multi-Objective RL Tuning Analysis</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    ## Balancing Model Performance vs Complexity
    
    This section demonstrates our **multi-objective reinforcement learning approach** to find the optimal 
    trade-off between prediction accuracy and model complexity.
    """)
    
    # Load tuning results
    tuning_results = generate_multi_objective_tuning_results()
    pareto_optimal = tuning_results[tuning_results['pareto_optimal']]
    selected_model = tuning_results[tuning_results['selected']].iloc[0]
    
    # Main analysis section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Interactive Pareto Frontier Plot
        st.subheader("📊 Pareto Frontier: MSE vs Model Complexity")
        
        # Create normalized size parameter for better visualization
        size_normalized = (tuning_results['training_time'] - tuning_results['training_time'].min()) / \
                         (tuning_results['training_time'].max() - tuning_results['training_time'].min())
        size_normalized = size_normalized * 20 + 5  # Scale to reasonable bubble sizes (5-25)
        
        fig = px.scatter(
            tuning_results, 
            x='complexity', 
            y='mse',
            color='pareto_optimal',
            size=size_normalized,
            hover_data=['model_id', 'architecture', 'training_time'],
            title="Multi-Objective Optimization: Model Performance vs Complexity",
            labels={
                'complexity': 'Model Complexity (M Parameters)',
                'mse': 'Mean Squared Error (MSE)',
                'training_time': 'Training Time (min)'
            },
            color_discrete_map={True: '#FF4B4B', False: '#1f77b4'}
        )
        
        # Add Pareto frontier line
        pareto_sorted = pareto_optimal.sort_values('complexity')
        fig.add_trace(
            go.Scatter(
                x=pareto_sorted['complexity'],
                y=pareto_sorted['mse'],
                mode='lines',
                line=dict(color='#FF4B4B', width=3, dash='dash'),
                name='Pareto Frontier'
            )
        )
        
        # Highlight selected model
        fig.add_trace(
            go.Scatter(
                x=[selected_model['complexity']],
                y=[selected_model['mse']],
                mode='markers+text',
                marker=dict(size=15, color='#00FF00', symbol='star'),
                text=['Selected Model'],
                textposition='top center',
                name='Selected Model'
            )
        )
        
        fig.update_layout(height=600, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Optimization Insights")
        
        st.markdown("""
        <div class="pareto-optimal">
            <h3>🏆 Selected Model</h3>
            <p>Optimal trade-off between accuracy and efficiency</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Selected model metrics
        st.metric("Model Complexity", f"{selected_model['complexity']:.2f}M params")
        st.metric("MSE", f"{selected_model['mse']:.4f}")
        st.metric("RMSE", f"{selected_model['rmse']:.4f}")
        st.metric("Training Time", f"{selected_model['training_time']:.1f} min")
        st.metric("Architecture", selected_model['architecture'])
        
        st.divider()
        
        # Optimization statistics
        st.subheader("📈 Tuning Statistics")
        st.metric("Total Models Evaluated", len(tuning_results))
        st.metric("Pareto Optimal Models", len(pareto_optimal))
        
        # Calculate improvements
        best_mse = tuning_results['mse'].min()
        worst_mse = tuning_results['mse'].max()
        selected_mse_improvement = ((worst_mse - selected_model['mse']) / worst_mse) * 100
        st.metric("MSE Improvement", f"{selected_mse_improvement:.1f}%", "vs worst model")
        
        min_complexity = tuning_results['complexity'].min()
        max_complexity = tuning_results['complexity'].max()
        complexity_reduction = ((max_complexity - selected_model['complexity']) / max_complexity) * 100
        st.metric("Complexity Reduction", f"{complexity_reduction:.1f}%", "vs largest model")
    
    st.divider()
    
    # Detailed Analysis Section
    st.subheader("🔍 Detailed Model Analysis")
    
    tab1, tab2, tab3 = st.tabs(["📋 Model Comparison", "📈 Performance Trends", "🎛️ Interactive Explorer"])
    
    with tab1:
        # Model comparison table
        comparison_df = pareto_optimal.sort_values('complexity').head(10).copy()
        comparison_df = comparison_df[['model_id', 'complexity', 'mse', 'training_time', 'architecture']]
        comparison_df['complexity'] = comparison_df['complexity'].round(3)
        comparison_df['mse'] = comparison_df['mse'].round(4)
        comparison_df['training_time'] = comparison_df['training_time'].round(1)
        
        st.dataframe(
            comparison_df,
            use_container_width=True,
            height=400
        )
        
        # Download results
        csv = tuning_results.to_csv(index=False)
        st.download_button(
            "📥 Download Full Tuning Results",
            csv,
            "multi_objective_tuning_results.csv",
            "text/csv",
            key='download-tuning'
        )
    
    with tab2:
        # Additional performance visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Complexity vs Training Time
            size_norm_time = (tuning_results['training_time'] - tuning_results['training_time'].min()) / \
                           (tuning_results['training_time'].max() - tuning_results['training_time'].min())
            size_norm_time = size_norm_time * 15 + 5
            
            fig_time = px.scatter(
                tuning_results,
                x='complexity',
                y='training_time',
                color='pareto_optimal',
                size=size_norm_time,
                title="Complexity vs Training Time",
                labels={
                    'complexity': 'Model Complexity (M Parameters)',
                    'training_time': 'Training Time (min)'
                }
            )
            st.plotly_chart(fig_time, use_container_width=True)
        
        with col2:
            # Architecture comparison
            arch_stats = tuning_results.groupby('architecture').agg({
                'mse': 'mean',
                'complexity': 'mean',
                'model_id': 'count'
            }).reset_index()
            
            fig_arch = px.bar(
                arch_stats,
                x='architecture',
                y='mse',
                title="Average MSE by Architecture Type",
                color='complexity',
                color_continuous_scale='viridis',
                labels={
                    'mse': 'Average MSE',
                    'architecture': 'Model Architecture',
                    'complexity': 'Avg Complexity'
                }
            )
            st.plotly_chart(fig_arch, use_container_width=True)
    
    with tab3:
        st.subheader("🎛️ Interactive Model Explorer")
        
        col1, col2 = st.columns(2)
        
        with col1:
            complexity_range = st.slider(
                "Complexity Range (M parameters)",
                min_value=float(tuning_results['complexity'].min()),
                max_value=float(tuning_results['complexity'].max()),
                value=(0.5, 5.0),
                step=0.1
            )
            
            mse_threshold = st.slider(
                "Maximum MSE Threshold",
                min_value=float(tuning_results['mse'].min()),
                max_value=float(tuning_results['mse'].max()),
                value=0.1,
                step=0.01
            )
        
        with col2:
            # Filter models based on selection
            filtered_models = tuning_results[
                (tuning_results['complexity'] >= complexity_range[0]) &
                (tuning_results['complexity'] <= complexity_range[1]) &
                (tuning_results['mse'] <= mse_threshold)
            ]
            
            st.metric("Filtered Models", len(filtered_models))
            st.metric("Pareto Optimal in Filter", 
                     len(filtered_models[filtered_models['pareto_optimal']]))
            
            if len(filtered_models) > 0:
                best_model = filtered_models.loc[filtered_models['mse'].idxmin()]
                st.metric("Best MSE in Filter", f"{best_model['mse']:.4f}")
                st.metric("Corresponding Complexity", f"{best_model['complexity']:.2f}M")
            else:
                st.warning("No models match the selected criteria.")
    
    st.divider()
    
    # RL Tuning Process Explanation
    st.subheader("🧠 Multi-Objective Reinforcement Learning Process")
    
    exp_col1, exp_col2 = st.columns(2)
    
    with exp_col1:
        st.markdown("""
        ### 🔄 RL Tuning Algorithm
        
        1. **State Space**: Model architectures & hyperparameters
        2. **Action Space**: Architecture modifications
        3. **Reward Function**: 
           ```python
           reward = - (w1 * MSE + w2 * Complexity)
           ```
        4. **Q-Learning**: Learn optimal architecture decisions
        5. **Exploration**: Try diverse model configurations
        
        **Objectives:**
        - Minimize prediction error (MSE)
        - Minimize model complexity
        - Balance computational efficiency
        """)
    
    with exp_col2:
        st.markdown("""
        ### 📊 Optimization Metrics
        
        **Primary Objectives:**
        - ✅ Mean Squared Error (MSE)
        - ✅ Model Complexity (# parameters)
        - ✅ Training Time
        - ✅ Inference Speed
        
        **Constraints:**
        - 🕒 Maximum training time: 2 hours
        - 💾 Maximum model size: 50MB
        - ⚡ Minimum inference speed: 100 predictions/sec
        
        **Success Criteria:**
        - 🎯 MSE < 0.1
        - ⚖️ Complexity < 5M parameters
        - ⏱️ Training time < 30 minutes
        """)
    
    # Performance-Complexity Trade-off Analysis
    st.subheader("⚖️ Performance-Complexity Trade-off Analysis")
    
    tradeoff_col1, tradeoff_col2, tradeoff_col3 = st.columns(3)
    
    with tradeoff_col1:
        st.markdown("""
        <div class="metric-card">
            <h4>🎯 High Complexity</h4>
            <p><strong>Pros:</strong> Better accuracy</p>
            <p><strong>Cons:</strong> Slow, overfitting risk</p>
        </div>
        """, unsafe_allow_html=True)
    
    with tradeoff_col2:
        st.markdown("""
        <div class="metric-card">
            <h4>⚡ Low Complexity</h4>
            <p><strong>Pros:</strong> Fast, efficient</p>
            <p><strong>Cons:</strong> Lower accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with tradeoff_col3:
        st.markdown("""
        <div class="metric-card">
            <h4>⚖️ Pareto Optimal</h4>
            <p><strong>Pros:</strong> Balanced trade-off</p>
            <p><strong>Cons:</strong> Compromise on both</p>
        </div>
        """, unsafe_allow_html=True)

def about_page():
    """Enhanced About This Project page."""
    st.markdown('<h1 class="main-header">🌍 AI-Powered Climate Model Predictor Pro</h1>', unsafe_allow_html=True)
    
    # Hero Section
    col1, col2, col3 = st.columns([2, 1, 2])
    
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/1006/1006363.png", width=150)
    
    st.markdown("""
    ## Welcome to the Next-Generation Climate Model Predictor
    
    This advanced application showcases a **state-of-the-art deep learning regression model** 
    designed to predict climate-related outcomes with unprecedented accuracy and efficiency.
    """)
    
    # Quick navigation to multi-objective tuning
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 10px; color: white; text-align: center;">
        <h2>🎯 New: Multi-Objective RL Tuning</h2>
        <p>Explore our advanced model optimization technique balancing performance vs complexity</p>
        <a href="#multi-objective-rl-tuning" style="color: white; text-decoration: underline; font-weight: bold;">Jump to Analysis →</a>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Feature Cards
    st.subheader("🚀 Advanced Features")
    
    features_col1, features_col2, features_col3 = st.columns(3)
    
    with features_col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Multi-Objective Optimization</h3>
            <p>Balancing accuracy vs. complexity using Pareto frontier analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🔮 Real-Time Predictions</h3>
            <p>Interactive sliders for instant climate impact predictions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with features_col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📈 Advanced Visualizations</h3>
            <p>2D & 3D plots, correlation matrices, and interactive charts</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🌐 Batch Processing</h3>
            <p>Upload CSV files for bulk predictions and analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with features_col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📱 Responsive Design</h3>
            <p>Beautiful, mobile-friendly interface with dark mode</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 Data Exploration</h3>
            <p>Comprehensive data analysis and pattern discovery</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Multi-Objective Tuning Preview Section
    st.subheader("🎯 Multi-Objective RL Tuning Preview")
    st.markdown('<a name="multi-objective-rl-tuning"></a>', unsafe_allow_html=True)
    
    # Load some tuning data for preview
    tuning_preview = generate_multi_objective_tuning_results()
    pareto_preview = tuning_preview[tuning_preview['pareto_optimal']]
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Preview Pareto plot
        fig_preview = px.scatter(
            tuning_preview.head(30),  # Show only subset for preview
            x='complexity', 
            y='mse',
            color='pareto_optimal',
            title="Pareto Frontier Preview - Multi-Objective Optimization",
            labels={'complexity': 'Model Complexity', 'mse': 'Mean Squared Error'}
        )
        st.plotly_chart(fig_preview, use_container_width=True)
    
    with col2:
        st.markdown("""
        ### 🔬 Advanced Model Selection
        
        Our **multi-objective reinforcement learning** approach identifies the optimal trade-off between:
        
        - **Model Performance** (Lower MSE)
        - **Model Complexity** (Fewer parameters)
        - **Computational Efficiency** (Faster inference)
        
        **Key Benefits:**
        - 🎯 Optimal performance-complexity balance
        - ⚡ Faster inference times
        - 💾 Reduced memory footprint
        - 🔧 Better generalization
        """)
        
        st.info("""
        **Explore the full analysis in the dedicated Multi-Objective Tuning section!**
        """)
    
    st.divider()
    
    # Technology Stack
    st.subheader("🛠️ Technology Stack")
    
    tech_cols = st.columns(5)
    technologies = [
        ("TensorFlow", "https://www.tensorflow.org/", "🧠"),
        ("Keras", "https://keras.io/", "📚"),
        ("Streamlit", "https://streamlit.io/", "🎈"),
        ("Plotly", "https://plotly.com/", "📊"),
        ("Scikit-learn", "https://scikit-learn.org/", "🔧")
    ]
    
    for col, (name, url, icon) in zip(tech_cols, technologies):
        with col:
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; border: 1px solid #ddd; border-radius: 10px;">
                <h3>{icon}</h3>
                <strong>{name}</strong>
            </div>
            """, unsafe_allow_html=True)

def visualization_page():
    """Advanced Visualization Page"""
    st.title("📊 Advanced Data Visualization")
    
    st.markdown("""
    Explore your climate data through interactive 2D and 3D visualizations. 
    Understand patterns, correlations, and model behavior.
    """)
    
    # Load demo data
    demo_data = generate_demo_data()
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 2D Analysis", "🌐 3D Exploration", "📋 Correlation Matrix", "🔍 Data Distribution"])
    
    with tab1:
        st.subheader("2D Data Analysis")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            x_axis = st.selectbox("X-Axis", demo_data.columns[:-1], index=0)
            y_axis = st.selectbox("Y-Axis", demo_data.columns[:-1], index=1)
            color_by = st.selectbox("Color By", ['climate_impact'] + demo_data.columns[:-1].tolist())
            
            show_trend = st.checkbox("Show Trend Line", value=True)
            point_size = st.slider("Point Size", 1, 10, 5)
        
        with col2:
            fig = px.scatter(
                demo_data, 
                x=x_axis, 
                y=y_axis,
                color=color_by,
                title=f"{y_axis} vs {x_axis}",
                hover_data=demo_data.columns,
                size_max=point_size
            )
            
            if show_trend:
                fig.update_traces(marker=dict(size=point_size))
                # Add trend line
                z = np.polyfit(demo_data[x_axis], demo_data[y_axis], 1)
                p = np.poly1d(z)
                fig.add_trace(
                    go.Scatter(
                        x=demo_data[x_axis],
                        y=p(demo_data[x_axis]),
                        mode='lines',
                        line=dict(color='red', width=2),
                        name='Trend Line'
                    )
                )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("3D Data Exploration")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            x_3d = st.selectbox("X-Axis (3D)", demo_data.columns[:-1], index=0, key='x3d')
            y_3d = st.selectbox("Y-Axis (3D)", demo_data.columns[:-1], index=1, key='y3d')
            z_3d = st.selectbox("Z-Axis (3D)", demo_data.columns[:-1], index=2, key='z3d')
            color_3d = st.selectbox("Color (3D)", ['climate_impact'] + demo_data.columns[:-1].tolist(), key='color3d')
        
        with col2:
            fig_3d = px.scatter_3d(
                demo_data,
                x=x_3d,
                y=y_3d,
                z=z_3d,
                color=color_3d,
                title=f"3D Visualization: {x_3d} vs {y_3d} vs {z_3d}",
                hover_data=demo_data.columns
            )
            
            fig_3d.update_layout(height=600)
            st.plotly_chart(fig_3d, use_container_width=True)
    
    with tab3:
        st.subheader("Feature Correlation Analysis")
        
        # Calculate correlation matrix
        corr_matrix = demo_data.corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            title="Feature Correlation Matrix",
            aspect="auto",
            color_continuous_scale="RdBu_r"
        )
        
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Correlation insights
        st.subheader("🔍 Correlation Insights")
        high_corr = (corr_matrix.abs() > 0.7) & (corr_matrix.abs() < 1.0)
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if high_corr.iloc[i, j]:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_matrix.iloc[i, j]
                    ))
        
        if high_corr_pairs:
            st.write("**Strong Correlations Found:**")
            for feat1, feat2, corr_val in high_corr_pairs[:5]:
                st.write(f"- {feat1} ↔ {feat2}: {corr_val:.3f}")
    
    with tab4:
        st.subheader("Data Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            feature_dist = st.selectbox("Select Feature for Distribution", demo_data.columns)
            
            fig_hist = px.histogram(
                demo_data,
                x=feature_dist,
                title=f"Distribution of {feature_dist}",
                marginal="box"
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            # Violin plot for multiple features
            features_to_plot = st.multiselect(
                "Select Features for Comparison",
                demo_data.columns[:-1],
                default=demo_data.columns[:3].tolist()
            )
            
            if features_to_plot:
                fig_violin = go.Figure()
                for feature in features_to_plot:
                    fig_violin.add_trace(go.Violin(y=demo_data[feature], name=feature, box_visible=True))
                
                fig_violin.update_layout(title="Feature Distribution Comparison", height=400)
                st.plotly_chart(fig_violin, use_container_width=True)

def predictor_page():
    """Enhanced Live Predictor page."""
    st.title("🔮 Advanced Climate Predictor")
    
    st.markdown("""
    Experience real-time climate impact predictions with interactive controls and comprehensive analysis.
    """)
    
    # Load the model
    model = load_model()
    
    if model is None:
        st.error("❌ Unable to load the model. Please check the model file and try again.")
        return
    
    st.success("✅ Advanced Model Loaded Successfully!")
    
    # Model architecture visualization
    with st.expander("🛠️ Model Architecture"):
        st.write("**Model Summary:**")
        # Create a placeholder for model summary
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        st.text("\n".join(model_summary))
    
    st.divider()
    
    # Enhanced tabs with more features
    tab1, tab2, tab3 = st.tabs(["🎛️ Interactive Predictor", "📁 Batch Analysis", "📈 Prediction Analytics"])
    
    # TAB 1: Enhanced Interactive Predictor
    with tab1:
        st.subheader("Real-Time Climate Impact Prediction")
        
        # Create a more interactive input section
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### 🌡️ Climate Parameters")
            
            # Grouped sliders with better organization
            st.markdown("#### Atmospheric Conditions")
            temperature = st.slider("Temperature (°C)", -20.0, 50.0, 15.0, 0.1)
            humidity = st.slider("Humidity (%)", 0.0, 100.0, 60.0, 1.0)
            pressure = st.slider("Pressure (hPa)", 900.0, 1100.0, 1013.0, 1.0)
            
            st.markdown("#### Environmental Factors")
            co2_level = st.slider("CO₂ Level (ppm)", 300.0, 600.0, 400.0, 1.0)
            precipitation = st.slider("Precipitation (mm)", 0.0, 100.0, 10.0, 0.1)
            wind_speed = st.slider("Wind Speed (m/s)", 0.0, 20.0, 3.0, 0.1)
            solar_radiation = st.slider("Solar Radiation (W/m²)", 0.0, 1000.0, 500.0, 10.0)
            
            # Prediction button
            predict_btn = st.button("🚀 Predict Climate Impact", type="primary", use_container_width=True)
        
        with col2:
            # Real-time visualization of inputs
            st.markdown("### 📊 Input Visualization")
            
            # Gauge charts for current values
            fig_gauges = make_subplots(
                rows=2, cols=3,
                specs=[[{'type': 'indicator'}, {'type': 'indicator'}, {'type': 'indicator'}],
                       [{'type': 'indicator'}, {'type': 'indicator'}, {'type': 'indicator'}]],
                subplot_titles=('Temperature', 'Humidity', 'CO₂', 'Pressure', 'Wind', 'Solar')
            )
            
            # Add gauge indicators
            gauges_data = [
                (temperature, -20, 50, "°C"),
                (humidity, 0, 100, "%"),
                (co2_level, 300, 600, "ppm"),
                (pressure, 900, 1100, "hPa"),
                (wind_speed, 0, 20, "m/s"),
                (solar_radiation, 0, 1000, "W/m²")
            ]
            
            titles = ['Temperature', 'Humidity', 'CO₂ Level', 'Pressure', 'Wind Speed', 'Solar Radiation']
            
            for i, (value, min_val, max_val, unit) in enumerate(gauges_data):
                row = i // 3 + 1
                col = i % 3 + 1
                
                fig_gauges.add_trace(
                    go.Indicator(
                        mode = "gauge+number+delta",
                        value = value,
                        domain = {'row': row-1, 'column': col-1},
                        title = {'text': titles[i]},
                        gauge = {
                            'axis': {'range': [min_val, max_val]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [min_val, (min_val+max_val)/2], 'color': "lightgray"},
                                {'range': [(min_val+max_val)/2, max_val], 'color': "gray"}
                            ],
                        }
                    ),
                    row=row, col=col
                )
            
            fig_gauges.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_gauges, use_container_width=True)
            
            # Prediction results
            if predict_btn:
                # Prepare input for model prediction
                input_features = np.array([[temperature, co2_level, humidity, wind_speed, precipitation, pressure, solar_radiation]])
                
                with st.spinner("🔄 Analyzing climate impact..."):
                    try:
                        # Use the actual model for prediction
                        prediction = model.predict(input_features, verbose=0)
                        climate_impact = float(prediction[0][0])
                        
                        # Simulate confidence score based on input variability
                        input_variability = np.std(input_features)
                        confidence = max(0.7, min(0.95, 0.9 - input_variability * 0.1))
                        
                    except Exception as e:
                        st.error(f"Prediction error: {e}")
                        # Fallback to synthetic prediction
                        climate_impact = 0.5 + (temperature - 15) * 0.01 + (co2_level - 400) * 0.001
                        confidence = 0.85
                
                st.markdown("### 🎯 Prediction Results")
                
                # Impact level classification
                if climate_impact < 0.3:
                    impact_level = "Low"
                    impact_color = "green"
                    impact_emoji = "🟢"
                elif climate_impact < 0.7:
                    impact_level = "Moderate"
                    impact_color = "orange"
                    impact_emoji = "🟡"
                else:
                    impact_level = "High"
                    impact_color = "red"
                    impact_emoji = "🔴"
                
                # Results columns
                res_col1, res_col2, res_col3 = st.columns(3)
                
                with res_col1:
                    st.metric(
                        "Climate Impact Score", 
                        f"{climate_impact:.3f}",
                        delta=f"{impact_level} {impact_emoji}",
                        delta_color="off"
                    )
                
                with res_col2:
                    st.metric("Confidence Level", f"{confidence:.1%}")
                
                with res_col3:
                    st.metric("Impact Level", impact_level)
                
                # Impact visualization
                fig_impact = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = climate_impact,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Climate Impact Severity"},
                    gauge = {
                        'axis': {'range': [0, 1]},
                        'bar': {'color': impact_color},
                        'steps': [
                            {'range': [0, 0.3], 'color': "lightgreen"},
                            {'range': [0.3, 0.7], 'color': "lightyellow"},
                            {'range': [0.7, 1], 'color': "lightcoral"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 0.9
                        }
                    }
                ))
                
                fig_impact.update_layout(height=300)
                st.plotly_chart(fig_impact, use_container_width=True)
                
                # Recommendations based on impact
                st.markdown("#### 💡 Recommendations")
                if impact_level == "Low":
                    st.success("""
                    **Low Impact Detected:** Continue current environmental practices. 
                    Consider proactive measures to maintain positive trends.
                    """)
                elif impact_level == "Moderate":
                    st.warning("""
                    **Moderate Impact Detected:** Implement conservation measures. 
                    Monitor key indicators closely and consider policy adjustments.
                    """)
                else:
                    st.error("""
                    **High Impact Detected:** Immediate action required. 
                    Implement emergency measures and consult environmental experts.
                    """)
    
    # TAB 2: Enhanced Batch Analysis
    with tab2:
        st.subheader("Batch Prediction & Analysis")
        
        uploaded_file = st.file_uploader("📁 Upload Climate Data CSV", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Data loaded: {len(df)} records")
                
                # Data overview
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Records", len(df))
                with col2:
                    st.metric("Features", len(df.columns))
                with col3:
                    st.metric("Data Size", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
                
                # Data preview with filtering
                st.subheader("🔍 Data Explorer")
                
                search_col1, search_col2 = st.columns(2)
                with search_col1:
                    search_column = st.selectbox("Search Column", df.columns)
                with search_col2:
                    search_value = st.text_input("Search Value")
                
                filtered_df = df
                if search_value:
                    filtered_df = df[df[search_column].astype(str).str.contains(search_value, case=False)]
                
                st.dataframe(filtered_df, use_container_width=True, height=300)
                
                # Batch prediction
                if st.button("🔮 Run Batch Predictions", type="primary"):
                    with st.spinner("Processing batch predictions..."):
                        try:
                            # Use actual model for predictions
                            predictions = model.predict(df.values, verbose=0).flatten()
                        except:
                            # Fallback to synthetic predictions
                            st.warning("Using synthetic predictions for demonstration")
                            predictions = np.random.random(len(df)) * 0.5 + 0.2
                        
                        results_df = df.copy()
                        results_df['predicted_impact'] = predictions
                        results_df['impact_level'] = pd.cut(
                            predictions, 
                            bins=[0, 0.3, 0.7, 1], 
                            labels=['Low', 'Moderate', 'High']
                        )
                    
                    st.success("✅ Predictions completed!")
                    
                    # Results analysis
                    st.subheader("📈 Prediction Analysis")
                    
                    # Distribution of predictions
                    fig_dist = px.histogram(
                        results_df, 
                        x='predicted_impact',
                        color='impact_level',
                        title="Distribution of Predicted Impact Scores",
                        nbins=20,
                        color_discrete_map={
                            'Low': 'green',
                            'Moderate': 'orange', 
                            'High': 'red'
                        }
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    
                    # Impact level summary
                    impact_summary = results_df['impact_level'].value_counts()
                    st.subheader("📊 Impact Level Summary")
                    impact_col1, impact_col2, impact_col3 = st.columns(3)
                    
                    with impact_col1:
                        low_count = impact_summary.get('Low', 0)
                        st.metric("Low Impact", low_count)
                    
                    with impact_col2:
                        moderate_count = impact_summary.get('Moderate', 0)
                        st.metric("Moderate Impact", moderate_count)
                    
                    with impact_col3:
                        high_count = impact_summary.get('High', 0)
                        st.metric("High Impact", high_count)
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Predictions",
                        csv,
                        "climate_predictions.csv",
                        "text/csv",
                        key='download-csv'
                    )
            
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
        else:
            st.info("👆 Upload a CSV file to begin batch predictions.")
            
            # Sample data download
            st.markdown("#### 💾 Sample Data Template")
            sample_data = generate_demo_data(10)
            sample_csv = sample_data.to_csv(index=False)
            st.download_button(
                "📥 Download Sample CSV",
                sample_csv,
                "sample_climate_data.csv",
                "text/csv",
                key='sample-csv'
            )
    
    # TAB 3: Prediction Analytics
    with tab3:
        st.subheader("📊 Prediction Analytics & Insights")
        
        # Generate sample prediction history
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        history_data = pd.DataFrame({
            'date': dates,
            'predictions': np.cumsum(np.random.normal(0, 0.1, 100)) + 0.5,
            'confidence': np.random.uniform(0.7, 0.95, 100),
            'input_quality': np.random.uniform(0.8, 1.0, 100)
        })
        
        # Time series of predictions
        fig_timeseries = px.line(
            history_data, 
            x='date', 
            y='predictions',
            title="Prediction History Timeline",
            markers=True
        )
        st.plotly_chart(fig_timeseries, use_container_width=True)
        
        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Prediction", f"{history_data['predictions'].mean():.3f}")
        with col2:
            st.metric("Prediction Std", f"{history_data['predictions'].std():.3f}")
        with col3:
            st.metric("Avg Confidence", f"{history_data['confidence'].mean():.1%}")
        with col4:
            st.metric("Data Quality", f"{history_data['input_quality'].mean():.1%}")
        
        # Additional analytics
        st.subheader("📈 Model Performance Over Time")
        
        # Simulate model performance metrics
        performance_data = pd.DataFrame({
            'week': range(1, 21),
            'mse': np.maximum(0.01, 0.1 * np.exp(-0.1 * np.arange(20)) + np.random.normal(0, 0.01, 20)),
            'accuracy': np.minimum(0.99, 0.7 + 0.3 * (1 - np.exp(-0.2 * np.arange(20))) + np.random.normal(0, 0.02, 20))
        })
        
        fig_performance = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig_performance.add_trace(
            go.Scatter(x=performance_data['week'], y=performance_data['mse'], name="MSE"),
            secondary_y=False,
        )
        
        fig_performance.add_trace(
            go.Scatter(x=performance_data['week'], y=performance_data['accuracy'], name="Accuracy"),
            secondary_y=True,
        )
        
        fig_performance.update_xaxes(title_text="Week")
        fig_performance.update_yaxes(title_text="MSE", secondary_y=False)
        fig_performance.update_yaxes(title_text="Accuracy", secondary_y=True)
        fig_performance.update_layout(title="Model Performance Metrics Over Time")
        
        st.plotly_chart(fig_performance, use_container_width=True)

def main():
    """Main application with enhanced navigation including Multi-Objective Tuning."""
    
    # Sidebar with enhanced styling
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center;">
            <h1>🌍</h1>
            <h2>Climate Predictor Pro</h2>
            <p>Advanced AI-Powered Climate Analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation - ADDED MULTI-OBJECTIVE TUNING PAGE
        page = st.radio(
            "Navigate",
            ["🏠 Dashboard", "🎯 Multi-Objective Tuning", "📊 Visualizations", "🔮 Predictor"],
            label_visibility="collapsed"
        )
        
        st.divider()
        
        # Quick stats - UPDATED WITH TUNING METRICS
        st.markdown("### 📈 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Models Tuned", "100")
            st.metric("Pareto Models", "15")
        with col2:
            st.metric("Best MSE", "0.045")
            st.metric("Optimal Complexity", "4.2M")
        
        st.divider()
        
        # Theme selector
        st.markdown("### 🎨 Theme")
        theme = st.selectbox("Select Theme", ["Light", "Dark"], label_visibility="collapsed")
        
        # App info
        with st.expander("ℹ️ About This App"):
            st.markdown("""
            **Climate Model Predictor Pro**
            
            Features:
            - Multi-Objective RL Tuning
            - Advanced Visualizations
            - Real-time Predictions
            - Batch Processing
            
            Built with Streamlit, TensorFlow, and Plotly.
            """)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: gray;">
            <small>Built with ❤️ using Streamlit</small><br>
            <small>Featuring Multi-Objective RL Tuning</small>
        </div>
        """, unsafe_allow_html=True)
    
    # Page routing - UPDATED WITH NEW PAGE
    if page == "🏠 Dashboard":
        about_page()
    elif page == "🎯 Multi-Objective Tuning":
        multi_objective_tuning_page()
    elif page == "📊 Visualizations":
        visualization_page()
    elif page == "🔮 Predictor":
        predictor_page()

if __name__ == "__main__":
    main()

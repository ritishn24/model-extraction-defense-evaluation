#!/usr/bin/env python3
"""
Interactive Web Dashboard for Model Extraction Defence Evaluation.

Run with:
    streamlit run dashboard.py

"""

import os
import time
import torch
import pandas as pd
import numpy as np
import streamlit as st
import torchvision.transforms as transforms
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

# ══════════════════════════════════════════════════════════════════════════════
# Page configuration
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Model Extraction Defence Evaluation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Import project modules
# ══════════════════════════════════════════════════════════════════════════════
try:
    from victim import VictimModel, build_victim_model, DEVICE
    from data_loader import (
        get_data_loaders,
        get_subset_loader,
        CIFAR10_CLASSES,
        IMAGENET_MEAN,
        IMAGENET_STD,
    )
    from attack import run_attack, ATTACK_REGISTRY, build_substitute_model, train_substitute
    from defenses import get_all_defenses, get_defense_by_name
    from threat_model import ThreatConfig, QueryExecutor
    from evaluate import compute_all_metrics
    IMPORTS_OK = True
except ImportError as e:
    IMPORTS_OK = False
    IMPORT_ERROR = str(e)


# ══════════════════════════════════════════════════════════════════════════════
# Cached loaders
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_victim_model(arch: str = "resnet50"):
    """Load and cache the victim model."""
    # A single victim architecture is used throughout the study (Section 3.2.8),
    # so ResNet-50 is the only checkpoint this app expects.
    checkpoint_path = f"models/victim_{'resnet50' if arch == 'resnet50' else arch}.pth"
    
    if not os.path.exists(checkpoint_path):
        return None, f"Checkpoint not found: {checkpoint_path}"
    
    model = build_victim_model(arch, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
    model.eval()
    victim = VictimModel(model)
    return victim, None


@st.cache_resource
def load_data():
    """Load and cache CIFAR-10 data."""
    loaders = get_data_loaders(batch_size=64)
    return loaders["train"], loaders["test"]


@st.cache_data
def get_victim_accuracy(_victim, _test_loader, arch_name: str):
    """Compute victim accuracy (cached by arch_name)."""
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in _test_loader:
            images = images.to(DEVICE)
            probs = _victim.query(images)
            preds = probs.argmax(dim=1).cpu()  # Move to CPU for comparison
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════════════════
# Results-file access
#
# experiments/results holds two kinds of CSV. The experiment matrix files carry
# one row per (attack, defence, budget, substitute) cell. The others are
# purpose-built summaries with completely different columns: the learning curve
# (budget, fidelity), the utility tables (defence, top1_acc, ...) and the seed
# comparison (fidelity_seed42, fidelity_seed43, ...). The analysis pages can only
# filter and chart the matrix files, so they are separated here rather than
# assuming every CSV in the folder has the same shape.
# ══════════════════════════════════════════════════════════════════════════════
RESULTS_DIR = "experiments/results"

EXPERIMENT_COLUMNS = {
    "attack", "defense", "budget", "substitute_arch",
    "fidelity", "substitute_accuracy", "protection_score",
}


@st.cache_data
def list_experiment_csvs():
    """Split the results directory into matrix files and everything else.

    Returns
    -------
    (usable, other)
        ``usable`` is a list of filenames carrying the full experiment schema.
        ``other`` is a list of ``(filename, reason)`` pairs explaining why a file
        was set aside, so nothing is silently hidden from the user.
    """
    if not os.path.isdir(RESULTS_DIR):
        return [], []

    usable, other = [], []
    for name in sorted(os.listdir(RESULTS_DIR)):
        if not name.endswith(".csv"):
            continue
        try:
            cols = set(pd.read_csv(os.path.join(RESULTS_DIR, name), nrows=1).columns)
        except Exception as exc:
            other.append((name, f"could not be read ({exc})"))
            continue
        missing = EXPERIMENT_COLUMNS - cols
        if missing:
            other.append((name, "no " + ", ".join(sorted(missing))))
        else:
            usable.append(name)
    return usable, other


@st.cache_data
def load_baseline_fidelity(selected_name: str):
    """Per-cell no-defence fidelity for the selected results file.

    The baseline must be matched cell by cell on (attack, budget, substitute
    architecture). A single pooled average is meaningless here, because the
    undefended fidelity ranges from about 10% for random-query attacks to about
    72% for Knockoff Nets with the larger substitute.

    The defended runs and the no-defence runs are stored in separate files, so
    the baseline is taken from whichever source keeps it on the same run:

    1. the no-defence rows inside the selected file, if it has any;
    2. otherwise its companion file, ``*_with_defense*`` -> ``*_no_defense*``;
    3. otherwise nothing, and the page says so instead of inventing a number.

    Returns
    -------
    (mapping, source_description)
    """
    path = os.path.join(RESULTS_DIR, selected_name)
    if not os.path.exists(path):
        return {}, "no baseline source found"

    df = pd.read_csv(path)
    own = df[df["defense"] == "none"] if "defense" in df.columns else pd.DataFrame()

    if len(own) > 0:
        src, where = own, f"the no-defence rows inside {selected_name}"
    else:
        companion = selected_name.replace("with_defense", "no_defense")
        cpath = os.path.join(RESULTS_DIR, companion)
        if companion != selected_name and os.path.exists(cpath):
            cdf = pd.read_csv(cpath)
            src = cdf[cdf["defense"] == "none"] if "defense" in cdf.columns else pd.DataFrame()
            where = companion
        else:
            src, where = pd.DataFrame(), "no baseline source found"

    if len(src) == 0:
        return {}, where

    grouped = src.groupby(["attack", "budget", "substitute_arch"])["fidelity"].mean()
    return {k: float(v) for k, v in grouped.items()}, where


@st.cache_data
def load_main_matrix():
    """The main experiment matrix, on the primary seed only.

    Repeated-seed files carry a 'seed' column and are excluded. Averaging the
    primary run together with the seed-43 replication would produce figures that
    match neither, and that appear nowhere in the report: undefended fidelity
    would read 71.0% instead of 71.24%, and the 250-query protection score 0.782
    instead of 0.775.

    Returns None when no suitable file is present.
    """
    usable, _ = list_experiment_csvs()
    frames = []
    for name in usable:
        df = pd.read_csv(os.path.join(RESULTS_DIR, name))
        if "seed" in df.columns:
            continue
        frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def headline_numbers():
    """Key results read straight from the stored CSVs, for the Overview page.

    Everything here is read from disk rather than typed in, so the Overview page
    cannot drift away from the experiment output.
    """
    out = {}
    df = load_main_matrix()
    if df is None:
        return out

    # The strongest attacker configuration in the study.
    cell = df[
        (df["attack"] == "knockoff_nets")
        & (df["budget"] == 5000)
        & (df["substitute_arch"] == "mobilenetv3_small")
    ]
    undefended = cell[cell["defense"] == "none"]
    if len(undefended) > 0:
        out["undefended_fidelity"] = float(undefended["fidelity"].mean())
    if "victim_accuracy" in df.columns and df["victim_accuracy"].notna().any():
        out["victim_accuracy"] = float(df["victim_accuracy"].dropna().max())

    best = cell[cell["defense"] == "throttle_250"]
    if len(best) > 0:
        out["throttle250_fidelity"] = float(best["fidelity"].mean())
        out["throttle250_protection"] = float(best["protection_score"].mean())
    return out


@st.cache_data
def real_fidelity_drops():
    """Measured fidelity drop per defence, for the headline cell.

    Used so the Defence Demonstration page can quote figures taken from the
    results rather than numbers hardcoded in a string.
    """
    df = load_main_matrix()
    if df is None:
        return {}

    cell = df[
        (df["attack"] == "knockoff_nets")
        & (df["budget"] == 5000)
        & (df["substitute_arch"] == "mobilenetv3_small")
    ]
    base_rows = cell[cell["defense"] == "none"]
    if len(base_rows) == 0:
        return {}
    base = float(base_rows["fidelity"].mean())

    drops = {}
    for defence, g in cell.groupby("defense"):
        if defence == "none":
            continue
        drops[defence] = base - float(g["fidelity"].mean())
    return drops


def ensure_owner_defense_state() -> None:
    """Ensure server-side owner defense config exists in session state."""
    if "owner_defense_name" not in st.session_state:
        st.session_state.owner_defense_name = "none"
    if "owner_defense_fn" not in st.session_state:
        st.session_state.owner_defense_fn = get_defense_by_name(
            st.session_state.owner_defense_name
        )
    if "owner_victim_arch" not in st.session_state:
        st.session_state.owner_victim_arch = "resnet50"


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    """Render the sidebar navigation."""
    st.sidebar.title("🛡️ Model Extraction")
    st.sidebar.markdown("**Defence Evaluation Dashboard**")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigate to:",
        [
            "🏠 Overview",
            "🎯 Victim Model",
            "⚔️ Attack Demo",
            "🔒 Owner Settings",
            "🛡️ Defence Demo",
            "📊 Results Analysis",
            "📈 Visualizations",
        ],
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Info")
    st.sidebar.markdown(f"**Device:** `{DEVICE}`")
    st.sidebar.markdown(f"**PyTorch:** `{torch.__version__}`")
    if torch.cuda.is_available():
        st.sidebar.markdown(f"**GPU:** `{torch.cuda.get_device_name(0)}`")
    
    return page


# ══════════════════════════════════════════════════════════════════════════════
# Page: Overview
# ══════════════════════════════════════════════════════════════════════════════
def page_overview():
    """Render the overview page."""
    st.title("🛡️ Model Extraction Defence Evaluation")
    st.markdown("### MSc Advanced Computer Science (Data Analytics) Dissertation")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎯 The Problem")
        st.markdown("""
        Machine learning models deployed as APIs are vulnerable to 
        **model extraction attacks** where adversaries:
        
        1. Query the model with inputs
        2. Collect the output predictions
        3. Train a "substitute" model that mimics the original
        
        This threatens **intellectual property** and enables 
        **adversarial attacks**.
        """)
    
    with col2:
        st.markdown("### ⚔️ Attack Strategies")
        st.markdown("""
        We evaluate **3 attack strategies**:
        
        - **Random Query**: Query with random noise images
        - **Knockoff Nets**: Query with domain-relevant images
        - **Active Learning**: Iteratively select informative queries
        
        Using **2 substitute architectures**:
        - SmallCNN (~95K params)
        - MobileNetV3 (~1.5M params)
        """)
    
    with col3:
        st.markdown("### 🛡️ Defence Mechanisms")
        st.markdown("""
        We evaluate **3 proven-effective defences** (weak defences removed after empirical testing):
        
        1. 🟢 **Throttling** — Hard query limit; attacker gets uniform noise after budget exceeded
        2. 🟡 **Prediction Poisoning** — Randomly corrupt a fraction of returned probabilities
        3. 🟡 **Adaptive Noise** — Escalates noise level when suspicious query patterns detected
        """)
    
    st.markdown("---")
    
    # Pipeline diagram
    st.markdown("### 📐 Evaluation Pipeline")
    
    pipeline_fig = go.Figure()
    
    # Nodes
    nodes = ["Data\n(CIFAR-10)", "Victim\n(ResNet-50)", "Attacker\nQueries", 
             "Defence\nMechanism", "Substitute\nModel", "Metrics\nEvaluation"]
    x_pos = [0, 1, 2, 3, 4, 5]
    y_pos = [0, 0, 0, 0, 0, 0]
    
    pipeline_fig.add_trace(go.Scatter(
        x=x_pos, y=y_pos,
        mode='markers+text',
        marker=dict(size=60, color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6', '#1abc9c']),
        text=nodes,
        textposition='bottom center',
        textfont=dict(size=12),
    ))
    
    # Arrows
    for i in range(len(x_pos) - 1):
        pipeline_fig.add_annotation(
            x=x_pos[i+1] - 0.15, y=0,
            ax=x_pos[i] + 0.15, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.5,
            arrowwidth=2,
            arrowcolor="#666",
        )
    
    pipeline_fig.update_layout(
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=200,
        margin=dict(l=20, r=20, t=20, b=60),
    )
    
    st.plotly_chart(pipeline_fig, use_container_width=True)
    
    # Headline results, read from the stored CSVs so this section cannot drift
    # away from the experiment output.
    head = headline_numbers()
    if head:
        st.markdown("### 📌 Headline Results")
        st.caption(
            "Strongest attacker tested: Knockoff Nets, MobileNetV3-Small "
            "substitute, 5,000-query budget. Read live from "
            f"`{RESULTS_DIR}`."
        )
        h1, h2, h3, h4 = st.columns(4)
        if "victim_accuracy" in head:
            h1.metric("Victim accuracy", f"{head['victim_accuracy']:.2f}%",
                      help="Top-1 on the 10,000-image CIFAR-10 test set")
        if "undefended_fidelity" in head:
            h2.metric("Fidelity, no defence", f"{head['undefended_fidelity']:.1f}%",
                      help="How closely the stolen copy matches the victim when "
                           "the provider does nothing")
        if "throttle250_fidelity" in head:
            h3.metric("Fidelity, 250-query cap", f"{head['throttle250_fidelity']:.1f}%",
                      delta=f"{head['throttle250_fidelity'] - head['undefended_fidelity']:.1f} pp",
                      delta_color="inverse",
                      help="The strongest defence tested")
        if "throttle250_protection" in head:
            h4.metric("Protection score", f"{head['throttle250_protection']:.3f}",
                      help="0 means fully extracted, 1 means the stolen copy is "
                           "useless")
        st.markdown(
            "**In one line:** extraction works, and the cheapest defence is the "
            "most effective one. Capping query volume beats corrupting each "
            "answer, and it costs an ordinary low-volume user nothing."
        )
        st.markdown("---")

    # Key metrics
    st.markdown("### 📏 Evaluation Metrics")
    
    metrics_df = pd.DataFrame({
        "Metric": ["Fidelity", "Substitute Accuracy", "Protection Score", "Utility Cost"],
        "Description": [
            "% agreement between victim and substitute predictions",
            "Substitute model's accuracy on test set",
            "Reduction in extraction success due to the defence",
            "Accuracy loss for legitimate users due to the defence",
        ],
        "Goal": ["Lower = Better Defence", "Lower = Better Defence",
                 "Higher = Better Defence", "Lower = Better Defence"],
    })
    
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page: Victim Model
# ══════════════════════════════════════════════════════════════════════════════
def page_victim_model():
    """Render the victim model page."""
    st.title("🎯 Victim Model")
    st.markdown("The target model that attackers want to extract.")
    
    st.markdown("---")
    
    # Model selection
    col1, col2 = st.columns([1, 2])
    
    with col1:
        arch = st.selectbox(
            "Select Victim Architecture:",
            ["resnet50"],
            index=0,
        )
        
        st.markdown("### Model Details")
        st.markdown("""
        - **Architecture:** ResNet-50
        - **Backbone:** ImageNet-pretrained, **frozen** (~23.5M parameters, not trained here)
        - **Classifier head:** new, **trainable** (~20K parameters)
        - **Trained on:** CIFAR-10, head only
        - **Input:** images resized to 224x224
        """)
    
    with col2:
        # Load model and show accuracy
        with st.spinner("Loading victim model..."):
            victim, error = load_victim_model(arch)
        
        if error:
            st.error(error)
            st.info("Run `python victim.py` to train the victim model first.")
            return
        
        st.success(f"✅ Victim model loaded: `{arch}`")
        
        head = headline_numbers()
        reported = head.get("victim_accuracy")
        if reported is not None:
            st.metric("Reported test accuracy", f"{reported:.2f}%",
                      help="The figure recorded when the experiments were run, "
                           "and the one every table in the report is based on")

        # Compute accuracy
        if st.button("🔍 Compute Test Accuracy", type="primary"):
            with st.spinner("Evaluating on CIFAR-10 test set..."):
                _, test_loader = load_data()
                accuracy = get_victim_accuracy(victim, test_loader, arch)

            if reported is None:
                st.metric("Test Accuracy", f"{accuracy:.2f}%")
            else:
                st.metric(
                    "Test accuracy, measured now",
                    f"{accuracy:.2f}%",
                    delta=f"{accuracy - reported:+.2f} pp vs reported",
                    delta_color="off",
                )
                if abs(accuracy - reported) > 0.005:
                    n_images = abs(round((accuracy - reported) / 100.0 * 10000))
                    st.caption(
                        f"The live figure differs from the reported {reported:.2f}% "
                        f"by {abs(accuracy - reported):.2f} percentage points, which "
                        f"is {n_images} images out of 10,000, on identical weights "
                        "and the identical test split.\n\n"
                        "Cause: the experiments were run on the pinned environment "
                        "in `requirements.txt` (torch 2.1.0). This machine now has a "
                        "later PyTorch, whose Metal kernels produce very slightly "
                        "different floating-point results, which flips a handful of "
                        "predictions sitting close to a decision boundary.\n\n"
                        "This was checked rather than assumed: mixed precision is "
                        "disabled in `victim.py`, and running the whole test set in "
                        "full precision and in mixed precision gives the same "
                        "accuracy to the image, with zero disagreeing predictions. "
                        "So precision is not the explanation. The reported tables "
                        "are internally consistent because every run behind them "
                        "used one environment."
                    )
            
            # Show some predictions
            st.markdown("### Sample Predictions")
            
            cifar_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                            'dog', 'frog', 'horse', 'ship', 'truck']
            
            # Get a batch
            images, labels = next(iter(test_loader))
            images = images[:8].to(DEVICE)
            labels = labels[:8]
            
            with torch.no_grad():
                probs = victim.query(images)
                preds = probs.argmax(dim=1).cpu()
            
            # Display
            cols = st.columns(8)
            for i, col in enumerate(cols):
                with col:
                    pred_class = cifar_classes[preds[i]]
                    true_class = cifar_classes[labels[i]]
                    confidence = probs[i, preds[i]].item() * 100
                    
                    if preds[i] == labels[i]:
                        st.markdown(f"✅ **{pred_class}**")
                    else:
                        st.markdown(f"❌ **{pred_class}**")
                    st.caption(f"True: {true_class}")
                    st.caption(f"Conf: {confidence:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# Page: Attack Demo
# ══════════════════════════════════════════════════════════════════════════════
def page_attack_demo():
    """Render the attack demonstration page."""
    st.title("⚔️ Attack Demonstration")
    st.markdown("See how model extraction attacks work in real-time.")
    
    st.markdown("---")

    tab_auto, tab_manual = st.tabs(["Automatic Mode", "Manual Mode — query like a real attacker"])

    with tab_auto:
        ensure_owner_defense_state()

        # Configuration
        col1, col2, col3 = st.columns(3)

        with col1:
            attack_name = st.selectbox(
                "Select Attack:",
                ["random_query", "knockoff_nets", "active_learning"],
                format_func=lambda x: {
                    "random_query": "🎲 Random Query",
                    "knockoff_nets": "🔄 Knockoff Nets",
                    "active_learning": "🧠 Active Learning"
                }[x],
            )

        with col2:
            budget = st.select_slider(
                "Query Budget:",
                options=[100, 250, 500, 1000, 2500, 5000],
                value=500,
            )

        with col3:
            sub_arch = st.selectbox(
                "Substitute Architecture:",
                ["small_cnn", "mobilenetv3_small"],
                format_func=lambda x: {
                    "small_cnn": "SmallCNN (95K params)",
                    "mobilenetv3_small": "MobileNetV3 (1.5M params)",
                }[x],
            )

        selected_defense = st.session_state.owner_defense_name
        selected_victim_arch = st.session_state.owner_victim_arch
        st.caption(
            "Server defence is managed centrally in Owner Settings: "
            + ("none (baseline)" if selected_defense == "none" else selected_defense)
        )
        st.caption(f"Active victim architecture (Owner Settings): {selected_victim_arch}")

        # Attack description
        st.markdown("### Attack Strategy")
        descriptions = {
            "random_query": """
            **Random Query Attack** queries the victim with random noise images.
            This is the simplest attack but often ineffective because random noise
            doesn't carry meaningful class information.
            """,
            "knockoff_nets": """
            **Knockoff Nets Attack** queries the victim with real images from the
            same domain (CIFAR-10 test set). The soft probability outputs are used
            as training labels via knowledge distillation (temperature T=3.0).
            """,
            "active_learning": """
            **Active Learning Attack** iteratively selects the most informative
            queries using entropy-based uncertainty sampling. Samples where the
            substitute is most uncertain are prioritized for labeling.
            """,
        }
        st.info(descriptions[attack_name])

        st.caption(
            "Note on comparability: this demonstration trains the substitute for "
            "10 epochs so that it finishes in a reasonable time. The reported "
            "experiments use the full training schedule, so the fidelity shown "
            "here will usually be lower than the matching value in the "
            "results tables. Use this page to see the mechanism, and the Results "
            "Analysis page for the measured figures."
        )

        # Run attack
        if st.button("🚀 Launch Attack", type="primary"):
            # Load victim
            victim, error = load_victim_model(selected_victim_arch)
            if error:
                st.error(error)
                return

            _, test_loader = load_data()

            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Configure
            config = ThreatConfig(
                budget=budget,
                substitute_arch=sub_arch,
                victim_arch=selected_victim_arch,
            )

            status_text.text("🔄 Running attack...")

            # Time the attack
            start_time = time.time()

            try:
                defense_fn = get_defense_by_name(selected_defense)
                if defense_fn is not None and hasattr(defense_fn, "reset"):
                    defense_fn.reset()

                substitute, meta = run_attack(
                    attack_name,
                    victim,
                    config,
                    defense_fn=defense_fn,
                    sub_epochs=10,  # Reduced for demo
                )

                elapsed = time.time() - start_time
                progress_bar.progress(100)
                status_text.text("✅ Attack complete!")

                # Results
                st.markdown("### Attack Results")

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Queries Used", f"{meta.get('queries_used', budget):,}")
                with col2:
                    st.metric("Query Time", f"{meta.get('query_time_s', 0):.1f}s")
                with col3:
                    st.metric("Train Time", f"{meta.get('train_time_s', 0):.1f}s")
                with col4:
                    st.metric("Total Time", f"{elapsed:.1f}s")

                # Compute metrics
                st.markdown("### Extraction Quality")

                with st.spinner("Computing metrics..."):
                    # Load raw model for metrics
                    checkpoint_path = {
                        "resnet50": "models/victim_resnet50.pth",
                        "efficientnet_b0": "models/victim_efficientnet.pth",
                    }.get(selected_victim_arch, f"models/victim_{selected_victim_arch}.pth")

                    victim_model_raw = build_victim_model(selected_victim_arch, pretrained=False)
                    victim_model_raw.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
                    victim_model_raw.eval()

                    victim_baseline_acc = get_victim_accuracy(
                        victim,
                        test_loader,
                        selected_victim_arch,
                    )

                    metrics = compute_all_metrics(
                        victim=victim,
                        victim_model_raw=victim_model_raw,
                        substitute=substitute,
                        test_loader=test_loader,
                        query_budget=budget,
                        defense_fn=defense_fn,
                        victim_acc_baseline=victim_baseline_acc,
                    )

                col1, col2, col3 = st.columns(3)

                with col1:
                    fidelity = metrics['fidelity']
                    st.metric(
                        "Fidelity",
                        f"{fidelity:.1f}%",
                        help="Agreement between victim and substitute"
                    )
                    if fidelity > 70:
                        st.error("⚠️ High extraction success!")
                    elif fidelity > 50:
                        st.warning("⚡ Moderate extraction")
                    else:
                        st.success("✅ Low extraction")

                with col2:
                    sub_acc = metrics['substitute_accuracy']
                    st.metric(
                        "Substitute Accuracy",
                        f"{sub_acc:.1f}%",
                        help="Substitute model's standalone accuracy"
                    )

                with col3:
                    protection = metrics['protection_score']
                    st.metric(
                        "Protection Score",
                        f"{protection:.2f}",
                        help="0=fully extracted, 1=fully protected"
                    )

                st.caption(
                    "Defence: none (baseline)"
                    if selected_defense == "none"
                    else f"Defence: {selected_defense}"
                )

            except Exception as e:
                st.error(f"Attack failed: {e}")
                progress_bar.progress(0)
                status_text.text("❌ Attack failed")

    with tab_manual:
        st.markdown("### Manual Querying")
        st.caption("Query the victim API one image at a time and build attacker data automatically.")

        ensure_owner_defense_state()
        selected_victim_arch = st.session_state.owner_victim_arch
        st.caption(f"Active victim architecture (Owner Settings): {selected_victim_arch}")

        # Session state initialisation
        if "manual_query_images" not in st.session_state:
            st.session_state.manual_query_images = []
        if "manual_query_probs" not in st.session_state:
            st.session_state.manual_query_probs = []
        if "manual_query_log" not in st.session_state:
            st.session_state.manual_query_log = []
        if "manual_last_output" not in st.session_state:
            st.session_state.manual_last_output = None
        if "manual_last_pred_idx" not in st.session_state:
            st.session_state.manual_last_pred_idx = None
        if "manual_last_trained_count" not in st.session_state:
            st.session_state.manual_last_trained_count = 0
        if "manual_substitute" not in st.session_state:
            st.session_state.manual_substitute = None
        if "manual_latest_fidelity" not in st.session_state:
            st.session_state.manual_latest_fidelity = None

        # Controls
        c1, c2 = st.columns(2)

        with c1:
            source_mode = st.radio(
                "Image Source",
                ["CIFAR-10 test index", "Upload image"],
                horizontal=True,
            )

        with c2:
            manual_sub_arch = st.selectbox(
                "Substitute Architecture (auto-train)",
                ["small_cnn", "mobilenetv3_small"],
                format_func=lambda x: {
                    "small_cnn": "SmallCNN (95K params)",
                    "mobilenetv3_small": "MobileNetV3 (1.5M params)",
                }[x],
                key="manual_sub_arch",
            )

        query_image_tensor = None
        query_source_text = ""

        _, test_loader = load_data()
        test_dataset = test_loader.dataset

        if source_mode == "CIFAR-10 test index":
            max_idx = len(test_dataset) - 1
            idx = st.number_input(
                "Test image index",
                min_value=0,
                max_value=max_idx,
                value=0,
                step=1,
            )
            image_tensor, _ = test_dataset[int(idx)]
            query_image_tensor = image_tensor.unsqueeze(0)
            query_source_text = f"cifar_test[{int(idx)}]"
        else:
            uploaded = st.file_uploader(
                "Upload an image",
                type=["png", "jpg", "jpeg"],
                key="manual_upload",
            )
            if uploaded is not None:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Uploaded image", width=180)
                upload_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
                ])
                query_image_tensor = upload_transform(image).unsqueeze(0)
                query_source_text = uploaded.name

        b1, b2 = st.columns([2, 1])
        send_query = b1.button("📨 Send Query to Victim API", type="primary")
        clear_all = b2.button("🧹 Clear and start over")

        if clear_all:
            st.session_state.manual_query_images = []
            st.session_state.manual_query_probs = []
            st.session_state.manual_query_log = []
            st.session_state.manual_last_output = None
            st.session_state.manual_last_pred_idx = None
            st.session_state.manual_last_trained_count = 0
            st.session_state.manual_substitute = None
            st.session_state.manual_latest_fidelity = None
            if st.session_state.owner_defense_fn is not None and hasattr(st.session_state.owner_defense_fn, "reset"):
                st.session_state.owner_defense_fn.reset()
            st.success("Cleared. Start sending new queries.")

        if send_query:
            victim, error = load_victim_model(selected_victim_arch)
            if error:
                st.error(error)
                return

            if query_image_tensor is None:
                st.warning("Select a valid image source first.")
            else:
                with torch.no_grad():
                    probs = victim.query(query_image_tensor)

                defense_obj = st.session_state.owner_defense_fn
                if defense_obj is not None:
                    probs = defense_obj(probs)

                pred_idx = int(probs.argmax(dim=1).item())
                confidence = float(probs[0, pred_idx].item() * 100.0)
                query_no = len(st.session_state.manual_query_images) + 1

                # Store attacker data automatically
                st.session_state.manual_query_images.append(query_image_tensor.cpu())
                st.session_state.manual_query_probs.append(probs.cpu())
                st.session_state.manual_last_output = probs.squeeze(0).cpu().numpy()
                st.session_state.manual_last_pred_idx = pred_idx

                st.session_state.manual_query_log.append({
                    "query_no": query_no,
                    "source": query_source_text,
                    "returned_class": CIFAR10_CLASSES[pred_idx],
                    "confidence_%": round(confidence, 2),
                })

                st.success("Query sent and stored for substitute training.")

        # Show latest probability vector
        if st.session_state.manual_last_output is not None:
            st.markdown("### Latest Victim API Output")
            probs_arr = st.session_state.manual_last_output
            pred_idx = st.session_state.manual_last_pred_idx

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=list(CIFAR10_CLASSES),
                y=probs_arr,
                marker_color="#3498db",
            ))
            fig.update_layout(
                title="Returned probability vector (10 classes)",
                xaxis_title="Class",
                yaxis_title="Probability",
                yaxis=dict(range=[0, 1]),
                height=380,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.metric(
                "Attacker best guess",
                str(CIFAR10_CLASSES[pred_idx]),
                f"{probs_arr[pred_idx] * 100:.2f}% confidence",
            )

        # Train the substitute from the collected pairs.
        query_count = len(st.session_state.manual_query_images)
        st.markdown(f"### Collected Query Pairs: {query_count}")

        MIN_PAIRS = 20
        if query_count < MIN_PAIRS:
            st.caption(
                f"Send at least {MIN_PAIRS} queries to train a substitute. "
                f"{MIN_PAIRS - query_count} to go."
            )

        # Training is triggered explicitly rather than after every query. Each run
        # trains from scratch and then evaluates over the full 10,000-image test
        # set, so doing it on every click made the page slower the more it was used.
        train_now = st.button(
            "🧪 Train substitute on the collected pairs",
            type="primary",
            disabled=query_count < MIN_PAIRS,
        )

        if train_now:
            victim, error = load_victim_model(selected_victim_arch)
            if error:
                st.error(error)
                return

            _, manual_test_loader = load_data()

            with st.spinner(
                f"Training on {query_count} collected pairs, then measuring "
                "fidelity over the full test set..."
            ):
                substitute = build_substitute_model(manual_sub_arch)
                substitute = train_substitute(
                    substitute,
                    st.session_state.manual_query_images,
                    st.session_state.manual_query_probs,
                    epochs=8,
                    batch_size=32,
                )

                # Fidelity is defined in evaluate.py as agreement with the victim's
                # CLEAN predictions. The defence is what corrupted the attacker's
                # training data; it is not applied again at measurement time, or the
                # number would not be comparable with the reported results. Under a
                # throttle the victim would otherwise return uniform vectors here and
                # "fidelity" would collapse to agreement with a constant.
                total = 0
                agree = 0
                with torch.no_grad():
                    for eval_imgs, _ in manual_test_loader:
                        victim_preds = victim.query(eval_imgs).argmax(dim=1).cpu()

                        logits = substitute(eval_imgs.to(DEVICE, non_blocking=True))
                        sub_preds = logits.argmax(dim=1).cpu()

                        agree += (victim_preds == sub_preds).sum().item()
                        total += eval_imgs.size(0)

                fidelity = 100.0 * agree / total if total > 0 else 0.0
                st.session_state.manual_latest_fidelity = fidelity
                st.session_state.manual_substitute = substitute
                st.session_state.manual_last_trained_count = query_count

        if st.session_state.manual_latest_fidelity is not None:
            st.markdown("### Training Result")
            st.metric(
                "Substitute fidelity",
                f"{st.session_state.manual_latest_fidelity:.2f}%",
                help="Agreement between the victim's clean predictions and the "
                     "substitute's predictions over the 10,000-image test set. "
                     "This is the same definition used in the reported results.",
            )
            st.caption(
                f"Trained from {st.session_state.manual_last_trained_count} "
                "hand-sent queries. A few dozen queries is far below the volume "
                "needed for a workable copy, so a low number here is the expected "
                "result, and is the point the demonstration makes."
            )

        # Query log table
        st.markdown("### Query Log")
        if len(st.session_state.manual_query_log) == 0:
            st.caption("No queries yet.")
        else:
            log_df = pd.DataFrame(st.session_state.manual_query_log)
            visible_cols = ["query_no", "source", "returned_class", "confidence_%"]
            st.dataframe(log_df[visible_cols], use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page: Owner Settings
# ══════════════════════════════════════════════════════════════════════════════
def page_owner_settings():
    """Render the owner/server-side settings page."""
    st.title("🔒 Owner Settings")
    st.markdown("Configure server-side behaviour hidden from attackers.")
    st.markdown("---")

    ensure_owner_defense_state()

    st.info(
        "This setting represents the defence configured by the provider on the "
        "server. The attacker-facing pages never reveal which defence is active: "
        "they show only the returned probability vectors, which is exactly the "
        "information a black-box attacker would have."
    )
    st.caption(
        "Scope note: this separation is a teaching device for the demonstration, "
        "not an access-control mechanism. The app runs without authentication, so "
        "anyone who can reach the URL can open this page. It is intended to be run "
        "locally."
    )

    defenses = get_all_defenses()
    defense_names = [name for name, _ in defenses]
    defense_options = ["none"] + [d for d in defense_names if d != "none"]

    victim_arch_options = ["resnet50"]
    current_victim_arch = st.session_state.owner_victim_arch
    current_victim_idx = (
        victim_arch_options.index(current_victim_arch)
        if current_victim_arch in victim_arch_options else 0
    )

    selected_owner_victim_arch = st.selectbox(
        "Victim Architecture",
        victim_arch_options,
        index=current_victim_idx,
        format_func=lambda x: "ResNet-50",
        key="owner_victim_arch_select",
    )
    if selected_owner_victim_arch != st.session_state.owner_victim_arch:
        st.session_state.owner_victim_arch = selected_owner_victim_arch

    current = st.session_state.owner_defense_name
    current_idx = defense_options.index(current) if current in defense_options else 0

    selected_owner_defense = st.selectbox(
        "Server Defence",
        defense_options,
        index=current_idx,
        format_func=lambda x: "None" if x == "none" else x,
        key="owner_defense_select",
    )

    if selected_owner_defense != st.session_state.owner_defense_name:
        st.session_state.owner_defense_name = selected_owner_defense
        st.session_state.owner_defense_fn = get_defense_by_name(selected_owner_defense)
        if st.session_state.owner_defense_fn is not None and hasattr(st.session_state.owner_defense_fn, "reset"):
            st.session_state.owner_defense_fn.reset()

    st.success(
        "Active server defence: none (baseline)"
        if st.session_state.owner_defense_name == "none"
        else f"Active server defence: {st.session_state.owner_defense_name}"
    )
    st.success(f"Active victim architecture: {st.session_state.owner_victim_arch}")


# ══════════════════════════════════════════════════════════════════════════════
# Page: Defence Demo
# ══════════════════════════════════════════════════════════════════════════════
def page_defense_demo():
    """Render the defense demonstration page."""
    st.title("🛡️ Defence Demonstration")
    st.markdown("See how defences modify model outputs to hinder extraction.")
    
    st.markdown("---")
    
    # Defence selection
    defenses = get_all_defenses()
    defense_names = [name for name, _ in defenses]

    selected_defense = st.selectbox(
        "Select Defence:",
        defense_names,
        format_func=lambda x: x.replace("_", " ").title(),
    )

    defense_fn = get_defense_by_name(selected_defense)

    # How each defence works. The mechanism text is written to match the
    # implementation in defenses.py, and the fidelity drop is read from the
    # results rather than hardcoded, so neither can drift out of date.
    st.markdown("### How This Defence Works")

    mechanisms = {
        "none":
            "No defence applied. Raw probability outputs are returned to the "
            "attacker.",
        "throttle_250":
            "Allow only 250 queries in total. Every query after that returns a "
            "uniform vector instead of a real prediction.",
        "throttle_500":
            "Allow only 500 queries in total. Every query after that returns a "
            "uniform vector instead of a real prediction.",
        "throttle_1000":
            "Allow only 1,000 queries in total. Every query after that returns a "
            "uniform vector instead of a real prediction.",
        "poison_0.30":
            "For 30% of queries, chosen at random, return the true probabilities "
            "with their order randomly shuffled. The other 70% are returned "
            "untouched.",
        "poison_0.50":
            "For 50% of queries, chosen at random, return the true probabilities "
            "with their order randomly shuffled.",
        "adaptive_aggressive":
            "Add mild Gaussian noise to every response, then multiply the noise "
            "level once the client's cumulative query count passes a fixed "
            "threshold. Escalation is driven by a query counter, not by elapsed "
            "time, so the behaviour is reproducible across machines.",
    }

    st.info(mechanisms.get(selected_defense, "Defence mechanism"))

    # Show the live configuration straight off the defence object, so the page
    # always reflects how the defence is actually parameterised.
    if defense_fn is not None:
        cfg = {}
        for attr in ("max_queries", "poison_rate", "base_sigma",
                     "escalation_after", "escalation_factor", "max_sigma"):
            if hasattr(defense_fn, attr):
                cfg[attr] = getattr(defense_fn, attr)
        if cfg:
            st.caption(
                "Live configuration: "
                + ", ".join(f"`{k}={v}`" for k, v in cfg.items())
            )

    drops = real_fidelity_drops()
    if selected_defense in drops:
        st.caption(
            f"Measured effect: fidelity drop of {drops[selected_defense]:.1f} "
            "percentage points against the strongest attacker tested "
            "(Knockoff Nets, MobileNetV3-Small substitute, 5,000-query budget). "
            "The drop is smaller, and often zero, against attacks that were "
            "already failing without a defence."
        )
    
    # Visual demonstration
    st.markdown("### Visual Demonstration")
    
    # Create sample probability vector
    np.random.seed(42)
    original_probs = np.array([0.05, 0.02, 0.01, 0.82, 0.03, 0.02, 0.01, 0.02, 0.01, 0.01])
    original_probs = original_probs / original_probs.sum()  # Normalize
    
    # Apply defense
    if defense_fn is not None:
        probs_tensor = torch.tensor(original_probs, dtype=torch.float32).unsqueeze(0)
        defended_tensor = defense_fn(probs_tensor)
        defended_probs = defended_tensor.squeeze(0).numpy()
    else:
        defended_probs = original_probs
    
    # Plot comparison
    cifar_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                     'dog', 'frog', 'horse', 'ship', 'truck']
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Original Output", "After Defence"])
    
    fig.add_trace(
        go.Bar(x=cifar_classes, y=original_probs, marker_color='#e74c3c', name="Original"),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=cifar_classes, y=defended_probs, marker_color='#2ecc71', name="Defended"),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    fig.update_yaxes(range=[0, 1])
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Numerical comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Original Probabilities:**")
        orig_df = pd.DataFrame({
            "Class": cifar_classes,
            "Probability": [f"{p:.4f}" for p in original_probs],
        })
        st.dataframe(orig_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("**Defended Probabilities:**")
        def_df = pd.DataFrame({
            "Class": cifar_classes,
            "Probability": [f"{p:.4f}" for p in defended_probs],
        })
        st.dataframe(def_df, use_container_width=True, hide_index=True)
    
    # Impact analysis
    st.markdown("### Defence Impact")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pred_changed = np.argmax(original_probs) != np.argmax(defended_probs)
        if pred_changed:
            st.error("❌ Prediction Changed!")
        else:
            st.success("✅ Prediction Preserved")
    
    with col2:
        info_loss = np.sum(np.abs(original_probs - defended_probs))
        st.metric("Information Distortion", f"{info_loss:.3f}")
    
    with col3:
        entropy_orig = -np.sum(original_probs * np.log(original_probs + 1e-10))
        entropy_def = -np.sum(defended_probs * np.log(defended_probs + 1e-10))
        entropy_change = entropy_def - entropy_orig
        st.metric("Entropy Change", f"{entropy_change:+.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# Page: Results Analysis
# ══════════════════════════════════════════════════════════════════════════════
def page_results_analysis():
    """Render the results analysis page."""
    st.title("📊 Results Analysis")
    st.markdown("Analyse experiment results from CSV files.")
    
    st.markdown("---")
    
    if not os.path.exists(RESULTS_DIR):
        st.warning("No results directory found. Run `python evaluate.py` first.")
        return

    usable, other = list_experiment_csvs()

    if not usable:
        st.warning(
            "No experiment-matrix CSV files found in "
            f"`{RESULTS_DIR}`. Run `python evaluate.py` first."
        )
        st.markdown("### Columns this page needs")
        st.code(", ".join(sorted(EXPERIMENT_COLUMNS)))
        if other:
            st.markdown("### Files present but not usable here")
            st.dataframe(
                pd.DataFrame(other, columns=["file", "reason"]),
                use_container_width=True, hide_index=True,
            )
        return

    # File selection, restricted to files that actually carry the matrix schema.
    selected_file = st.selectbox("Select Results File:", usable)

    df = pd.read_csv(os.path.join(RESULTS_DIR, selected_file))

    st.success(f"✅ Loaded {len(df)} experiment results")

    if other:
        with st.expander(
            f"{len(other)} other CSV file(s) in this folder are not shown here"
        ):
            st.caption(
                "These are purpose-built summaries with different columns, so they "
                "cannot be filtered or charted on this page. They are used directly "
                "by the figures and tables in the report."
            )
            st.dataframe(
                pd.DataFrame(other, columns=["file", "reason"]),
                use_container_width=True, hide_index=True,
            )
    
    # Filters
    st.markdown("### Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        attacks = st.multiselect(
            "Attacks:",
            df['attack'].dropna().unique().tolist(),
            default=df['attack'].dropna().unique().tolist(),
        )
    
    with col2:
        if 'defense' in df.columns:
            defenses = st.multiselect(
                "Defences:",
                df['defense'].dropna().unique().tolist(),
                default=df['defense'].dropna().unique().tolist(),
            )
        else:
            defenses = []
    
    with col3:
        budgets = st.multiselect(
            "Budgets:",
            df['budget'].dropna().unique().tolist(),
            default=df['budget'].dropna().unique().tolist(),
        )
    
    # Filter dataframe
    filtered_df = df[
        df['attack'].isin(attacks) &
        df['budget'].isin(budgets)
    ]
    if defenses and 'defense' in df.columns:
        filtered_df = filtered_df[filtered_df['defense'].isin(defenses)]
    
    st.markdown(f"**Showing {len(filtered_df)} results**")
    
    # Summary statistics
    st.markdown("### Summary Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_fidelity = filtered_df['fidelity'].mean()
        st.metric("Avg Fidelity", f"{avg_fidelity:.1f}%")
    
    with col2:
        max_fidelity = filtered_df['fidelity'].max()
        st.metric("Max Fidelity", f"{max_fidelity:.1f}%")
    
    with col3:
        if 'protection_score' in filtered_df.columns:
            avg_protection = filtered_df['protection_score'].mean()
            st.metric("Avg Protection", f"{avg_protection:.2f}")
    
    with col4:
        if 'substitute_accuracy' in filtered_df.columns:
            max_acc = filtered_df['substitute_accuracy'].max()
            st.metric("Max Sub Accuracy", f"{max_acc:.1f}%")
    
    # ── Defence Effectiveness Scorecard ─────────────────────────────────────
    if 'defense' in filtered_df.columns and 'fidelity' in filtered_df.columns:
        st.markdown("### 🛡️ Defence Effectiveness Scorecard")

        # The baseline is matched cell by cell on (attack, budget, substitute).
        # Undefended fidelity ranges from roughly 10% for random-query attacks to
        # roughly 72% for Knockoff Nets with the larger substitute, so comparing
        # every row against one pooled average would misjudge nearly all of them.
        baseline_map, baseline_source = load_baseline_fidelity(selected_file)

        if not baseline_map:
            st.warning(
                "No no-defence rows are available for this file, so fidelity drop "
                "and defence effectiveness cannot be computed. The scorecard needs "
                "a matching baseline run."
            )
            st.markdown("### Data Table")
            st.dataframe(filtered_df, use_container_width=True)
            return

        st.caption(
            f"Baseline taken from {baseline_source}, matched per cell on attack, "
            "budget and substitute architecture. A good defence pushes attacker "
            "fidelity well below the baseline for its own cell."
        )

        display_df = filtered_df.copy()

        def _baseline_for(row):
            return baseline_map.get(
                (row["attack"], row["budget"], row["substitute_arch"])
            )

        display_df["Baseline Fidelity"] = display_df.apply(_baseline_for, axis=1).round(2)
        display_df["Fidelity Drop (pp)"] = (
            display_df["Baseline Fidelity"] - display_df["fidelity"]
        ).round(2)

        unmatched = int(display_df["Baseline Fidelity"].isna().sum())
        if unmatched:
            st.caption(
                f"{unmatched} row(s) have no matching baseline cell and are left "
                "unscored rather than being given a badge."
            )

        # No-defence rows are the baseline, so they are not scored as defences.
        display_df.loc[display_df["defense"] == "none", "Fidelity Drop (pp)"] = pd.NA

        def _eff_badge(drop) -> str:
            if pd.isna(drop):
                return "not scored"
            if drop >= 30:
                return "🟢 STRONG"
            if drop >= 10:
                return "🟡 MODERATE"
            if drop >= 2:
                return "🔴 WEAK"
            return "⚪ NO MEASURABLE EFFECT"

        display_df["Effectiveness"] = display_df["Fidelity Drop (pp)"].apply(_eff_badge)

        drop_col = display_df["Fidelity Drop (pp)"]
        n_strong = int((drop_col >= 30).sum())
        n_moderate = int(((drop_col >= 10) & (drop_col < 30)).sum())
        n_weak = int(((drop_col >= 2) & (drop_col < 10)).sum())
        n_none = int((drop_col < 2).sum())

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("🟢 Strong", str(n_strong),
                   help="Fidelity drop of 30 pp or more against its own baseline")
        sc2.metric("🟡 Moderate", str(n_moderate),
                   help="Fidelity drop of 10 to 30 pp")
        sc3.metric("🔴 Weak", str(n_weak),
                   help="Fidelity drop of 2 to 10 pp")
        sc4.metric("⚪ No effect", str(n_none),
                   help="Under 2 pp, which is within run-to-run noise. Typical of "
                        "any defence applied to an attack that was already failing")

        st.markdown("---")

        # Shared column order for sub-tables
        _show_cols = [c for c in [
            'defense', 'attack', 'budget', 'substitute_arch',
            'Baseline Fidelity', 'fidelity', 'substitute_accuracy',
            'Fidelity Drop (pp)', 'Effectiveness',
        ] if c in display_df.columns]

        bands = [
            ("🟢 Strong defenders", "fidelity cut by 30 pp or more against the "
                                    "matching undefended run",
             (drop_col >= 30)),
            ("🟡 Moderate defenders", "partial protection, 10 to 30 pp",
             (drop_col >= 10) & (drop_col < 30)),
            ("🔴 Weak defenders", "2 to 10 pp, the attacker still succeeds",
             (drop_col >= 2) & (drop_col < 10)),
            ("⚪ No measurable effect", "under 2 pp. Usually because the attack was "
                                       "already failing without any defence, so "
                                       "there was nothing left to take away",
             (drop_col < 2)),
        ]

        for title, note, mask in bands:
            band_df = (display_df[mask]
                       .sort_values('Fidelity Drop (pp)', ascending=False)
                       .reset_index(drop=True))
            if len(band_df) > 0:
                st.markdown(f"#### {title}")
                st.caption(note)
                st.dataframe(band_df[_show_cols], use_container_width=True)

        st.markdown("---")

        # Full table with badge column
        st.markdown("### 📋 Full Data Table (with Effectiveness label)")
        st.dataframe(display_df, use_container_width=True)

    else:
        # Fallback: no defense column — plain table
        st.markdown("### Data Table")
        st.dataframe(filtered_df, use_container_width=True)

    # Download
    csv_data = filtered_df.to_csv(index=False)
    st.download_button(
        "📥 Download Filtered Results",
        csv_data,
        file_name="filtered_results.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Page: Visualizations
# ══════════════════════════════════════════════════════════════════════════════
def page_visualizations():
    """Render the visualizations page."""
    st.title("📈 Visualizations")
    st.markdown("Interactive charts for exploring results.")
    
    st.markdown("---")
    
    usable, other = list_experiment_csvs()

    if not usable:
        # No invented stand-in data: showing fabricated numbers on a results page
        # risks them being read as findings.
        st.warning(
            "No experiment-matrix CSV files found in "
            f"`{RESULTS_DIR}`, so there is nothing to plot. "
            "Run `python evaluate.py` to generate them."
        )
        st.markdown("### Columns these charts need")
        st.code(", ".join(sorted(EXPERIMENT_COLUMNS)))
        if other:
            st.markdown("### Files present but not usable here")
            st.dataframe(
                pd.DataFrame(other, columns=["file", "reason"]),
                use_container_width=True, hide_index=True,
            )
        return

    selected_file = st.selectbox("Select Results File:", usable)
    df = pd.read_csv(os.path.join(RESULTS_DIR, selected_file))
    st.caption(f"Plotting {len(df)} rows from {selected_file}.")
    
    # Visualization tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Fidelity by Attack",
        "📈 Budget vs Fidelity",
        "🎯 Attack Comparison",
        "🛡️ Defence Heatmap",
    ])
    
    with tab1:
        st.markdown("### Fidelity by Attack Strategy")
        
        fig = px.box(
            df, x="attack", y="fidelity",
            color="attack",
            title="Distribution of Fidelity Scores by Attack",
            labels={"fidelity": "Fidelity (%)", "attack": "Attack Strategy"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### Query Budget vs Extraction Success")
        
        fig = px.line(
            df.groupby(['attack', 'budget'])['fidelity'].mean().reset_index(),
            x="budget", y="fidelity",
            color="attack",
            markers=True,
            title="Fidelity vs Query Budget",
            labels={"fidelity": "Fidelity (%)", "budget": "Query Budget"},
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### Attack Strategy Comparison")
        
        comparison_df = df.groupby('attack').agg({
            'fidelity': 'mean',
            'substitute_accuracy': 'mean',
            'protection_score': 'mean',
        }).reset_index()
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Fidelity',
            x=comparison_df['attack'],
            y=comparison_df['fidelity'],
            marker_color='#e74c3c',
        ))
        
        fig.add_trace(go.Bar(
            name='Substitute Acc',
            x=comparison_df['attack'],
            y=comparison_df['substitute_accuracy'],
            marker_color='#3498db',
        ))
        
        fig.update_layout(
            title="Average Metrics by Attack",
            barmode='group',
            yaxis_title="Percentage (%)",
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### Defence Effectiveness Heatmap")
        
        if 'defense' in df.columns and df['defense'].nunique() > 1:
            pivot_df = df.pivot_table(
                values='fidelity',
                index='attack',
                columns='defense',
                aggfunc='mean',
            )
            
            fig = px.imshow(
                pivot_df,
                labels=dict(x="Defence", y="Attack", color="Fidelity (%)"),
                title="Fidelity by Attack-Defence Combination",
                color_continuous_scale="RdYlGn_r",  # Red=high fidelity (bad), Green=low (good)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("The heatmap needs results containing more than one defence.")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    """Main entry point."""
    if not IMPORTS_OK:
        st.error(f"Import Error: {IMPORT_ERROR}")
        st.info("Make sure you're running from the project directory.")
        return
    
    page = render_sidebar()
    
    if page == "🏠 Overview":
        page_overview()
    elif page == "🎯 Victim Model":
        page_victim_model()
    elif page == "⚔️ Attack Demo":
        page_attack_demo()
    elif page == "🔒 Owner Settings":
        page_owner_settings()
    elif page == "🛡️ Defence Demo":
        page_defense_demo()
    elif page == "📊 Results Analysis":
        page_results_analysis()
    elif page == "📈 Visualizations":
        page_visualizations()


if __name__ == "__main__":
    main()

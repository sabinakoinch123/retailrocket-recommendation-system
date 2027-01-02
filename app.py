from pathlib import Path
import sys
import time
import dill
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import recommenders  # noqa: E402

st.set_page_config(
    page_title="RetailRocket Intelligence | Production Recommendation Engine",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise SaaS Styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1400px; }
    header[data-testid="stHeader"] { background: transparent; }
    .top-nav {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
    }
    .top-nav-title { font-size: 1.65rem; font-weight: 700; margin: 0; letter-spacing: -0.02em; }
    .top-nav-sub { font-size: 0.92rem; color: #CBD5E1; margin: 0.25rem 0 0 0; }
    .status-pill {
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid #10B981;
        color: #6EE7B7;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 700; color: #0F172A; }
    .rec-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: border-color 0.15s ease;
    }
    .rec-card:hover { border-color: #2563EB; }
    .rank-badge {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
    }
    .rank-badge-top {
        background: #FEF3C7;
        color: #B45309;
    }
    .item-title { font-size: 1.02rem; font-weight: 700; color: #0F172A; margin: 0.15rem 0 0.35rem 0; }
    .item-meta { font-size: 0.78rem; color: #64748B; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = ROOT / "models" / "all_5_final_models.pkl"
REPORT_DIR = ROOT / "reports"
CATEGORY_PATH = REPORT_DIR / "item_categories.csv"
PRODUCT_MAP_PATH = ROOT / "data" / "processed" / "product_mapping.csv"
CUSTOMER_MAP_PATH = ROOT / "data" / "processed" / "customer_mapping.csv"

MODEL_META = {
    "Popularity": {
        "badge": "Baseline • Global Prior",
        "desc": "Time-decayed weighted interaction popularity (View=1, Add-to-Cart=3, Transaction=5). Ultra-fast cold-start fallback (13.0 ms).",
    },
    "Content-Based": {
        "badge": "Feature Similarity • TF-IDF 5,000-d",
        "desc": "80% L2-normalized TF-IDF attribute cosine similarity + 20% category affinity. Best warm accuracy (14x lift) & 17x coverage.",
    },
    "Collaborative Filtering": {
        "badge": "Matrix Factorization • TruncatedSVD",
        "desc": "Latent visitor-item behavioral decomposition (20 components) capturing co-occurrence patterns across returning shoppers.",
    },
    "Weighted Hybrid": {
        "badge": "Proposed • Tier-Aware RRF Hybrid",
        "desc": "Reciprocal Rank Fusion + Dynamic Tier Routing (Cold: Pop=1.0, Sparse 1-4: CB=1.0, Regular 5+: CB=0.9 + CF=0.1) in 15.95 ms.",
    },
    "Learning-to-Rank": {
        "badge": "ML Ranker • LightGBM",
        "desc": "Supervised gradient-boosted trees (100 trees, num_leaves=7) reranking 30 candidates across behavioral, content, and popularity features.",
    },
}


@st.cache_resource
def load_engine():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing trained models file: {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as _f:
        models = dill.load(_f)

    cb = models.get("Content-Based")
    if cb is not None and hasattr(cb, "tfidf_matrix") and cb.tfidf_matrix is not None:
        def ultra_fast_score_items(visitor_id):
            visitor_id = int(visitor_id)
            history = cb.user_history.get(visitor_id, [])
            if not history:
                return cb.popularity_model.score_items(visitor_id)
            tfidf_scores = {}
            if len(cb.row_to_item) > 0:
                hist_rows = [cb.item_to_row[int(it)] for it in history if int(it) in cb.item_to_row]
                if hist_rows:
                    u_vec = np.asarray(cb.tfidf_matrix[hist_rows].mean(axis=0), dtype=np.float32)
                    norm = np.linalg.norm(u_vec)
                    if norm > 0:
                        u_vec /= norm
                        dots = (cb.tfidf_matrix @ u_vec.T).ravel()
                        lo, hi = float(dots.min()), float(dots.max())
                        scaled = np.ones_like(dots) if hi == lo else (dots - lo) / (hi - lo)
                        top_k = np.argpartition(-scaled, min(500, len(scaled) - 1))[:500]
                        tfidf_scores = dict(zip(cb.row_to_item[top_k].tolist(), scaled[top_k].tolist()))
            cat_counts = {}
            for item in history:
                cat = cb.item_category.get(int(item))
                if cat is not None:
                    cat_counts[int(cat)] = cat_counts.get(int(cat), 0.0) + 1.0
            cat_scores = {}
            if cat_counts:
                max_c = max(cat_counts.values())
                for cat, cnt in cat_counts.items():
                    val = cnt / max_c
                    for it in cb.cat_to_items.get(cat, [])[:500]:
                        cat_scores[it] = val
                cat_scores = recommenders.normalize_scores(cat_scores)
            if tfidf_scores and cat_scores:
                combined = {it: 0.8 * s for it, s in tfidf_scores.items()}
                for it, c in cat_scores.items():
                    combined[it] = combined.get(it, 0.0) + 0.2 * c
                return combined
            return tfidf_scores or cat_scores or cb.popularity_model.score_items(visitor_id)
        cb.score_items = ultra_fast_score_items

    train_users = set(cb.user_history.keys()) if cb is not None else set()
    events_files = list((ROOT / "data").rglob("events*.csv"))
    if events_files:
        df = pd.read_csv(next(iter(events_files)), usecols=["visitorid", "itemid", "timestamp"]).sort_values("timestamp")
        test_df = df.iloc[int(len(df) * 0.85):]
        test_visitors = test_df["visitorid"].astype(int).unique().tolist()
        warm_sample = [v for v in test_visitors if v in train_users][:40]
        cold_sample = [v for v in test_visitors if v not in train_users][:20]
        visitor_ids = warm_sample + cold_sample
    else:
        visitor_ids = sorted(list(train_users))[:50]

    categories = dict(getattr(cb, "item_category", {})) if cb is not None else {}
    if not categories and CATEGORY_PATH.exists():
        cdf = pd.read_csv(CATEGORY_PATH)
        categories = dict(zip(cdf["itemid"].astype(int), cdf["categoryid"].astype(int)))

    product_map = {}
    if PRODUCT_MAP_PATH.exists():
        pm_df = pd.read_csv(PRODUCT_MAP_PATH)
        for row in pm_df.itertuples(index=False):
            product_map[int(row.itemid)] = {
                "name": row.item_description,
                "synthetic_category": f"Category {int(row.categoryid)}" if pd.notna(row.categoryid) else "General",
            }

    customer_map = {}
    if CUSTOMER_MAP_PATH.exists():
        cm_df = pd.read_csv(CUSTOMER_MAP_PATH)
        for row in cm_df.itertuples(index=False):
            customer_map[int(row.visitorid)] = {
                "name": row.customer_name,
                "segment": row.market_segment,
            }

    return models, train_users, visitor_ids, categories, product_map, customer_map


try:
    models, train_users, visitor_ids, item_categories, product_map, customer_map = load_engine()
except Exception as exc:
    st.error(f"Engine initialization failed: {exc}")
    st.stop()

cb_model = models.get("Content-Based")
pop_model = models.get("Popularity")
pop_scores = getattr(pop_model, "item_scores", {})
top_catalog_items = getattr(pop_model, "popular_items", [])[:50]

# Top Navigation Banner
st.markdown(
    """
    <div class="top-nav">
        <div>
            <p class="top-nav-title">🛍️ RetailRocket Intelligence</p>
            <p class="top-nav-sub">Production E-Commerce Personalization Engine • Semantic Embeddings, Matrix Factorization & Learning-to-Rank</p>
        </div>
        <div class="status-pill">● ENGINE ONLINE • 5 MODELS ACTIVE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Executive KPI Strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("Indexed Catalog", "417,053 SKUs", "L2-Normalized TF-IDF (5,000-d)")
m2.metric("Training Events", "1.93M Interactions", "70 / 15 / 15 Temporal Split")
m3.metric("Warm Coverage Lift", "+96x vs. Baseline", "Content-Based Filtering")
m4.metric("Established User Lift", "+62% NDCG@10", "Users with 6+ Interactions")

# Sidebar Configuration
with st.sidebar:
    st.markdown("### 🎛️ Inference Controls")
    UNKNOWN_USER = -1

    def format_visitor(uid):
        if uid == UNKNOWN_USER:
            return "New Visitor (Cold-Start)"
        tag = "Returning" if uid in train_users else "Cold-Start"
        info = customer_map.get(uid)
        if info:
            return f"ID {uid} • {info['name']} ({tag})"
        return f"ID {uid} ({tag})"

    selected_user = st.selectbox(
        "Held-Out Test Visitor",
        [UNKNOWN_USER] + visitor_ids,
        format_func=format_visitor,
    )
    custom_uid = st.text_input("Direct Visitor ID Lookup", placeholder="e.g., 1049302")
    if custom_uid.strip().isdigit():
                selected_user = int(custom_uid.strip())

    top_k = st.slider("Recommendation Depth (Top-K)", min_value=5, max_value=20, value=10)

    st.divider()
    st.markdown("### 🏗️ Pipeline Architecture")
    st.caption(
        "**Data:** RetailRocket Clickstream (2.75M events)\n\n"
        "**Leakage Guard:** Temporal split + pre-cutoff category snapshots\n\n"
        "**Vector Acceleration:** NumPy matrix multiplication (`<15 ms` semantic scoring)"
    )

tab_store, tab_rec, tab_compare, tab_sim, tab_eval = st.tabs([
    "🛍️ Customer Storefront (Shopper View)",
    "🎯 Internal: Personalized Feed",
    "⚖️ Internal: Model Comparison",
    "🛒 Internal: Session Simulator",
    "📊 Internal: Offline Benchmarks",
])
with tab_store:
    st.markdown(
        """
        <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:1.1rem 1.5rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center;">
            <div>
                <span style="font-size:1.35rem; font-weight:800; color:#0F172A;">🛒 RetailRocket Online Store</span>
                <span style="color:#64748B; font-size:0.9rem; margin-left:0.8rem;">Electronics • Home • Lifestyle</span>
            </div>
            <div style="color:#2563EB; font-weight:600; font-size:0.9rem;">Free Express Delivery • AI-Powered Storefront</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "shopper_cart" not in st.session_state:
        st.session_state.shopper_cart = []
    if "shopper_views" not in st.session_state:
        st.session_state.shopper_views = []

    active_shopper = selected_user
    cust_profile = customer_map.get(active_shopper, {})
    shopper_name = cust_profile.get("name", "Guest Shopper") if active_shopper in train_users else "Guest Shopper"

    top_bar1, top_bar2 = st.columns([3, 1])
    with top_bar1:
        if active_shopper in train_users or st.session_state.shopper_views:
            st.markdown(f"### 👋 Welcome back, {shopper_name}!")
            st.caption("Personalized picks curated in real time based on your browsing and interests.")
        else:
            st.markdown("### 👋 Welcome to RetailRocket Store!")
            st.caption("Explore today's most popular products — click any item to personalize your feed.")
    with top_bar2:
        st.info(f"🛍️ **Cart:** {len(st.session_state.shopper_cart)} item(s) | 👁️ **Viewed:** {len(st.session_state.shopper_views)}")
        if st.session_state.shopper_views or st.session_state.shopper_cart:
            if st.button("Reset Shopper Session", key="reset_store", width="stretch"):
                st.session_state.shopper_cart = []
                st.session_state.shopper_views = []
                st.rerun()

    store_engine = models.get("Content-Based") or models.get("Popularity")
    if st.session_state.shopper_views and cb_model is not None:
        base_hist = list(cb_model.user_history.get(int(active_shopper), []))
        cb_model.user_history[int(active_shopper)] = base_hist + st.session_state.shopper_views
        if hasattr(cb_model, "seen") and isinstance(cb_model.seen, dict):
            cb_model.seen.setdefault(int(active_shopper), set()).update(st.session_state.shopper_views)

    store_recs = store_engine.recommend(int(active_shopper), k=10)

    st.markdown("#### ✨ Recommended For You")
    for row_start in range(0, len(store_recs), 5):
        row_items = store_recs[row_start : row_start + 5]
        cols = st.columns(5)
        for col, item in zip(cols, row_items):
            p_info = product_map.get(int(item), {})
            title = p_info.get("name", f"Product #{item}")
            dept = p_info.get("synthetic_category", "Featured Item")
            price_est = round(19.99 + (int(item) % 180) + 0.99, 2)

            with col:
                with st.container(border=True):
                    st.caption(f"🏷️ {dept}")
                    st.markdown(f"**{title}**")
                    st.markdown(f"**${price_est:,.2f}**")
                    b1, b2 = st.columns(2)
                    if b1.button("👁️ View", key=f"v_{item}_{row_start}", width="stretch"):
                        if int(item) not in st.session_state.shopper_views:
                            st.session_state.shopper_views.append(int(item))
                        st.rerun()
                    if b2.button("🛒 Add", key=f"c_{item}_{row_start}", width="stretch"):
                        if int(item) not in st.session_state.shopper_cart:
                            st.session_state.shopper_cart.append(int(item))
                        if int(item) not in st.session_state.shopper_views:
                            st.session_state.shopper_views.append(int(item))
                        st.rerun()



with tab_rec:
    is_cold = selected_user == UNKNOWN_USER or selected_user not in train_users
    if is_cold:
        st.info(
            f"**Cold-Start Session (`Visitor ID {selected_user}`):** Zero historical training events found. "
            "Models automatically engage cold-start fallback priors."
        )
    else:
        cust = customer_map.get(selected_user, {})
        hist = cb_model.user_history.get(int(selected_user), []) if cb_model else []
        seg = "Low-History (1–5 events)" if len(hist) <= 5 else "Established Shopper (6+ events)"
        st.success(
            f"**Active Shopper Profile — ID {selected_user}** ({cust.get('name', 'Verified Visitor')})  |  "
            f"**Segment:** {seg}  |  **Recorded Events:** {len(hist)}"
        )
        with st.expander("🕒 Inspect Shopper's Historical Interaction Sequence", expanded=False):
            hist_rows = []
            for idx, item in enumerate(hist[-15:], start=1):
                p_info = product_map.get(int(item), {})
                hist_rows.append({
                    "Seq #": idx,
                    "SKU / Item ID": int(item),
                    "Product Title": p_info.get("name", f"Catalog Item #{item}"),
                    "Category ID": item_categories.get(int(item), "—"),
                    "Department": p_info.get("synthetic_category", "General"),
                })
            st.dataframe(pd.DataFrame(hist_rows), hide_index=True, width="stretch")

    model_tabs = st.tabs(list(models.keys()))
    for (m_name, model), m_tab in zip(models.items(), model_tabs):
        with m_tab:
            meta = MODEL_META.get(m_name, {"badge": "Model", "desc": ""})
            c_left, c_right = st.columns([4, 1])
            c_left.markdown(f"**`{meta['badge']}`** — {meta['desc']}")

            t0 = time.perf_counter()
            recs = model.recommend(int(selected_user), k=top_k)
            ms = (time.perf_counter() - t0) * 1000
            c_right.markdown(
                f"<div style='text-align:right; color:#475569; font-size:0.85rem;'>Latency: <b>{ms:.1f} ms</b></div>",
                unsafe_allow_html=True,
            )

            if not recs:
                st.warning("No recommendations returned.")
            else:
                cols_per_row = 5
                for start in range(0, len(recs), cols_per_row):
                    row_slice = recs[start : start + cols_per_row]
                    cols = st.columns(cols_per_row)
                    for col, item in zip(cols, row_slice):
                        rank = recs.index(item) + 1
                        p_info = product_map.get(int(item), {})
                        title = p_info.get("name", f"Product #{item}")
                        dept = p_info.get("synthetic_category", "General Merchandise")
                        real_cat = item_categories.get(int(item))
                        pop_val = pop_scores.get(int(item), 0.0)
                        badge_cls = "rank-badge rank-badge-top" if rank <= 3 else "rank-badge"

                        with col:
                            st.markdown(
                                f"""
                                <div class="rec-card">
                                    <span class="{badge_cls}">RANK #{rank}</span>
                                    <div class="item-title">{title}</div>
                                    <p class="item-meta">SKU: <b>{item}</b> • Cat: <b>{real_cat if real_cat is not None else 'N/A'}</b></p>
                                    <p class="item-meta">Dept: {dept}</p>
                                    <p class="item-meta">Weighted Pop: <b>{pop_val:.0f}</b></p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

with tab_compare:
    st.markdown(f"#### Cross-Model Top-{top_k} Ranking Comparison (`Visitor ID {selected_user}`)")
    comp_cols = st.columns(len(models))
    rec_sets = {}
    for col, (m_name, m) in zip(comp_cols, models.items()):
        with col:
            t0 = time.perf_counter()
            recs = m.recommend(int(selected_user), k=top_k)
            ms = (time.perf_counter() - t0) * 1000
            rec_sets[m_name] = set(recs)
            st.markdown(f"**{m_name}**")
            st.caption(f"⏱️ {ms:.1f} ms")
            df_col = pd.DataFrame({
                "#": range(1, len(recs) + 1),
                "Product": [product_map.get(int(i), {}).get("name", f"SKU {i}") for i in recs],
                "Cat": [item_categories.get(int(i), "—") for i in recs],
            })
            st.dataframe(df_col, hide_index=True, width="stretch")

    if "Collaborative Filtering" in rec_sets and "Weighted Hybrid" in rec_sets:
        cf_s, hyb_s = rec_sets["Collaborative Filtering"], rec_sets["Weighted Hybrid"]
        jaccard = len(cf_s & hyb_s) / max(len(cf_s | hyb_s), 1)
        st.caption(
            f"🔍 **Diagnostic:** Jaccard overlap between Collaborative Filtering and Weighted Hybrid on this visitor = **{jaccard:.2f}**"
        )
with tab_sim:
    st.markdown("#### Live Cold-Start → Warm Personalization Simulator")
    st.caption("Simulate a real cold-start test visitor browsing products in real time and observe how models adapt.")

    if "sim_history" not in st.session_state:
        st.session_state.sim_history = []

    s1, s2, s3 = st.columns([3, 1, 1])
    with s1:
        chosen_sku = st.selectbox(
            "Select a Catalog Item to View",
            options=top_catalog_items,
            format_func=lambda x: f"{product_map.get(int(x), {}).get('name', f'SKU {x}')} (ID: {x} | Cat: {item_categories.get(int(x), 'N/A')})",
        )
    with s2:
        st.write("")
        if st.button("👁️ Record View Event", width="stretch"):
            if int(chosen_sku) not in st.session_state.sim_history:
                st.session_state.sim_history.append(int(chosen_sku))
    with s3:
        st.write("")
        if st.button("🔄 Clear Session", width="stretch"):
            st.session_state.sim_history = []

    SIM_VISITOR = next((int(v) for v in visitor_ids if int(v) not in train_users), 0)
    if st.session_state.sim_history:
        st.success(f"**Simulated Session for Cold-Start Visitor `{SIM_VISITOR}` ({len(st.session_state.sim_history)} clicks):** `{st.session_state.sim_history}`")
        if cb_model is not None:
            cb_model.user_history[SIM_VISITOR] = list(st.session_state.sim_history)
        for m in models.values():
            if hasattr(m, "seen") and isinstance(m.seen, dict):
                m.seen[SIM_VISITOR] = set(st.session_state.sim_history)
    else:
        st.info(f"**Session State (`Visitor ID {SIM_VISITOR}`):** 0 clicks (Cold-Start). Click **Record View Event** above to trigger live personalization.")
        if cb_model is not None:
            cb_model.user_history.pop(SIM_VISITOR, None)
        for m in models.values():
            if hasattr(m, "seen") and isinstance(m.seen, dict):
                m.seen.pop(SIM_VISITOR, None)

    sim_cols = st.columns(len(models))
    for col, (m_name, m) in zip(sim_cols, models.items()):
        with col:
            st.markdown(f"**{m_name}**")
            s_recs = m.recommend(SIM_VISITOR, k=8)
            st.dataframe(
                pd.DataFrame({
                    "#": range(1, len(s_recs) + 1),
                    "Product": [product_map.get(int(i), {}).get("name", f"SKU {i}") for i in s_recs],
                    "Cat": [item_categories.get(int(i), "—") for i in s_recs],
                }),
                hide_index=True,
                width="stretch",
            )

with tab_eval:
    st.markdown("#### Offline Evaluation Benchmarks (Held-Out Test Set)")
    bench_tabs = st.tabs([
        "Overall Test Metrics (TF-IDF)",
        "Warm Returning Users (TF-IDF)",
        "Cold-Start Users (TF-IDF)",
        "Activity Tier Segments",
        "Hybrid Weight Tuning",
        "LTR Hyperparameter Tuning",
    ])
    report_files = [
        "test_metrics_tfidf.csv",
        "test_metrics_warm_users_tfidf.csv",
        "test_metrics_cold_users_tfidf.csv",
        "cold_start_results.csv",
        "hybrid_tuning_table.csv",
        "ltr_tuning_table.csv",
    ]
    for b_tab, fname in zip(bench_tabs, report_files):
        with b_tab:
            fpath = REPORT_DIR / fname
            if fpath.exists():
                st.dataframe(pd.read_csv(fpath), width="stretch")
            else:
                st.info(f"Report `{fname}` not found.")

    st.divider()
    st.markdown("#### High-Resolution Thesis Visualizations (300 DPI)")
    pngs = sorted(REPORT_DIR.glob("fig*.png"))
    if pngs:
        for i in range(0, len(pngs), 2):
            c1, c2 = st.columns(2)
            c1.image(str(pngs[i]), caption=pngs[i].name, width="stretch")
            if i + 1 < len(pngs):
                c2.image(str(pngs[i + 1]), caption=pngs[i + 1].name, width="stretch")






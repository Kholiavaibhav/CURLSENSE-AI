import streamlit as st
import pandas as pd
import plotly.express as px
from analyzer import analyze_reviews_df, generate_founder_brief

# Page settings
st.set_page_config(
    page_title="CURLSENSE AI",
    page_icon="🧴",
    layout="wide"
)

st.title("🧴 CURLSENSE AI")
st.subheader("Customer Voice & Product Intelligence Engine")
st.write(
    "Upload customer reviews to uncover sentiment trends, recurring product themes, "
    "and actionable business recommendations."
)

st.divider()

# Upload CSV
uploaded_file = st.file_uploader("📂 Upload your reviews CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df)} reviews across {df['product_name'].nunique()} products.")

    # Quick raw summary
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Reviews", len(df))
    c2.metric("Average Rating", f"{df['rating'].mean():.2f} / 5")
    c3.metric("Unique Products", df["product_name"].nunique())

    st.divider()

    # Run AI Analysis button
    if st.button("Analyze Reviews with AI", type="primary"):
        with st.spinner("Gemini is reading and analyzing your customer reviews..."):
            try:
                analyzed_df = analyze_reviews_df(df)
                st.session_state["analyzed_df"] = analyzed_df
                st.session_state["founder_brief"] = generate_founder_brief(analyzed_df)
                st.success("Analysis complete!")
            except Exception as e:
                st.error(f"Something went wrong: {e}")

    # Show Dashboard once analyzed
    if "analyzed_df" in st.session_state:
        if "founder_brief" in st.session_state:
         brief = st.session_state["founder_brief"]
         st.subheader("🧠 Founder's Brief (5-Second Takeaway)")
         b1, b2, b3 = st.columns(3)
         with b1:
             st.success(f"**Top Win**\n\n{brief.get('top_win', '')}")
         with b2:
             st.error(f"**Biggest Risk**\n\n{brief.get('biggest_risk', '')}")
         with b3:
             st.info(f"**#1 Action Item**\n\n{brief.get('top_action', '')}")
         st.divider()
        res_df = st.session_state["analyzed_df"]

        # Product filter
        products = ["All Products"] + sorted(res_df["product_name"].unique().tolist())
        selected_product = st.selectbox("Filter by Product", products)

        if selected_product != "All Products":
            view_df = res_df[res_df["product_name"] == selected_product]
        else:
            view_df = res_df

        # Sentiment metrics
        st.subheader("📊 AI Sentiment Snapshot")
        total = len(view_df)
        pos = (view_df["ai_sentiment"] == "Positive").sum()
        neg = (view_df["ai_sentiment"] == "Negative").sum()
        mix = (view_df["ai_sentiment"] == "Mixed").sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Reviews Analyzed", total)
        m2.metric("Positive", f"{(pos/total)*100:.0f}%" if total else "0%")
        m3.metric("Negative", f"{(neg/total)*100:.0f}%" if total else "0%")
        m4.metric("Mixed", f"{(mix/total)*100:.0f}%" if total else "0%")

        # Charts side by side
        chart1, chart2 = st.columns(2)
        with chart1:
            fig_sent = px.pie(
                view_df,
                names="ai_sentiment",
                title="Sentiment Distribution",
                color="ai_sentiment",
                color_discrete_map={
                    "Positive": "#2ecc71",
                    "Negative": "#e74c3c",
                    "Mixed": "#f39c12",
                },
            )
            st.plotly_chart(fig_sent, width="stretch")

        with chart2:
            theme_counts = view_df["ai_theme"].value_counts().reset_index()
            theme_counts.columns = ["Theme", "Count"]
            fig_theme = px.bar(
                theme_counts,
                x="Theme",
                y="Count",
                title="Recurring Customer Themes",
                color="Theme",
            )
            st.plotly_chart(fig_theme, width="stretch")

        # Full AI Insights Table
        # Full AI Insights Table
        st.subheader("💡 AI Insights & Action Items")
        display_cols = [
            "product_name",
            "rating",
            "ai_sentiment",
            "ai_theme",
            "ai_summary",
            "ai_action_item",
        ]
        table_df = view_df[display_cols].reset_index(drop=True)
        table_df.index = table_df.index + 1
        table_df = table_df.rename(columns={
            "product_name": "Product",
            "rating": "Rating",
            "ai_sentiment": "Sentiment",
            "ai_theme": "Theme",
            "ai_summary": "Summary",
            "ai_action_item": "Action Item",
        })
        st.dataframe(table_df, width="stretch")

        # Download CSV
        csv_data = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download AI Report (CSV)",
            data=csv_data,
            file_name="curlsense_ai_report.csv",
            mime="text/csv",
        )
    else:
         st.subheader("Raw Reviews Preview")
         preview_df = df.drop(columns=["review_id"], errors="ignore").reset_index(drop=True)
         preview_df.index = preview_df.index + 1
         preview_df = preview_df.rename(columns={
             "review_id": "ID",
             "product_name": "Product",
             "rating": "Rating",
             "review_text": "Review",
             "source": "Source",
             "review_date": "Date",
         })
         st.dataframe(preview_df, width="stretch")
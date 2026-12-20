import os
import json
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

class ReviewAnalysis(BaseModel):
    review_id: int = Field(description="The exact review_id from the input")
    sentiment: str = Field(description="Must be one of: Positive, Negative, or Mixed")
    theme: str = Field(description="Short 1-3 word theme, e.g., Dryness, Hold & Frizz, Packaging, Pricing, Quantity, Fragrance, Texture, Overall Satisfaction")
    summary: str = Field(description="A brief 1-sentence summary of the customer's point")
    action_item: str = Field(description="One practical business suggestion for a D2C curly haircare brand based on this review")

class BatchAnalysis(BaseModel):
    results: List[ReviewAnalysis]

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Please check your .env file.")
    return genai.Client(api_key=api_key)

def analyze_reviews_df(df):
    client = get_client()

    # Build a single list of reviews to send in ONE call
    reviews_payload = []
    for _, row in df.iterrows():
        reviews_payload.append({
            "review_id": int(row["review_id"]),
            "product_name": str(row["product_name"]),
            "rating": int(row["rating"]),
            "review_text": str(row["review_text"]),
        })

    prompt = f"""
    You are a customer intelligence analyst for a curly haircare brand (Fix My Curls).
    Analyze every customer review below and return structured business intelligence for each one.
    Keep the exact review_id for each review.

    Reviews:
    {json.dumps(reviews_payload, indent=2)}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchAnalysis,
            temperature=0.2,
        ),
    )

    data = json.loads(response.text)
    analysis_map = {item["review_id"]: item for item in data.get("results", [])}

    sentiments, themes, summaries, actions = [], [], [], []
    for _, row in df.iterrows():
        rid = int(row["review_id"])
        item = analysis_map.get(rid, {})
        sentiments.append(item.get("sentiment", "Mixed"))
        themes.append(item.get("theme", "General"))
        summaries.append(item.get("summary", ""))
        actions.append(item.get("action_item", ""))

    df = df.copy()
    df["ai_sentiment"] = sentiments
    df["ai_theme"] = themes
    df["ai_summary"] = summaries
    df["ai_action_item"] = actions
    return df

def generate_founder_brief(df) -> dict:
    client = get_client()

    # Keep payload concise using the already-analyzed columns
    summary_rows = df[[
        "product_name", "rating", "ai_sentiment", "ai_theme", "ai_summary"
    ]].to_dict(orient="records")

    prompt = f"""
    You are preparing a 5-second executive brief for the founder of Fix My Curls.
    Based ONLY on the analyzed customer reviews below, return a JSON object with exactly three keys:
    - "top_win": 1 concise sentence on what customers love most.
    - "biggest_risk": 1 concise sentence on the most urgent complaint, irritation, or mismatch.
    - "top_action": 1 concrete, high-impact action item the team should prioritize this week.

    Data:
    {json.dumps(summary_rows, indent=2)}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads(response.text)
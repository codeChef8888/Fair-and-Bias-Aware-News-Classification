import pandas as pd

def merge_small_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge smaller, overlapping, or rare categories into broader ones
    without dropping any data.
    """
    print("🔹 Before merging:")
    print(df['category'].value_counts().head(30))

    # --- Merge Map: small or overlapping categories into broader groups ---
    merge_map = {
        "ARTS": "ARTS & CULTURE",
        "ARTS & CULTURE": "ARTS & CULTURE",
        "CULTURE & ARTS": "ARTS & CULTURE",

        "COMEDY": "ENTERTAINMENT",
        "ENTERTAINMENT": "ENTERTAINMENT",

        "STYLE": "STYLE & BEAUTY",
        "STYLE & BEAUTY": "STYLE & BEAUTY",
        "FIFTY": "STYLE & BEAUTY",

        "FOOD & DRINK": "FOOD",
        "TASTE": "FOOD",

        "BUSINESS": "BUSINESS",
        "MONEY": "BUSINESS",

        "POLITICS": "POLITICS",

        "U.S. NEWS": "WORLD NEWS",
        "WORLDPOST": "WORLD NEWS",
        "THE WORLDPOST": "WORLD NEWS",

        "SCIENCE": "SCIENCE & TECH",
        "TECH": "SCIENCE & TECH",

        "GREEN": "ENVIRONMENT",
        "ENVIRONMENT": "ENVIRONMENT",

        "HOME & LIVING": "LIFESTYLE",
        "GOOD NEWS": "LIFESTYLE",
        "IMPACT": "LIFESTYLE",

        "HEALTHY LIVING": "HEALTH & WELLNESS",
        "WELLNESS": "HEALTH & WELLNESS",

        "WEDDINGS": "RELATIONSHIPS",
        "DIVORCE": "RELATIONSHIPS",

        "PARENTING": "PARENTING",
        "PARENTS": "PARENTING",

        "COLLEGE": "EDUCATION",
        "EDUCATION": "EDUCATION",

        "BLACK VOICES": "DIVERSITY",
        "LATINO VOICES": "DIVERSITY",
        "QUEER VOICES": "DIVERSITY",
        "WOMEN": "DIVERSITY",

        "RELIGION": "RELIGION",
        "SPORTS": "SPORTS",
        "MEDIA": "MEDIA",
        "WEIRD NEWS": "WEIRD NEWS",
        "TRAVEL": "TRAVEL",
    }

    # Apply mapping
    df['category'] = df['category'].replace(merge_map)

    # --- Logging the result ---
    print("\n✅ After merging:")
    print(df['category'].value_counts().head(30))
    print(f"\nFinal unique categories: {df['category'].nunique()}")

    return df


if __name__ == "__main__":
    # Load dataset (JSON format)
    df = pd.read_json("data/News_Category_Dataset_v3.json", lines=True)

    # Merge categories without dropping any data
    df = merge_small_categories(df)

    # Save merged dataset
    df.to_csv("data/news_dataset_merged.csv", index=False)
    print("\n💾 Saved merged dataset to: data/news_dataset_merged.csv")

from src.data.preprocess import load_scenarios, split_scenarios


if __name__ == "__main__":
    df = load_scenarios()
    splits = split_scenarios(df)

    print("total scenarios:", len(df))
    print(df["risk_level"].value_counts())

    for name, part in splits.items():
        print(name, len(part))
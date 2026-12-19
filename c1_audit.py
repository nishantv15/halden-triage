"""C1: audit the Halden sample, then split it 80/20."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42  # fixed number, so the split is the same on every run
DATA = Path(__file__).parent / "data" / "halden_sample.csv"

df = pd.read_csv(DATA)
text = df["narrative"].fillna("")

# 1. Share of complaints in each desk
share = df["desk"].value_counts(normalize=True)
print(f"Rows: {len(df)}\n\nDesk share (%):")
print((share * 100).round(2).to_string())

# 2. Accuracy of a lazy router that always picks the biggest desk
print(f"\nAlways pick '{share.index[0]}': accuracy {share.iloc[0]:.3f}")

# 3. Narrative length in characters: median and 99th percentile
length = text.str.len()
print(f"Length median: {length.median():.0f}, 99th percentile: {length.quantile(0.99):.0f} characters")

# 4. Share of narratives containing the mask token XXXX
print(f"Contain XXXX: {text.str.contains('XXXX', regex=False).mean():.1%}")

# 5. Narratives sharing their first 60 characters with another one
print(f"Share first 60 characters with another: {text.str[:60].duplicated(keep=False).sum()}")

# Split 80/20, keeping the same desk mix on both sides (stratified)
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["desk"])
print(f"\nTrain: {len(train)}, Test: {len(test)}, seed: {SEED}")

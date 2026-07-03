"""Basic sanity tests for the data loader."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
from src.utils.data_loader import load_combined, temporal_split

def test_load_combined():
    df = load_combined()
    assert len(df) == 120, f"Expected 120 rows, got {len(df)}"
    assert "aod550" in df.columns
    assert "ssrd_Wm2" in df.columns
    assert df.isnull().sum().sum() == 0

def test_temporal_split():
    df = load_combined()
    train, val, test = temporal_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert len(train) == 84
    assert len(val) == 12
    assert len(test) == 24
    print("All tests passed.")

if __name__ == "__main__":
    test_load_combined()
    test_temporal_split()

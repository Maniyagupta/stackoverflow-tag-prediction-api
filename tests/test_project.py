from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ChatGPT_train_ml import prepare_data

def test_prepare_data_returns_aligned_top_classes():
    data = Path(__file__).resolve().parents[1] / "stackoverflow_posts.csv"
    X, y, labels = prepare_data(data, top_n=5)
    assert len(X) == len(y) > 0
    assert len(labels) == 5
    assert set(y.unique()).issubset(set(labels))

"""Standalone script to train and save all ML models and sync metrics to SQLite."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.database import init_db
from backend.ml_pipeline import train_and_save_all


def main() -> None:
    print("Training Restaurant Data Analysis & Rating Prediction models...")
    metadata = train_and_save_all()
    init_db()
    print(f"Trained at: {metadata['trained_at']}")
    for s_key, s_data in metadata["scenarios"].items():
        print(f"\n[{s_key}] ({s_data['row_count']} rows)")
        for m_key, m_data in s_data["models"].items():
            t = m_data["test"]
            print(
                f"  - {m_data['display_name']}: R2={t['r2']:.4f}, "
                f"RMSE={t['rmse']:.4f}, MAE={t['mae']:.4f}, CV_R2={m_data['cv_r2_mean']:.4f}"
            )
    print("\nArtifacts saved to models/ and metrics synced to SQLite.")


if __name__ == "__main__":
    main()

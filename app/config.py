from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SURTIDOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=("settings_",),
    )

    dataset_dir: Path = Path("dataset")
    model_dir: Path = Path("model_artifacts")
    model_filename: str = "model.joblib"
    metadata_filename: str = "metadata.json"
    catalog_path: Path = Path("data/catalog.yaml")


settings = Settings()

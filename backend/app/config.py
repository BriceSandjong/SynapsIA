from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration centrale de SynapsIA (surchargeable via un fichier .env)."""

    app_name: str = "SynapsIA"
    app_version: str = "0.1.0"

    # Chemins locaux (calculés depuis la racine du projet)
    base_dir: Path = Path(__file__).resolve().parent.parent.parent
    data_dir: Path = base_dir / "data"
    chroma_dir: Path = data_dir / "chroma"
    collection_name: str = "synapsia_notes"

    # Paramètres de découpage (chunking)
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Modèle d'embeddings local (multilingue FR/EN léger et rapide)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # LLM local via Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Double mode LLM : "ollama" (100% local) ou "openai" (API Groq/OpenRouter en ligne)
    llm_provider: str = "ollama"
    llm_api_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant"

    # Seuil de similarité cosinus pour créer un lien dans le graphe 3D
    similarity_threshold: float = 0.45

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
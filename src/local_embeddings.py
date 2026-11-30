from model_runtime import configure_quiet_model_loading


configure_quiet_model_loading()

import torch
from sentence_transformers import SentenceTransformer


MODEL_ID = "google/embeddinggemma-2"
EMBEDDING_DIMENSION = 768

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model

    if _model is None:
        _model = SentenceTransformer(
            MODEL_ID,
            device="cpu",
            # Text-only: skips the vision and audio encoders (740M -> 270M).
            config_kwargs={"vision_config": None, "audio_config": None},
            # float16 returns NaN with this model; float32 is the CPU default.
            model_kwargs={"dtype": torch.float32},
        )

    return _model


def create_document_embeddings(
    texts: list[str],
) -> list[list[float]]:
    embeddings = get_embedding_model().encode(
        texts,
        prompt_name="Document",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    return embeddings.tolist()


def create_query_embedding(question: str) -> list[float]:
    embedding = get_embedding_model().encode(
        question,
        prompt_name="SearchQuery",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embedding.tolist()

"""Evaluation metrics for RAG retrieval."""

from src.models import MinimalSource

IOU_THRESHOLD = 0.05


def calculate_iou(
    retrieved: MinimalSource,
    reference: MinimalSource,
) -> float:
    """Calculate the intersection over union of two source ranges."""
    if retrieved.file_path != reference.file_path:
        return 0.0

    intersection = max(
        0,
        min(
            retrieved.last_character_index,
            reference.last_character_index,
        )
        - max(
            retrieved.first_character_index,
            reference.first_character_index,
        ),
    )

    if intersection == 0:
        return 0.0

    retrieved_length = (
        retrieved.last_character_index - retrieved.first_character_index
    )
    reference_length = (
        reference.last_character_index - reference.first_character_index
    )

    union = retrieved_length + reference_length - intersection

    return intersection / union


def evaluate_retrieval(
    retrieved_sources: list[MinimalSource],
    reference_sources: list[MinimalSource],
) -> float:
    """Calculate recall for retrieved sources against reference sources."""
    if not reference_sources:
        return 0.0

    matched_references = 0

    for reference in reference_sources:
        is_matched = any(
            calculate_iou(retrieved, reference) >= IOU_THRESHOLD
            for retrieved in retrieved_sources
        )

        if is_matched:
            matched_references += 1

    return matched_references / len(reference_sources)

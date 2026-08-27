"""Module containing NeuralChunker class.

This module provides a NeuralChunker class for splitting text into chunks using a 100% neural approach, inspired by the work of [Chonky](https://github.com/mirth/chonky).

It trains an encoder style model on the task of token-classification (think: NER) to predict the split points of a text.
"""

import importlib.util as importutil
from typing import Any, Optional, Union, cast

from chonkie.logger import get_logger
from chonkie.pipeline import chunker
from chonkie.tokenizer import TokenizerProtocol
from chonkie.types import Chunk

from .base import BaseChunker

logger = get_logger(__name__)


@chunker("neural")
class NeuralChunker(BaseChunker):
    """Class for chunking text using a complete Neural Approach.

    This has been adapted from the implementation and models provided
    by [Chonky](https://github.com/mirth/chonky). This approach uses
    a token classification model to predict the split points in a text.

    Args:
      model: The model to use for the chunker.
      device: The device to use for the chunker.
      min_characters_per_chunk: The minimum number of characters per chunk.

    """

    SUPPORTED_MODELS = [
        "mirth/chonky_distilbert_base_uncased_1",
        "mirth/chonky_modernbert_base_1",
        "mirth/chonky_modernbert_large_1",
    ]

    SUPPORTED_MODEL_STRIDES = {
        "mirth/chonky_distilbert_base_uncased_1": 256,
        "mirth/chonky_modernbert_base_1": 512,
        "mirth/chonky_modernbert_large_1": 512,
    }

    DEFAULT_MODEL = "mirth/chonky_distilbert_base_uncased_1"

    def __init__(
        self,
        model: Union[str, Any] = DEFAULT_MODEL,
        tokenizer: Optional[Union[str, Any]] = None,
        device_map: str = "auto",
        chunk_size: int = 2048,
        min_characters_per_chunk: int = 10,
        stride: Optional[int] = None,
    ) -> None:
        """Initialize the NeuralChunker object.

        Args:
          model: The model to use for the chunker.
          tokenizer: The tokenizer to use for the chunker.
          device_map: The device to use for the chunker.
          chunk_size: Maximum number of tokens per chunk.
          min_characters_per_chunk: The minimum number of characters per chunk.
          stride: The stride to use for the chunker.

        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if min_characters_per_chunk <= 0:
            raise ValueError("min_characters_per_chunk must be greater than 0")

        try:
            from transformers import (
                AutoModelForTokenClassification,
                AutoTokenizer,
                PreTrainedTokenizerFast,
                pipeline,
            )
        except ImportError as e:
            raise ImportError(
                "transformers is not installed. Please install it with `pip install chonkie[neural]`.",
            ) from e

        # Initialize the model and stride
        if isinstance(model, str):
            # Check if the model is supported
            if model not in self.SUPPORTED_MODELS:
                raise ValueError(
                    f"Model {model} is not supported. Please choose from one of the following: {self.SUPPORTED_MODELS}"
                )
            model_id = model
            if stride is None:
                stride = self.SUPPORTED_MODEL_STRIDES[model]
        elif model is not None and "transformers" in str(type(model)):
            # Assuming that the model is a transformers model already, since it has transformers in the name, teehee~
            self.model = model
            model_id = None
            # Since a custom model is provided, we need to set the stride to 0
            stride = 0 if stride is None else stride
        else:
            raise ValueError(
                "Invalid model provided. Please provide a string or a transformers.AutoModelForTokenClassification object."
            )

        # Initialize the tokenizer to pass in to the parent class
        if isinstance(tokenizer, str):
            tokenizer_id = tokenizer
        elif tokenizer is None and model_id is not None:
            tokenizer_id = model_id
        elif isinstance(tokenizer, PreTrainedTokenizerFast):
            tokenizer_id = None  # already loaded
        else:
            raise ValueError(
                "Invalid tokenizer provided. Please provide a string or a transformers.PreTrainedTokenizerFast object."
            )

        if tokenizer_id is not None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
            except OSError as e:
                raise ValueError(
                    f"Failed to load tokenizer '{tokenizer_id}'. "
                    "Check that the tokenizer name is correct."
                ) from e

        # Initialize the Parent class with the tokenizer
        super().__init__(cast(TokenizerProtocol, tokenizer))

        if model_id is not None:
            try:
                self.model = AutoModelForTokenClassification.from_pretrained(
                    model_id, device_map=device_map
                )
            except OSError as e:
                raise ValueError(
                    f"Failed to load model '{model_id}' for token-classification: {e}"
                ) from e
        # Set the attributes
        self.chunk_size = chunk_size
        self.min_characters_per_chunk = min_characters_per_chunk

        # Initialize the pipeline
        try:
            self.pipe = pipeline(
                "token-classification",
                model=self.model,
                tokenizer=tokenizer,
                device_map=device_map,
                aggregation_strategy="simple",
                stride=stride,
            )
        except Exception as e:
            raise ValueError(f"Error initializing pipeline: {e}") from e

        # Set the _use_multiprocessing value to be False
        self._use_multiprocessing = False

    @classmethod
    def _is_available(cls) -> bool:
        """Check if the dependencies are installed."""
        return importutil.find_spec("transformers") is not None

    def _get_splits(self, response: list[dict[str, Any]], text: str) -> list[str]:
        """Get the text splits from the model predictions."""
        if not text:
            return []

        splits = []
        current_index = 0
        for sample in response:
            end_index = sample["end"]
            if end_index > current_index:
                splits.append(text[current_index:end_index])
                current_index = end_index

        if current_index < len(text):
            splits.append(text[current_index:])

        return splits

    def _merge_close_spans(
        self,
        response: list[dict[str, Any]],
        text: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Filter and merge split points to respect min_characters_per_chunk.

        Args:
            response: List of span dictionaries with 'start' and 'end' keys.
            text: Optional original text being chunked, used to check boundaries against text length.

        Returns:
            Filtered list of span dictionaries.

        """
        if not response:
            return []

        text_len = len(text) if text is not None else None
        merged_response: list[dict[str, Any]] = []
        current_start = 0

        for span in response:
            end_pos = span["end"]

            # The chunk starting at current_start and ending at end_pos must have
            # at least min_characters_per_chunk characters.
            if end_pos - current_start < self.min_characters_per_chunk:
                continue

            # If text is provided, also ensure the remaining text after end_pos
            # has at least min_characters_per_chunk characters.
            if text_len is not None and (text_len - end_pos) < self.min_characters_per_chunk:
                continue

            merged_response.append(span)
            current_start = end_pos

        return merged_response

    def _get_chunks_from_splits(self, splits: list[str]) -> list[Chunk]:
        """Create a list of Chunks from the splits, applying fallback splitting if chunk_size is exceeded."""
        chunks: list[Chunk] = []
        current_index = 0

        for split in splits:
            if not split:
                continue

            tokens = self.tokenizer.encode(split)
            token_count = len(tokens)

            if token_count <= self.chunk_size:
                chunks.append(
                    Chunk(
                        text=split,
                        start_index=current_index,
                        end_index=current_index + len(split),
                        token_count=token_count,
                    )
                )
                current_index += len(split)
            else:
                # Split the segment into smaller sub-chunks respecting chunk_size
                token_groups = [
                    tokens[i : i + self.chunk_size]
                    for i in range(0, len(tokens), self.chunk_size)
                ]
                sub_texts = list(self.tokenizer.decode_batch(token_groups))

                # If the last sub-chunk is smaller than min_characters_per_chunk, merge it with previous
                if len(sub_texts) > 1 and len(sub_texts[-1]) < self.min_characters_per_chunk:
                    sub_texts[-2] += sub_texts[-1]
                    token_groups[-2].extend(token_groups[-1])
                    sub_texts.pop()
                    token_groups.pop()

                for sub_text, token_group in zip(sub_texts, token_groups):
                    sub_len = len(sub_text)
                    chunks.append(
                        Chunk(
                            text=sub_text,
                            start_index=current_index,
                            end_index=current_index + sub_len,
                            token_count=len(token_group),
                        )
                    )
                    current_index += sub_len

        return chunks

    def chunk(self, text: str) -> list[Chunk]:
        """Chunk the text into a list of chunks.

        Args:
          text: The text to chunk.

        Returns:
          A list of chunks.

        """
        if not text:
            return []

        logger.debug(f"Starting neural chunking for text of length {len(text)}")

        # If text is shorter than or equal to min_characters_per_chunk, return as single chunk
        # (unless it exceeds chunk_size tokens)
        if len(text) <= self.min_characters_per_chunk:
            token_count = self.tokenizer.count_tokens(text)
            if token_count <= self.chunk_size:
                return [
                    Chunk(
                        text=text,
                        start_index=0,
                        end_index=len(text),
                        token_count=token_count,
                    )
                ]
            else:
                return self._get_chunks_from_splits([text])

        # Get the spans
        spans = self.pipe(text)
        logger.debug(f"Model predicted {len(spans)} split points")

        # Merge close spans to ensure minimum chunk size
        merged_spans = self._merge_close_spans(spans, text=text)

        # Get the splits from the merged spans
        splits = self._get_splits(merged_spans, text)

        # Return the chunks
        chunks = self._get_chunks_from_splits(splits)
        logger.info(f"Created {len(chunks)} chunks using neural token classification")
        return chunks

    def __repr__(self) -> str:
        """Return the string representation of the object."""
        return (
            f"NeuralChunker(model={self.model},"
            f"tokenizer={self.tokenizer}, "
            f"chunk_size={self.chunk_size}, "
            f"min_characters_per_chunk={self.min_characters_per_chunk})"
        )

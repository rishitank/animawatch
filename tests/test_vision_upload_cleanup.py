"""GeminiProvider.analyze_video deletes its upload from Gemini Files on every path."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from animawatch.cache import analysis_cache
from animawatch.retry import vision_circuit
from animawatch.vision import GeminiProvider


@pytest.fixture(autouse=True)
def reset_shared_state() -> None:
    """Reset the circuit breaker and cache so no test reads another's result."""
    vision_circuit.reset()
    analysis_cache._cache.clear()


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "test.webm"
    path.write_bytes(b"fake video data")
    return path


@pytest.fixture
def client() -> Iterator[MagicMock]:
    """A Gemini client whose upload is ACTIVE at once; generation answers "Analysis result"."""
    with (
        patch("animawatch.vision.settings") as mock_settings,
        patch("animawatch.vision.genai") as mock_genai,
    ):
        mock_settings.gemini_api_key = "test-api-key"
        mock_settings.vision_model = "gemini-3.8-flash"
        mock_client = MagicMock()
        mock_client.aio.files.upload = AsyncMock(return_value=_file("ACTIVE"))
        mock_client.aio.files.delete = AsyncMock()
        response = MagicMock()
        response.text = "Analysis result"
        mock_client.aio.models.generate_content = AsyncMock(return_value=response)
        mock_genai.Client.return_value = mock_client
        yield mock_client


def _file(state: str) -> Any:
    video_file = MagicMock()
    video_file.state.name = state
    video_file.name = "test-video"
    video_file.uri = "gs://test/video.webm"
    return video_file


def _assert_every_upload_deleted(client: MagicMock) -> None:
    """One delete of the uploaded file per upload (the retry wrapper may upload again)."""
    uploads = client.aio.files.upload.await_count
    assert uploads >= 1
    assert client.aio.files.delete.await_count == uploads
    for call in client.aio.files.delete.await_args_list:
        assert call.kwargs == {"name": "test-video"}


@pytest.mark.asyncio
async def test_upload_deleted_after_success(client: MagicMock, video_path: Path) -> None:
    result = await GeminiProvider().analyze_video(video_path, "Analyze")

    assert result == "Analysis result"
    _assert_every_upload_deleted(client)


@pytest.mark.asyncio
async def test_upload_deleted_when_processing_fails(client: MagicMock, video_path: Path) -> None:
    client.aio.files.upload = AsyncMock(return_value=_file("FAILED"))

    with pytest.raises(RuntimeError, match="Video processing failed"):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client)


@pytest.mark.asyncio
async def test_upload_deleted_when_processing_times_out(
    client: MagicMock, video_path: Path
) -> None:
    client.aio.files.upload = AsyncMock(return_value=_file("PROCESSING"))
    client.aio.files.get = AsyncMock(return_value=_file("PROCESSING"))
    # Each call to the clock moves on 400 s, past the 300 s processing limit.
    ticks = iter(range(0, 10**9, 400))
    with (
        patch("animawatch.vision.time.monotonic", side_effect=lambda: next(ticks)),
        patch("animawatch.vision.asyncio.sleep", new_callable=AsyncMock),
        patch("animawatch.retry.asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(TimeoutError, match="Video processing timed out"),
    ):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client)


@pytest.mark.asyncio
async def test_upload_deleted_when_generation_fails(client: MagicMock, video_path: Path) -> None:
    client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("model unavailable"))

    with pytest.raises(RuntimeError, match="model unavailable"):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client)


@pytest.mark.asyncio
async def test_failed_delete_does_not_mask_result(client: MagicMock, video_path: Path) -> None:
    client.aio.files.delete = AsyncMock(side_effect=ValueError("403 from the Files API"))

    result = await GeminiProvider().analyze_video(video_path, "Analyze")

    assert result == "Analysis result"
    client.aio.files.delete.assert_awaited_once_with(name="test-video")


@pytest.mark.asyncio
async def test_failed_delete_does_not_mask_the_real_error(
    client: MagicMock, video_path: Path
) -> None:
    client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("model unavailable"))
    client.aio.files.delete = AsyncMock(side_effect=ValueError("403 from the Files API"))

    with pytest.raises(RuntimeError, match="model unavailable"):
        await GeminiProvider().analyze_video(video_path, "Analyze")

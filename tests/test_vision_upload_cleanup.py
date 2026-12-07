"""GeminiProvider.analyze_video deletes its upload from Gemini Files on every path after it."""

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest

from animawatch import vision
from animawatch.cache import analysis_cache
from animawatch.retry import vision_circuit
from animawatch.vision import VISION_RETRY_CONFIG, GeminiProvider

#: Calls of analyze_video's body for one call that keeps failing with a retried error.
ATTEMPTS = VISION_RETRY_CONFIG.max_retries + 1


@pytest.fixture(autouse=True)
def reset_shared_state() -> Iterator[None]:
    """Reset the circuit breaker and cache before and after, so no test affects another."""
    vision_circuit.reset()
    analysis_cache._cache.clear()
    yield
    vision_circuit.reset()
    analysis_cache._cache.clear()


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "test.webm"
    path.write_bytes(b"fake video data")
    return path


@pytest.fixture
def client() -> Iterator[MagicMock]:
    """A Gemini client whose upload is ACTIVE at once; generation answers "Analysis result".

    Retry backoff delays are zero. (Patching asyncio.sleep would patch it everywhere.)
    """
    with (
        patch("animawatch.vision.settings") as mock_settings,
        patch("animawatch.vision.genai") as mock_genai,
        patch("animawatch.retry.calculate_delay", return_value=0),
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


def _file(state: str, uri: str | None = "gs://test/video.webm") -> Any:
    video_file = MagicMock()
    video_file.state.name = state
    video_file.name = "test-video"
    video_file.uri = uri
    return video_file


def _assert_every_upload_deleted(client: MagicMock, uploads: int) -> None:
    """``uploads`` uploads, and one delete of the uploaded file for each."""
    assert client.aio.files.upload.await_count == uploads
    assert client.aio.files.delete.await_count == uploads
    for call in client.aio.files.delete.await_args_list:
        assert call.kwargs == {"name": "test-video"}


@pytest.mark.asyncio
async def test_upload_deleted_after_success(client: MagicMock, video_path: Path) -> None:
    result = await GeminiProvider().analyze_video(video_path, "Analyze")

    assert result == "Analysis result"
    _assert_every_upload_deleted(client, 1)


@pytest.mark.asyncio
async def test_upload_deleted_when_processing_fails(client: MagicMock, video_path: Path) -> None:
    client.aio.files.upload = AsyncMock(return_value=_file("FAILED"))

    with pytest.raises(RuntimeError, match="Video processing failed"):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client, 1)


@pytest.mark.asyncio
async def test_upload_deleted_when_uri_missing(client: MagicMock, video_path: Path) -> None:
    client.aio.files.upload = AsyncMock(return_value=_file("ACTIVE", uri=None))

    with pytest.raises(RuntimeError, match="Video file URI not available"):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client, 1)


@pytest.mark.asyncio
async def test_upload_deleted_when_processing_times_out(
    client: MagicMock, video_path: Path
) -> None:
    client.aio.files.upload = AsyncMock(return_value=_file("PROCESSING"))
    # Any elapsed time is over a limit below zero, so the first check times out.
    with (
        patch.object(vision, "MAX_PROCESSING_SECONDS", -1),
        pytest.raises(TimeoutError, match="Video processing timed out"),
    ):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    # TimeoutError is retried: every attempt's upload is deleted.
    _assert_every_upload_deleted(client, ATTEMPTS)


@pytest.mark.asyncio
async def test_upload_deleted_when_generation_fails(client: MagicMock, video_path: Path) -> None:
    client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("model unavailable"))

    with pytest.raises(RuntimeError, match="model unavailable"):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client, 1)


@pytest.mark.asyncio
async def test_upload_deleted_on_every_retried_attempt(client: MagicMock, video_path: Path) -> None:
    client.aio.models.generate_content = AsyncMock(side_effect=ConnectionError("reset"))

    with pytest.raises(ConnectionError):
        await GeminiProvider().analyze_video(video_path, "Analyze")
    _assert_every_upload_deleted(client, ATTEMPTS)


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


@pytest.mark.asyncio
async def test_hung_delete_gives_up_without_masking_result(
    client: MagicMock, video_path: Path
) -> None:
    async def hangs(**_: Any) -> None:
        await asyncio.Event().wait()

    client.aio.files.delete = AsyncMock(side_effect=hangs)

    with patch.object(vision, "DELETE_TIMEOUT_SECONDS", 0.01):
        result = await GeminiProvider().analyze_video(video_path, "Analyze")

    assert result == "Analysis result"


def _generation_that_waits(client: MagicMock) -> asyncio.Event:
    """Make generate_content block until cancelled; returns an event set once it is running."""
    started = asyncio.Event()

    async def waits(**_: Any) -> None:
        started.set()
        await asyncio.Event().wait()

    client.aio.models.generate_content = AsyncMock(side_effect=waits)
    return started


def _delete_that_records(client: MagicMock) -> tuple[list[str], asyncio.Event]:
    """A delete that awaits before it finishes (so a cancellation would reach it).

    Returns the names it finished deleting, and an event set once it has finished.
    """
    finished: list[str] = []
    done = asyncio.Event()

    async def delete(*, name: str) -> None:
        await asyncio.sleep(0.05)
        finished.append(name)
        done.set()

    client.aio.files.delete = AsyncMock(side_effect=delete)
    return finished, done


async def _wait_for_delete(done: asyncio.Event) -> None:
    """Wait for the delete to finish; a delete that was cancelled never sets ``done``."""
    await asyncio.wait_for(done.wait(), timeout=2)


@pytest.mark.asyncio
async def test_upload_deleted_when_task_cancelled(client: MagicMock, video_path: Path) -> None:
    started = _generation_that_waits(client)
    finished, done = _delete_that_records(client)

    task = asyncio.create_task(GeminiProvider().analyze_video(video_path, "Analyze"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _wait_for_delete(done)

    assert finished == ["test-video"]


@pytest.mark.asyncio
async def test_upload_deleted_when_anyio_scope_cancelled(
    client: MagicMock, video_path: Path
) -> None:
    """The MCP SDK cancels a request through an anyio cancel scope, which re-raises the
    cancellation at every await inside it; the delete must still finish."""
    started = _generation_that_waits(client)
    finished, done = _delete_that_records(client)
    scopes: list[anyio.CancelScope] = []

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await GeminiProvider().analyze_video(video_path, "Analyze")

    task = asyncio.create_task(request())
    await started.wait()
    scopes[0].cancel()
    await task
    await _wait_for_delete(done)

    assert finished == ["test-video"]

"""Decodes the images and audio files that clients upload to a prediction server, within limits.

The size of an upload says little about the work that it causes: compressed media can grow by orders of magnitude when it
is decoded, and one upload can be the input of many rows. The limits here therefore apply to the decoded media of all
rows of a request.
"""

import io
import logging
from dataclasses import dataclass

import torch
from PIL import Image
from torchvision.io import decode_image

from ludwig.utils.serving_limits import RequestTooLarge

logger = logging.getLogger(__name__)

MAX_IMAGE_PIXELS = 16_000_000
MAX_BATCH_PIXELS = 32_000_000
MAX_AUDIO_SECONDS = 600
MAX_BATCH_AUDIO_SECONDS = 3600
# Samples of all channels, which take four bytes each once they are decoded.
MAX_BATCH_AUDIO_SAMPLES = 64_000_000

MIN_SAMPLING_RATE = 4_000
MAX_SAMPLING_RATE = 384_000
# The resampling filter has a coefficient for each pair of the source and target rates divided by their greatest common
# divisor, so rates without a large common divisor need gigabytes. All usual rates are multiples of this step.
SAMPLING_RATE_STEP = 25


class InvalidMedia(ValueError):
    """An upload is not a supported image or audio file."""


@dataclass(frozen=True)
class MediaCost:
    """Size of a decoded upload."""

    pixels: int = 0
    audio_seconds: float = 0.0
    audio_samples: int = 0


class MediaBudget:
    """Decoded media that the rows of one request may still use.

    Example:
        >>> budget = MediaBudget()
        >>> budget.spend(MediaCost(pixels=64 * 64))
    """

    def __init__(self) -> None:
        self.pixels = MAX_BATCH_PIXELS
        self.audio_seconds = float(MAX_BATCH_AUDIO_SECONDS)
        self.audio_samples = MAX_BATCH_AUDIO_SAMPLES

    def spend(self, cost: MediaCost) -> None:
        """Takes the media of one row from the budget.

        Args:
            cost: Size of the media. Raises `RequestTooLarge` if it is more than what is left.

        Example:
            >>> MediaBudget().spend(MediaCost(audio_seconds=1.5, audio_samples=24_000))
        """
        if cost.pixels > self.pixels:
            raise RequestTooLarge("Uploaded images exceed the pixel limit.")
        if cost.audio_seconds > self.audio_seconds or cost.audio_samples > self.audio_samples:
            raise RequestTooLarge("Uploaded audio exceeds the length limit.")
        self.pixels -= cost.pixels
        self.audio_seconds -= cost.audio_seconds
        self.audio_samples -= cost.audio_samples


def decode_image_upload(image_bytes: bytearray, budget: MediaBudget) -> tuple[torch.Tensor, MediaCost]:
    """Decodes an uploaded image, after checking its size, and takes it from the budget.

    Args:
        image_bytes: Contents of the upload.
        budget: What the request may still use.

    Returns:
        The image as a tensor of channels, height and width, and its size. Raises `RequestTooLarge` if it is too large,
        and `InvalidMedia` if it is not a supported image.

    Example:
        >>> image, cost = decode_image_upload(bytearray(png_file.read()), MediaBudget())
    """
    try:
        # Restrict the header reader to formats supported by the upload decoder.
        with Image.open(io.BytesIO(image_bytes), formats=["JPEG", "PNG", "GIF", "WEBP"]) as header:
            cost = MediaCost(pixels=header.width * header.height)
            is_animated = getattr(header, "is_animated", False)
    except Image.DecompressionBombError as exc:
        raise RequestTooLarge("Uploaded image exceeds the pixel limit.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise InvalidMedia("Upload a supported image file.") from exc

    if cost.pixels > MAX_IMAGE_PIXELS:
        raise RequestTooLarge("Uploaded image exceeds the pixel limit.")
    if is_animated:
        raise InvalidMedia("Upload a single-frame image.")
    budget.spend(cost)

    try:
        return decode_image(torch.frombuffer(image_bytes, dtype=torch.uint8)), cost
    except RuntimeError as exc:
        raise InvalidMedia("Upload a supported image file.") from exc


def _is_audio_container(audio_bytes: bytes) -> bool:
    """Whether a file starts like one of the audio containers, all of which hold their own samples.

    The decoder also understands formats that refer to other files, such as playlists, and picks one by the contents.
    """
    view = memoryview(audio_bytes)
    # The decoder skips such tags before it looks at the contents. Their size has seven bits in each of four bytes.
    while len(view) >= 10 and view[:3] == b"ID3":
        size = 0
        for byte in view[6:10]:
            size = size << 7 | byte & 0x7F
        view = view[10 + size + (10 if view[5] & 0x10 else 0) :]

    header = bytes(view[:12])
    return (
        header.startswith((b"fLaC", b"OggS", b"NIST_1A", b"\x1a\x45\xdf\xa3"))
        or (header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE")
        or (header[:4] == b"FORM" and header[8:12] in (b"AIFF", b"AIFC"))
        or header[4:8] == b"ftyp"
        # Frames of MP3 and AAC files start with at least eleven set bits.
        or (len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0)
    )


def decode_audio_upload(audio_bytes: bytes, budget: MediaBudget) -> tuple[torch.Tensor, int, MediaCost]:
    """Decodes an uploaded audio file, no further than the limits allow, and takes it from the budget.

    Args:
        audio_bytes: Contents of the upload.
        budget: What the request may still use.

    Returns:
        The samples as a tensor of channels and time, the sampling rate, and the size. Raises `RequestTooLarge` if it is
        too long, and `InvalidMedia` if it is not a supported audio file.

    Example:
        >>> samples, sampling_rate, cost = decode_audio_upload(wav_file.read(), MediaBudget())
    """
    from torchcodec.decoders import AudioDecoder

    if not _is_audio_container(audio_bytes):
        raise InvalidMedia("Upload a supported audio file.")
    try:
        decoder = AudioDecoder(audio_bytes)
        sampling_rate = decoder.metadata.sample_rate
        num_channels = decoder.metadata.num_channels
    except (RuntimeError, ValueError) as exc:
        raise InvalidMedia("Upload a supported audio file.") from exc
    if not sampling_rate or not num_channels:
        raise InvalidMedia("Upload a supported audio file.")
    if not MIN_SAMPLING_RATE <= sampling_rate <= MAX_SAMPLING_RATE or sampling_rate % SAMPLING_RATE_STEP:
        raise InvalidMedia(
            f"Upload audio with a sampling rate from {MIN_SAMPLING_RATE} to {MAX_SAMPLING_RATE} Hz that is a multiple "
            f"of {SAMPLING_RATE_STEP} Hz, found {sampling_rate} Hz."
        )

    # The length in the header can be missing or wrong, so decoding itself stops soon after the limit.
    max_seconds = min(MAX_AUDIO_SECONDS, budget.audio_seconds, budget.audio_samples / (sampling_rate * num_channels))
    try:
        samples = decoder.get_samples_played_in_range(0.0, max_seconds + 0.1).data
    except (RuntimeError, ValueError, IndexError) as exc:
        raise InvalidMedia("Upload a supported audio file.") from exc
    if not samples.shape[-1]:
        raise InvalidMedia("Upload a supported audio file.")
    cost = MediaCost(audio_seconds=samples.shape[-1] / sampling_rate, audio_samples=samples.numel())
    if cost.audio_seconds > MAX_AUDIO_SECONDS:
        raise RequestTooLarge("Uploaded audio exceeds the length limit.")
    budget.spend(cost)
    return samples, sampling_rate, cost

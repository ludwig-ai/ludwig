"""Decodes the images and audio files that clients upload to a prediction server, within limits.

The size of an upload says little about the work that it causes: compressed media can grow by orders of magnitude when it
is decoded, and one upload can be the input of many rows. The limits here therefore apply to the decoded media of all
rows of a request.
"""

import io
import logging
import math
from dataclasses import dataclass

import torch
from PIL import Image

from ludwig.utils.image_utils import decode_image_bytes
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
# divisor. Usual pairs of rates have less than a million, others need gigabytes. The filter is computed for each row.
MAX_FILTER_COEFFICIENTS = 16_000_000
MAX_BATCH_FILTER_COEFFICIENTS = 512_000_000


class InvalidMedia(ValueError):
    """An upload is not a supported image or audio file."""


@dataclass(frozen=True)
class MediaCost:
    """Size of a decoded upload."""

    pixels: int = 0
    audio_seconds: float = 0.0
    audio_samples: int = 0
    filter_coefficients: int = 0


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
        self.filter_coefficients = MAX_BATCH_FILTER_COEFFICIENTS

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
        if cost.filter_coefficients > self.filter_coefficients:
            raise RequestTooLarge("Uploaded audio has sampling rates that need too much work to convert.")
        self.filter_coefficients -= cost.filter_coefficients
        self.pixels -= cost.pixels
        self.audio_seconds -= cost.audio_seconds
        self.audio_samples -= cost.audio_samples


def check_image_upload(image_bytes: bytearray, budget: MediaBudget) -> MediaCost:
    """Checks the size and the contents of an uploaded image, and takes it from the budget.

    Args:
        image_bytes: Contents of the upload.
        budget: What the request may still use.

    Returns:
        The size of the image. Raises `RequestTooLarge` if it is too large, and `InvalidMedia` if it is not a supported
        image.

    Example:
        >>> cost = check_image_upload(bytearray(png_file.read()), MediaBudget())
    """
    try:
        # Restrict the header reader to formats supported by the upload decoder.
        with Image.open(io.BytesIO(image_bytes), formats=["JPEG", "PNG", "GIF", "WEBP"]) as header:
            cost = MediaCost(pixels=header.width * header.height)
            # Phones add pictures to JPEG files, which decoders of JPEG ignore.
            is_animated = header.format != "MPO" and getattr(header, "is_animated", False)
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
        image = decode_image_bytes(torch.frombuffer(image_bytes, dtype=torch.uint8))
    except (RuntimeError, ValueError) as exc:  # TorchCodec raises ValueError for formats it does not decode
        raise InvalidMedia("Upload a supported image file.") from exc
    if image.shape[-2] * image.shape[-1] > cost.pixels:  # the two decoders disagree about the size
        raise InvalidMedia("Upload a supported image file.")
    return cost


# Starts of the containers that hold their own samples.
_AUDIO_SIGNATURES = (
    b"fLaC",
    b"OggS",
    b"NIST_1A",
    b"\x1a\x45\xdf\xa3",  # Matroska and WebM
    b"\x30\x26\xb2\x75\x8e\x66\xcf\x11",  # WMA
    b"riff\x2e\x91\xcf\x11",  # Wave64
    b".snd",
    b"caff",
    b"TTA1",
    b"wvpk",
    b"Creative Voice File\x1a",
    b"#!AMR",
    b"\x0b\x77",  # AC-3
)
# Text, in lower case, that the decoder needs to take a file for a description of streams, wherever it is in the file. All
# are long enough not to be in compressed audio by chance.
_STREAM_DESCRIPTIONS = (
    b"c=in ip",
    b"dash:profile",
    b"profile:dash1",
    b"<smoothstreamingmedia",
    b"<compositionplaylist",
)
_TRANSPORT_STREAM_PACKET_SIZE = 188


def _is_audio_frame(header: bytes) -> bool:
    """Whether a file starts with the header of an MP3 or AAC frame."""
    if len(header) < 3 or header[0] != 0xFF or header[1] & 0xE0 != 0xE0:
        return False
    version, layer = header[1] >> 3 & 3, header[1] >> 1 & 3
    if layer == 0:  # no layer of MPEG audio, but what AAC frames have there, after a twelfth set bit
        return header[1] & 0xF0 == 0xF0
    has_valid_rates = header[2] >> 4 != 0xF and header[2] >> 2 & 3 != 3
    return version != 1 and has_valid_rates


def _is_audio_container(audio_bytes: bytes) -> bool:
    """Whether a file is one of the audio containers, all of which hold their own samples.

    The decoder also understands formats that refer to other files, such as playlists, and picks one by the contents.
    """
    lowercase_bytes = audio_bytes.lower()
    if any(description in lowercase_bytes for description in _STREAM_DESCRIPTIONS):
        return False
    view = memoryview(audio_bytes)
    # Some encoders write zeros before the first tag or frame.
    first_bytes = bytes(view[:65536]).lstrip(b"\0")
    if first_bytes.startswith(b"ID3"):
        view = view[min(len(view), 65536) - len(first_bytes) :]
    # The decoder skips such tags before it looks at the contents. Their size has seven bits in each of four bytes.
    while len(view) >= 10 and view[:3] == b"ID3":
        size = 0
        for byte in view[6:10]:
            size = size << 7 | byte & 0x7F
        view = view[10 + size + (10 if view[5] & 0x10 else 0) :]

    header = bytes(view[:24])
    first_packets = bytes(view[: 3 * _TRANSPORT_STREAM_PACKET_SIZE])
    return (
        header.startswith(_AUDIO_SIGNATURES)
        or (header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE")
        or (header[:4] == b"FORM" and header[8:12] in (b"AIFF", b"AIFC"))
        # The first box of an MP4 file is a short list of its brands.
        or (header[4:8] == b"ftyp" and 8 <= int.from_bytes(header[:4], "big") <= 1024)
        or first_packets[::_TRANSPORT_STREAM_PACKET_SIZE] == b"\x47" * 3
        or _is_audio_frame(bytes(view[:65536]).lstrip(b"\0")[:3])
    )


def _count_filter_coefficients(sampling_rate: int, target_sampling_rate: int) -> int:
    """Size of the filter that converts audio from one sampling rate to another."""
    if target_sampling_rate == sampling_rate:
        return 0
    divisor = math.gcd(sampling_rate, target_sampling_rate)
    return (sampling_rate // divisor) * (target_sampling_rate // divisor)


def decode_audio_upload(
    audio_bytes: bytes, budget: MediaBudget, target_sampling_rates: tuple[int, ...] = ()
) -> tuple[torch.Tensor, int, MediaCost]:
    """Decodes an uploaded audio file, no further than the limits allow, and takes it from the budget.

    Args:
        audio_bytes: Contents of the upload.
        budget: What the request may still use.
        target_sampling_rates: Rates that preprocessing converts the audio to, if it does not keep the rate.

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
    if not MIN_SAMPLING_RATE <= sampling_rate <= MAX_SAMPLING_RATE:
        raise InvalidMedia(
            f"Upload audio with a sampling rate from {MIN_SAMPLING_RATE} to {MAX_SAMPLING_RATE} Hz, "
            f"found {sampling_rate} Hz."
        )
    filter_coefficients = sum(_count_filter_coefficients(sampling_rate, target) for target in target_sampling_rates)
    if filter_coefficients > MAX_FILTER_COEFFICIENTS:
        raise InvalidMedia(
            f"Upload audio with a usual sampling rate, such as {target_sampling_rates[0]} Hz, found {sampling_rate} Hz."
        )

    # The length in the header can be missing or wrong, so decoding itself stops soon after the limit.
    max_seconds = min(MAX_AUDIO_SECONDS, budget.audio_seconds, budget.audio_samples / (sampling_rate * num_channels))
    try:
        samples = decoder.get_samples_played_in_range(0.0, max_seconds + 0.1).data
    except (RuntimeError, ValueError, IndexError) as exc:
        raise InvalidMedia("Upload a supported audio file.") from exc
    if not samples.shape[-1]:
        raise InvalidMedia("Upload a supported audio file.")
    cost = MediaCost(
        audio_seconds=samples.shape[-1] / sampling_rate,
        audio_samples=samples.numel(),
        filter_coefficients=filter_coefficients,
    )
    if cost.audio_seconds > MAX_AUDIO_SECONDS:
        raise RequestTooLarge("Uploaded audio exceeds the length limit.")
    budget.spend(cost)
    return samples, sampling_rate, cost

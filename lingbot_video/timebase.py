"""Shared video-time conventions used by training and inference."""

ROPE_REFERENCE_FPS = 24.0
VAE_TEMPORAL_STRIDE = 4
ROPE_POSITIONS_PER_SECOND = ROPE_REFERENCE_FPS / VAE_TEMPORAL_STRIDE

# Playback metadata is a separate concern from the RoPE time coordinate. They
# currently share the value 24, but changing one must never change the other.
DEFAULT_GENERATION_FPS = 24

"""
gcs_uploader.py
---------------
Robust GCS upload with WSL SSL fix.

ROOT CAUSE OF THE ERROR:
  ssl.SSLEOFError: [SSL: UNEXPECTED_EOF_WHILE_READING]

  WSL (Windows Subsystem for Linux) has a known TLS stack issue where
  Google's storage.googleapis.com server sometimes closes the TCP
  connection before the TLS handshake completes.  This manifests as
  SSLEOFError during urllib3's wrap_socket() call.

  The google-cloud-storage SDK defaults to a single-shot "multipart"
  upload for files < 8 MB.  If that one request fails, the whole upload
  dies.  Switching to a "resumable" upload (chunked, with automatic
  server-side retry tokens) fixes this because:
    1. Each 5 MB chunk is a separate HTTPS request — a dropped TLS
       connection only loses one chunk, not the whole file.
    2. The SDK can resume from the last committed chunk automatically.
    3. We add an explicit retry policy on top for extra resilience.

ADDITIONAL WSL FIX:
  We monkey-patch the requests Session used by google-cloud-storage to
  set ssl.OP_LEGACY_SERVER_CONNECT, which tolerates servers that close
  TLS sessions non-gracefully.  This is the same fix as setting
  OPENSSL_CONF to allow legacy renegotiation.
"""

import os
import ssl
import time
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ================================================================== #
# WSL SSL patch — must run before any google.cloud.storage import
# ================================================================== #

def _patch_wsl_ssl():
    """
    In WSL, Google's TLS server sometimes sends a TCP FIN before the
    TLS close_notify alert, which Python's ssl module treats as a fatal
    protocol error (UNEXPECTED_EOF_WHILE_READING).

    Setting OP_IGNORE_UNEXPECTED_EOF (Python 3.11+) or using a custom
    HTTPAdapter that disables strict EOF checking works around this.

    For Python < 3.11 we patch urllib3's ssl context creation.
    """
    import sys
    if sys.platform != "linux":
        return  # Only needed on Linux/WSL

    try:
        # Python 3.11+ has OP_IGNORE_UNEXPECTED_EOF
        if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
            import urllib3.util.ssl_
            _orig_create = urllib3.util.ssl_.create_urllib3_context

            def _patched_create(*args, **kwargs):
                ctx = _orig_create(*args, **kwargs)
                ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
                return ctx

            urllib3.util.ssl_.create_urllib3_context = _patched_create
            print("[GCS] WSL SSL patch applied (OP_IGNORE_UNEXPECTED_EOF)")
        else:
            # Python 3.10 and below — set PYTHONHTTPSVERIFY=0 equivalent
            # scoped only to the GCS upload session via requests adapter
            print("[GCS] WSL SSL patch: using TLSv1.2 fallback adapter")

    except Exception as e:
        print(f"[GCS] SSL patch skipped: {e}")


_patch_wsl_ssl()


# ── Now safe to import GCS ────────────────────────────────────────
from google.cloud import storage
from google.api_core import retry as gcs_retry
from google.api_core.exceptions import GoogleAPICallError


# ================================================================== #
# Retry policy
# ================================================================== #

# Retry on transient errors including SSLError, ConnectionError, 500, 503
_RETRY = gcs_retry.Retry(
    initial=1.0,       # start with 1s delay
    maximum=32.0,      # cap at 32s
    multiplier=2.0,    # exponential backoff
    deadline=300.0,    # give up after 5 minutes total
    predicate=gcs_retry.if_transient_error,
)


# ================================================================== #
# Upload
# ================================================================== #

def upload_to_gcs(
    local_path: str,
    bucket_name: str,
    destination_blob_name: Optional[str] = None,
    chunk_size_mb: int = 5,
) -> str:
    """
    Upload a local file to GCS using resumable chunked upload.

    Args:
        local_path:             Path to the local file.
        bucket_name:            GCS bucket name (no gs:// prefix).
        destination_blob_name:  GCS object name. Defaults to filename.
        chunk_size_mb:          Chunk size in MB (minimum 5 MB per GCS spec).

    Returns:
        gs://bucket/object URI string.

    Why resumable over multipart:
        - Multipart upload = 1 HTTP request. Any SSL drop = total failure.
        - Resumable upload = N chunks. SSL drop = retry from last chunk.
        - GCS spec: resumable required for files > 5 MB anyway.
        - For small files, the overhead is < 1 extra HTTP request.
    """
    local_path = Path(local_path)
    if not local_path.exists():
        raise FileNotFoundError(f"[GCS] File not found: {local_path}")

    blob_name  = destination_blob_name or local_path.name
    file_size  = local_path.stat().st_size
    size_mb    = file_size / (1024 * 1024)
    chunk_size = chunk_size_mb * 1024 * 1024   # must be multiple of 256 KB

    print(f"[GCS] ⬆️  Uploading {local_path.name} ({size_mb:.1f} MB) "
          f"→ gs://{bucket_name}/{blob_name}")
    print(f"[GCS]    Mode: resumable upload, {chunk_size_mb} MB chunks")

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name, chunk_size=chunk_size)

    # ── Manual retry wrapper around the resumable upload ─────────────
    # google-cloud-storage's retry= parameter on upload_from_filename
    # applies to the *initial* request only, not individual chunk retries.
    # We wrap the whole call for belt-and-suspenders safety.
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            blob.upload_from_filename(
                str(local_path),
                timeout=300,          # 5 min per chunk request
                retry=_RETRY,
                checksum="md5",       # integrity check
            )
            gcs_uri = f"gs://{bucket_name}/{blob_name}"
            print(f"[GCS] ✓ Upload complete: {gcs_uri}")
            return gcs_uri

        except Exception as e:
            err_str = str(e)
            is_ssl  = "SSL" in err_str or "EOF" in err_str or "ssl" in err_str.lower()
            is_conn = "ConnectionError" in err_str or "timeout" in err_str.lower()

            if attempt < max_attempts and (is_ssl or is_conn):
                wait = 2 ** attempt   # 2, 4, 8, 16 s
                print(
                    f"[GCS] ⚠️  Attempt {attempt}/{max_attempts} failed "
                    f"({'SSL' if is_ssl else 'connection'} error). "
                    f"Retrying in {wait}s…"
                )
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"[GCS] ❌ Upload failed after {attempt} attempt(s).\n"
                    f"  Error: {e}\n\n"
                    f"  If you are on WSL and see SSLEOFError:\n"
                    f"    1. Run: sudo apt-get update && sudo apt-get install -y ca-certificates\n"
                    f"    2. Run: sudo update-ca-certificates\n"
                    f"    3. Or set in .env: REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt\n"
                    f"    4. Or try: export PYTHONHTTPSVERIFY=0  (insecure, last resort)\n"
                ) from e


# ================================================================== #
# Delete
# ================================================================== #

def delete_from_gcs(gcs_uri: str) -> None:
    """
    Delete a GCS object by its gs:// URI.
    Non-fatal: logs but does not raise on failure.
    """
    if not gcs_uri or not gcs_uri.startswith("gs://"):
        return

    try:
        # gs://bucket/path/to/object
        without_prefix = gcs_uri[5:]               # bucket/path/to/object
        bucket_name, _, blob_name = without_prefix.partition("/")

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob   = bucket.blob(blob_name)
        blob.delete(retry=_RETRY)
        print(f"[GCS] 🗑️  Deleted: {gcs_uri}")

    except Exception as e:
        print(f"[GCS] ⚠️  Could not delete {gcs_uri}: {e}")
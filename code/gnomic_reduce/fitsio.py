"""Stream reader for GNOMIC FITS files, plain or gzip-compressed.

A file is read header block by header block and frame by frame, so neither a 3.4 GB file nor
its ``.gz`` copy is ever held in memory or decompressed past what is asked for. Frames come out
in the detector picture D (``layout``), as float32, for full frames (1024 x 4096 as read) and for
gamma's subframe files (stored in D already, with their origin in the GSUB_X0 and GSUB_Y0
cards).
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

import numpy as np
from astropy.io import fits

from .layout import raw_to_detector

BLOCK = 2880
DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def open_stream(path: str):
    """Open a FITS file, plain or gzip, as a forward-reading binary stream.

    Parameters
    ----------
    path : str
        File path; a name ending in ``.gz`` is read through gzip.

    Returns
    -------
    fh : file object
        Binary stream; the caller closes it.
    """
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def read_header(fh) -> Optional[fits.Header]:
    """Read one FITS header from the stream's position.

    Parameters
    ----------
    fh : file object
        Binary stream at the start of a header.

    Returns
    -------
    header : astropy.io.fits.Header or None
        The header, or None at the end of the file. A header cut short raises EOFError.
    """
    blocks = []
    while True:
        blk = fh.read(BLOCK)
        if not blk:
            if blocks:
                raise EOFError("file ends inside a header")
            return None
        if len(blk) < BLOCK:
            raise EOFError("file ends inside a header block")
        blocks.append(blk)
        for i in range(0, BLOCK, 80):
            if blk[i:i + 8] == b"END     ":
                return fits.Header.fromstring(b"".join(blocks).decode("ascii", "replace"))


def data_bytes(h: fits.Header) -> int:
    """Return an HDU's data size, padded to whole 2880-byte blocks.

    Parameters
    ----------
    h : astropy.io.fits.Header
        The HDU's header.

    Returns
    -------
    size : int
        Bytes from the end of the header to the next HDU.
    """
    naxis = int(h.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = 1
    for i in range(1, naxis + 1):
        n *= int(h.get(f"NAXIS{i}", 0))
    size = abs(int(h["BITPIX"])) // 8 * int(h.get("GCOUNT", 1)) * (int(h.get("PCOUNT", 0)) + n)
    return -(-size // BLOCK) * BLOCK


def is_image(h: fits.Header) -> bool:
    """Tell whether an HDU is an image of at least 2 axes.

    Parameters
    ----------
    h : astropy.io.fits.Header
        The HDU's header.

    Returns
    -------
    image : bool
        True for a primary or IMAGE extension HDU with NAXIS >= 2.
    """
    xt = h.get("XTENSION")
    ok = ("SIMPLE" in h) if xt is None else (str(xt).strip() == "IMAGE")
    return ok and int(h.get("NAXIS", 0)) >= 2


@dataclass
class FileLayout:
    """Where a file's frames lie and how they are stored.

    Parameters
    ----------
    path : str
        File path.
    headers : list of astropy.io.fits.Header
        Headers read up to and including the frames' HDU, in order.
    nframes : int
        Frames in the frames' HDU (NAXIS3, or 1 for a 2-axis image).
    ny, nx : int
        Stored frame size (NAXIS2, NAXIS1).
    full : bool
        True for frames as read (1024 x 4096), False for a subframe stored in D.
    x0, y0 : int
        Detector X and Y of the stored frame's pixel (0, 0) after conversion to D; 0 for full
        frames.
    dtype : str
        Stored numpy type, big-endian.
    bscale, bzero : float
        Scaling of the stored values.
    data_offset : int
        Byte offset of the frames' data in the uncompressed stream.
    """

    path: str
    headers: List[fits.Header] = field(default_factory=list)
    nframes: int = 0
    ny: int = 0
    nx: int = 0
    full: bool = True
    x0: int = 0
    y0: int = 0
    dtype: str = ">i2"
    bscale: float = 1.0
    bzero: float = 0.0
    data_offset: int = 0

    @property
    def shape_d(self) -> Tuple[int, int]:
        """Frame shape in D, (rows Y, columns X).

        Returns
        -------
        shape : tuple of int
            (2048, 2048) for full frames, (ny, nx) for subframes.
        """
        return (2048, 2048) if self.full else (self.ny, self.nx)

    def card(self, key: str, default=None):
        """Return a keyword's value from the first header that has it.

        Parameters
        ----------
        key : str
            FITS keyword.
        default : any, optional
            Returned when no header has it.

        Returns
        -------
        value : any
            The value or ``default``.
        """
        for h in self.headers:
            if key in h:
                return h[key]
        return default


def read_layout(path: str) -> FileLayout:
    """Read a file's headers up to its frames.

    Parameters
    ----------
    path : str
        GNOMIC FITS file.

    Returns
    -------
    lay : FileLayout
        Headers and frame layout. Raises ValueError when the file holds no image of 2 or more
        axes, EOFError when it ends inside a header.
    """
    lay = FileLayout(path=path)
    with open_stream(path) as fh:
        pos = 0
        while True:
            h = read_header(fh)
            if h is None:
                raise ValueError(f"{path}: no image HDU")
            pos = fh.tell()
            lay.headers.append(h)
            if is_image(h):
                naxis = int(h["NAXIS"])
                lay.nx, lay.ny = int(h["NAXIS1"]), int(h["NAXIS2"])
                lay.nframes = int(h["NAXIS3"]) if naxis >= 3 else 1
                lay.dtype = DTYPES[int(h["BITPIX"])]
                lay.bscale = float(h.get("BSCALE", 1.0))
                lay.bzero = float(h.get("BZERO", 0.0))
                lay.data_offset = pos
                lay.full = (lay.ny, lay.nx) == (1024, 4096)
                if not lay.full:
                    x0 = lay.card("GSUB_X0")
                    y0 = lay.card("GSUB_Y0")
                    if x0 is None and lay.card("LTV1") is not None:
                        x0, y0 = -float(lay.card("LTV1")), -float(lay.card("LTV2"))
                    lay.x0, lay.y0 = int(round(float(x0 or 0))), int(round(float(y0 or 0)))
                return lay
            n = data_bytes(h)
            if path.endswith(".gz"):
                fh.seek(n, 1)
            else:
                fh.seek(pos + n)


def iter_frames(lay: FileLayout, start: int = 0, stop: Optional[int] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield a file's frames in the detector picture D.

    Parameters
    ----------
    lay : FileLayout
        The file's layout (``read_layout``).
    start : int, default 0
        First frame index.
    stop : int, optional
        One past the last frame index; default all frames.

    Yields
    ------
    index : int
        Frame index in the file.
    frame : ndarray of float32, shape (ny_d, nx_d)
        The frame in D (``lay.shape_d``), BSCALE and BZERO applied. A file cut short raises
        EOFError at the frame that is missing.
    """
    stop = lay.nframes if stop is None else min(stop, lay.nframes)
    nb = lay.ny * lay.nx * np.dtype(lay.dtype).itemsize
    with open_stream(lay.path) as fh:
        fh.seek(lay.data_offset + start * nb)   # gzip: forward seek by decompressing
        for i in range(start, stop):
            buf = fh.read(nb)
            if len(buf) < nb:
                raise EOFError(f"{lay.path}: file ends inside frame {i}")
            a = np.frombuffer(buf, dtype=lay.dtype).reshape(lay.ny, lay.nx).astype(np.float32)
            if lay.bscale != 1.0:
                a *= np.float32(lay.bscale)
            if lay.bzero != 0.0:
                a += np.float32(lay.bzero)
            yield i, (np.ascontiguousarray(raw_to_detector(a)) if lay.full else a)


def place(frame: np.ndarray, lay: FileLayout, fill: float = np.nan) -> np.ndarray:
    """Put a frame in D into a full 2048 x 2048 detector image.

    Parameters
    ----------
    frame : ndarray, shape (ny_d, nx_d)
        Frame in D as ``iter_frames`` yields it.
    lay : FileLayout
        Its file's layout.
    fill : float, default NaN
        Value outside a subframe.

    Returns
    -------
    full : ndarray of float32, shape (2048, 2048)
        The frame itself for a full frame, else the subframe at (y0, x0) in a ``fill`` image.
    """
    if lay.full:
        return frame
    out = np.full((2048, 2048), fill, dtype=np.float32)
    out[lay.y0:lay.y0 + lay.ny, lay.x0:lay.x0 + lay.nx] = frame
    return out

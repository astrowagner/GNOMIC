"""GNOMIC imaging reduction without chopping, modeled on reduce_nomic.

The stages turn one dataset of raw GNOMIC files into aligned, centered, frame-selected and
time-binned cubes per aperture, with parallactic angles and median PSFs, under the product
names KLIP-TPE reads. Before the cut they replace reduce_nomic's chop stages: dark subtraction,
coadds of consecutive frames, star and nod finding, and background subtraction from the other
nod position. After the cut they call reduce_nomic's own align, center, pre-clean, pre-binning,
replacement and clean code.

Modules
-------
fitsio      Stream reader for plain and gzip GNOMIC files; frames in detector X/Y.
layout      Detector layouts: frame as read, cold-test array, detector picture.
config      Settings: defaults, a per-dataset JSON file and command-line overrides.
inventory   Files of a dataset and their header values.
calib       Master dark and temporal noise from dark files.
badpix      Bit-flag bad-pixel mask from darks (and sky, for the response flags).
coadd       Dark-subtracted coadds of consecutive frames, memory-mapped.
stars       Star positions per coadd, apertures and nod positions.
background  Background from the other nod position, row destriping and bad-pixel fill.
angles      Parallactic angle of each coadd, from the headers or computed.
products    Cut, align, center, select, bin and write the per-aperture products.
pipeline    The driver that runs the stages in order.
cli         The ``reduce-gnomic`` command.
"""

__version__ = "0.1.0"

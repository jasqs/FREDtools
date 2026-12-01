from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def _isTIFF(fileName: PathLike, raiseError: bool = False) -> bool:
    """Check if the file exists and is a TIFF file (it starts with the TIFF or BigTIFF magic) and raise error if requested."""
    import os

    if not os.path.exists(fileName):
        if raiseError:
            raiseLogged(FileNotFoundError(f"The file '{fileName}' does not exist."))
        return False

    isTIFF = False
    if os.path.isfile(fileName):
        with open(fileName, "rb") as file:
            isTIFF = file.read(4) in [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"]

    if not isTIFF and raiseError:
        raiseLogged(TypeError(f"The file '{fileName}' is not a TIFF file."))

    return isTIFF


def _getTIFFTags(fileName: PathLike) -> tuple[dict[str, Any], int]:
    """Get the tags of the first page of a TIFF file, named where possible, and the number of pages."""
    from PIL import Image, TiffImagePlugin, UnidentifiedImageError

    try:
        with Image.open(fileName, formats=["TIFF"]) as imgPIL:
            imgPIL = cast(TiffImagePlugin.TiffImageFile, imgPIL)
            return imgPIL.tag_v2.named(), imgPIL.n_frames
    except UnidentifiedImageError:
        raiseLogged(TypeError(f"The structure or the pixel type of the TIFF file '{fileName}' is not supported."))
    except (OSError, Image.DecompressionBombError) as error:
        raiseLogged(error)


@overload
def readTIFF(fileNames: PathLike, displayInfo: bool = False) -> SITKImage: ...  # type: ignore


@overload
def readTIFF(fileNames: Iterable[PathLike], displayInfo: bool = False) -> tuple[SITKImage, ...]: ...


def readTIFF(fileNames: Iterable[PathLike] | PathLike, displayInfo: bool = False) -> SITKImage | tuple[SITKImage, ...]:
    """Read TIFF image to SimpleITK image object.

    The function reads a single TIFF file or an iterable of TIFF files, for instance
    scans of radiochromic films, and creates an instance or tuple of instances
    of a SimpleITK object describing a 2D image. The pixel size is calculated
    from the resolution (DPI) saved in the file, the image is centered at (0, 0)
    unless the file defines its position, and the image is not rotated.

    Parameters
    ----------
    fileNames : string or array_like
        A path or an iterable (list, tuple, etc.) of paths to TIFF file.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image or tuple
        Object or tuple of objects of a SimpleITK 2D image.

    Raises
    ------
    FileNotFoundError
        If a file does not exist.
    TypeError
        If a file is not a TIFF file, or if its structure or pixel type
        is not supported.
    NotImplementedError
        If a file has more than one page.
    RuntimeError
        If a file cannot be read by SimpleITK.

    See Also
    --------
    SimpleITK.ReadImage : SimpleITK routine for reading files.
    expandDimsImg : expand the dimension of an image, e.g. from a 2D image to a 3D slice.

    Notes
    -----
    The pixel values are read with the TIFF reader of SimpleITK and the geometry
    of the image is taken from the tags of the file:

    * the pixel size in mm is calculated from the `XResolution`, `YResolution`
      and `ResolutionUnit` tags, i.e. from the number of pixels per inch (DPI)
      or per centimeter. The unit is inch when the `ResolutionUnit` tag is missing.
      If the file does not define the resolution or its unit, the pixel size
      is set to 1 mm and a warning is logged,
    * the image is centered, i.e. ``fredtools.getImageCenter`` is (0, 0), unless
      the file has the `XPosition` and `YPosition` tags (and defines the pixel size).
      These tags describe the position of the left and top edges of the image,
      therefore ``fredtools.getExtent`` starts at this position. The way the position
      was determined is logged at the debug level,
    * the direction of the image is identity. The rows are in the order of the file,
      therefore the first row of the image is the top of the scan and has the lowest
      Y coordinate,
    * a color file (e.g. RGB) is read to a vector image with one component per channel,
      and the pixel values are not converted or scaled,
    * the text tags of the file (e.g. `ImageDescription`, `Software` or `Artist`)
      are available in the metadata of the image.

    Multi-page TIFF files are not supported, and neither are the files for which
    SimpleITK cannot return the pixel values as they are stored (e.g. tiled, 1-bit,
    planar or indexed-color files).

    The tags are read with the Pillow library, which refuses to open images above
    about 179 megapixels and warns above about 89 megapixels. The limit can be lifted
    with ``PIL.Image.MAX_IMAGE_PIXELS = None`` before calling the function.
    """
    import numpy as np
    import fredtools as ft
    import SimpleITK as sitk
    from fractions import Fraction

    # if fileName is a single string then make it a single element list
    if isinstance(fileNames, PathLike):
        fileNames = [fileNames]
    fileNames = list(fileNames)

    pixelKinds = {"u": "unsigned integer", "i": "signed integer", "f": "float"}

    imgs = []
    for fileName in fileNames:
        _isTIFF(fileName, raiseError=True)
        tags, pagesNo = _getTIFFTags(fileName)

        if pagesNo > 1:
            raiseLogged(NotImplementedError(f"The file '{fileName}' has {pagesNo} pages. Multi-page TIFF files are not supported."))

        try:
            img = sitk.ReadImage(str(fileName), imageIO="TIFFImageIO")
        except RuntimeError as error:
            raiseLogged(error)

        # check if the pixels were read as they are stored (SimpleITK converts some files, e.g. the tiled ones, to 8-bit RGBA)
        pixelStored = (int(tags.get("SamplesPerPixel", 1)), int(np.atleast_1d(tags.get("BitsPerSample", 1))[0]), {2: "i", 3: "f"}.get(int(np.atleast_1d(tags.get("SampleFormat", 1))[0]), "u"))
        pixelRead = (img.GetNumberOfComponentsPerPixel(), img.GetSizeOfPixelComponent() * 8, sitk.GetArrayViewFromImage(img).dtype.kind)
        if pixelStored != pixelRead:
            raiseLogged(TypeError(f"The pixels of the file '{fileName}' cannot be read as they are stored: the file holds {pixelStored[0]} x {pixelStored[1]}-bit {pixelKinds[pixelStored[2]]} values per pixel "
                                  f"and {pixelRead[0]} x {pixelRead[1]}-bit {pixelKinds.get(pixelRead[2], pixelRead[2])} values were read. Tiled, 1-bit, planar and indexed-color TIFF files are not supported."))

        # resolution and position tags as fractions (a tag which is missing or is not a number is skipped)
        tagValues: dict[str, Fraction] = {}
        for tagName in ["XResolution", "YResolution", "XPosition", "YPosition"]:
            try:
                tagValues[tagName] = Fraction(tags[tagName].numerator, tags[tagName].denominator)
            except (KeyError, AttributeError, TypeError, ValueError, ZeroDivisionError):
                continue

        # length of the resolution unit in mm (the unit is inch when the tag is missing, and zero means no physical unit)
        unitName, unitLength = {2: ("inch", Fraction(254, 10)), 3: ("cm", Fraction(10))}.get(tags.get("ResolutionUnit", 2), ("none", Fraction(0)))

        # pixel size from the resolution
        isPixelSize = unitLength > 0 and all(tagValues.get(tagName, 0) > 0 for tagName in ["XResolution", "YResolution"])
        if isPixelSize:
            spacing = [unitLength / tagValues[tagName] for tagName in ["XResolution", "YResolution"]]
            _logger.debug(f"The pixel size of '{fileName}' was calculated from the resolution of {float(tagValues['XResolution']):g} x {float(tagValues['YResolution']):g} pixels per {unitName}.")
        else:
            spacing = [Fraction(1), Fraction(1)]
            _logger.warning(f"The file '{fileName}' does not define the pixel size (the resolution or its unit is missing). The pixel size was set to 1 mm.")

        # position from the position tags, which describe the left and top edges of the image, or the image center at (0, 0)
        isPosition = all(tagName in tagValues for tagName in ["XPosition", "YPosition"])
        if isPosition and isPixelSize:
            origin = [unitLength * tagValues[tagName] + spc / 2 for tagName, spc in zip(["XPosition", "YPosition"], spacing)]
            _logger.debug(f"The position of the image '{fileName}' was taken from the XPosition and YPosition tags.")
        else:
            origin = [-(size - 1) * spc / 2 for size, spc in zip(img.GetSize(), spacing)]
            if isPosition:
                _logger.debug(f"The XPosition and YPosition tags of '{fileName}' cannot be used without the pixel size. The image center was set to (0, 0).")
            else:
                _logger.debug(f"The file '{fileName}' does not define the position of the image. The image center was set to (0, 0).")

        img.SetSpacing([float(spc) for spc in spacing])
        img.SetOrigin([float(orig) for orig in origin])

        # remove the trailing NUL characters left by SimpleITK in some text tags
        for metaDataKey in img.GetMetaDataKeys():
            if img.GetMetaData(metaDataKey).endswith("\x00"):
                img.SetMetaData(metaDataKey, img.GetMetaData(metaDataKey).rstrip("\x00"))

        imgs.append(img)

    _logger.debug(f"Read {len(imgs)} {'file' if len(imgs) == 1 else 'files'} from:\n\t" + "\n\t".join(map(str, fileNames)))

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgs[0]))

    return imgs[0] if len(imgs) == 1 else tuple(imgs)

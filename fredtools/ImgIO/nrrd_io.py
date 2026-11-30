from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def _isNRRD(fileName: PathLike, raiseError: bool = False) -> bool:
    """Check if the file exists and is a NRRD file (it starts with the NRRD magic) and raise error if requested."""
    import os

    if not os.path.exists(fileName):
        if raiseError:
            raiseLogged(FileNotFoundError(f"The file '{fileName}' does not exist."))
        return False

    isNRRD = False
    if os.path.isfile(fileName):
        with open(fileName, "rb") as file:
            isNRRD = file.read(7) == b"NRRD000"

    if not isNRRD and raiseError:
        raiseLogged(TypeError(f"The file '{fileName}' is not a NRRD file."))

    return isNRRD


def writeNRRD(img: SITKImage, filePath: PathLike, overwrite: bool = True, useCompression: bool = False, compressionLevel: int = 5, displayInfo: bool = False) -> None:
    """Write image to NRRD format.

    The function writes a SimpleITK image object to a NRRD (Nearly Raw Raster Data)
    file. The layout of the file is chosen by the extension of `filePath`. For the
    .nrrd extension, a single file with the header and the data is written. For the
    .nhdr extension, the header is written to the .nhdr file and the data to a separate
    file with the same name and the .raw extension (or .raw.gz, when the compression
    is used). The metadata of the image are saved in the header.

    Parameters
    ----------
    img : SimpleITK Image
        Object of a SimpleITK image.
    filePath : path
        Path to file to be saved, with the .nrrd extension for a single file
        or the .nhdr extension for a header with a separate data file.
    overwrite : bool, optional
        Overwrite the file if it exists, otherwise, raise an error. For the .nhdr
        extension, this applies also to the data file. (def. True)
    useCompression : bool, optional
        Determine if a compression will be used when saving the file. (def. False)
    compressionLevel : unsigned int, optional
        Determine the compression level. For NRRD files, the useful range
        is 1-9 (gzip compression levels); higher values do not increase
        the compression. (def. 5)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    ValueError
        If the extension of `filePath` is not .nrrd or .nhdr, or
        if the file exists and `overwrite` is False.
    RuntimeError
        If the file cannot be written by SimpleITK.

    See Also
    --------
    readNRRD : reading NRRD file.
    SimpleITK.WriteImage : SimpleITK routine for writing files.
    """
    import os
    import fredtools as ft
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    fileBase, fileExtension = os.path.splitext(str(filePath))
    if fileExtension not in [".nrrd", ".nhdr"]:
        raiseLogged(ValueError(f"The extension of the file '{filePath}' must be '.nrrd' (a single file) or '.nhdr' (a header with a separate data file)."))

    # files to be written (the data file of a header is named by SimpleITK)
    filePathsWritten = [str(filePath)]
    if fileExtension == ".nhdr":
        filePathsWritten.append(fileBase + (".raw.gz" if useCompression else ".raw"))

    if not overwrite:
        for filePathWritten in filePathsWritten:
            if os.path.exists(filePathWritten):
                raiseLogged(ValueError(f"{filePathWritten} file already exists."))

    _logger.debug(f"Writing image to {os.path.abspath(filePath)}.")
    try:
        sitk.WriteImage(img, str(filePath), useCompression=useCompression, compressionLevel=compressionLevel, imageIO="NrrdImageIO")
    except RuntimeError as error:
        raiseLogged(error)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))


@overload
def readNRRD(fileNames: PathLike, displayInfo: bool = False) -> SITKImage: ...  # type: ignore


@overload
def readNRRD(fileNames: Iterable[PathLike], displayInfo: bool = False) -> tuple[SITKImage, ...]: ...


def readNRRD(fileNames: Iterable[PathLike] | PathLike, displayInfo: bool = False) -> SITKImage | tuple[SITKImage, ...]:
    """Read NRRD image to SimpleITK image object.

    The function reads a single NRRD (Nearly Raw Raster Data) file or an iterable
    of NRRD files and creates an instance or tuple of instances of a SimpleITK object.
    Both layouts of the format are read: a single file with the header and the data
    (usually with the .nrrd extension) and a header with a separate data file
    (usually with the .nhdr extension).

    Parameters
    ----------
    fileNames : string or array_like
        A path or an iterable (list, tuple, etc.) of paths to NRRD file.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image or tuple
        Object or tuple of objects of a SimpleITK image.

    Raises
    ------
    FileNotFoundError
        If a file does not exist.
    TypeError
        If a file is not a NRRD file.
    RuntimeError
        If a file cannot be read by SimpleITK, for instance when the data
        file of a header is missing.

    See Also
    --------
    writeNRRD : writing NRRD file.
    SimpleITK.ReadImage : SimpleITK routine for reading files.

    Notes
    -----
    The files are read with the NRRD reader of SimpleITK, which means that:

    * the positions are given in the LPS (left-posterior-superior) convention used
      by ITK and DICOM. For a file defined in another anatomical space
      (e.g. right-anterior-superior), the origin and the direction of the image
      are converted, and the voxels are not reordered,
    * an axis which is not a spatial one (e.g. of the `list`, `vector` or `RGB-color`
      kind) becomes the components of a vector image,
    * the fields of the header are available in the metadata of the image under
      the keys starting with ``NRRD_``, and the key/value pairs under their keys.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # if fileName is a single string then make it a single element list
    if isinstance(fileNames, PathLike):
        fileNames = [fileNames]
    fileNames = list(fileNames)

    img = []
    for fileName in fileNames:
        _isNRRD(fileName, raiseError=True)
        try:
            img.append(sitk.ReadImage(str(fileName), imageIO="NrrdImageIO"))
        except RuntimeError as error:
            raiseLogged(error)

    _logger.debug(f"Read {len(img)} {'file' if len(img) == 1 else 'files'} from:\n\t" + "\n\t".join(map(str, fileNames)))

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img[0]))

    return img[0] if len(img) == 1 else tuple(img)

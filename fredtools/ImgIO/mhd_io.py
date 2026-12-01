from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def _isMHD(fileName: PathLike, raiseError: bool = False) -> bool:
    """Check if the file exists and is a MetaImage file (its header has the NDims and ElementDataFile fields) and raise error if requested."""
    import os
    import re

    if not os.path.exists(fileName):
        if raiseError:
            raiseLogged(FileNotFoundError(f"The file '{fileName}' does not exist."))
        return False

    isMHD = False
    if os.path.isfile(fileName):
        # the MetaImage format has no magic number, and its header is a text at the beginning of the file
        with open(fileName, "rb") as file:
            header = file.read(1024**2)
        isMHD = all(re.search(rb"^[ \t]*" + field + rb"[ \t]*=", header, flags=re.MULTILINE) for field in [b"NDims", b"ElementDataFile"])

    if not isMHD and raiseError:
        raiseLogged(TypeError(f"The file '{fileName}' is not a MetaImage file."))

    return isMHD


def writeMHD(img: SITKImage, filePath: PathLike, overwrite: bool = True, useCompression: bool = False, compressionLevel: int = 5, displayInfo: bool = False) -> None:
    """Write image to MetaImage format.

    The function writes a SimpleITK image object to a MetaImage file. The layout
    of the file is chosen by the extension of `filePath`, following the convention
    of ITK. For the .mha extension, a single file with the header and the data
    is written. For the .mhd extension, the header is written to the .mhd file and
    the data to a separate file with the same name and the .raw extension (or .zraw,
    when the compression is used). The metadata of the image are saved in the header
    and the image is not changed.

    Parameters
    ----------
    img : SimpleITK Image
        Object of a SimpleITK image.
    filePath : path
        Path to file to be saved, with the .mha extension for a single file
        or the .mhd extension for a header with a separate data file.
    overwrite : bool, optional
        Overwrite the file if it exists, otherwise, raise an error. For the .mhd
        extension, this applies also to the data file. (def. True)
    useCompression : bool, optional
        Determine if a compression will be used when saving the file. (def. False)
    compressionLevel : unsigned int, optional
        Determine the compression level. For MetaImage files, the useful range
        is 1-9 (zlib compression levels); higher values do not increase
        the compression. (def. 5)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    ValueError
        If the extension of `filePath` is not .mha or .mhd, if the file
        exists and `overwrite` is False, or if a metadata entry of the image
        cannot be saved in a MetaImage file.
    RuntimeError
        If the file cannot be written by SimpleITK.

    See Also
    --------
    readMHD : reading MetaImage file.
    SimpleITK.WriteImage : SimpleITK routine for writing files.

    Notes
    -----
    The earlier versions of FREDtools wrote a single file with the .mhd extension
    by default. Now the .mhd extension always means a header with a separate data
    file, and a warning is logged when such a file is written, to remind of this
    change. The single files with the .mhd extension are still read by ``readMHD``,
    and they can be renamed to .mha.

    The metadata are saved as lines of text in the header, which means that:

    * a metadata entry with an empty value cannot be saved and is skipped,
    * a metadata entry with a line break in its value, or with the key
      `ElementDataFile`, would damage the file, therefore an error is raised
      and nothing is written.

    The warnings of ITK, which are raised for each skipped metadata entry, are
    switched off for the time of writing the file.
    """
    import os
    import fredtools as ft
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    fileBase, fileExtension = os.path.splitext(str(filePath))
    if fileExtension not in [".mha", ".mhd"]:
        raiseLogged(ValueError(f"The extension of the file '{filePath}' must be '.mha' (a single file) or '.mhd' (a header with a separate data file)."))

    # files to be written (the data file of a header is named by SimpleITK)
    filePathsWritten = [str(filePath)]
    if fileExtension == ".mhd":
        filePathsWritten.append(fileBase + (".zraw" if useCompression else ".raw"))

    if not overwrite:
        for filePathWritten in filePathsWritten:
            if os.path.exists(filePathWritten):
                raiseLogged(ValueError(f"{filePathWritten} file already exists."))

    # metadata entries which would damage the file (the entries which are not a text are not saved as lines of the header)
    for metaDataKey in img.GetMetaDataKeys():
        metaDataValue = img.GetMetaData(metaDataKey)
        if metaDataKey == "ElementDataFile":
            raiseLogged(ValueError(f"The metadata entry '{metaDataKey}' cannot be saved in a MetaImage file, because it has the name of the header field describing the data file."))
        if "\n" in metaDataValue and "UNKNOWN_PRINT_CHARACTERISTICS" not in metaDataValue:
            raiseLogged(ValueError(f"The metadata entry '{metaDataKey}' cannot be saved in a MetaImage file, because its value contains a line break."))

    _logger.debug("Writing image to " + " and ".join(os.path.abspath(filePathWritten) for filePathWritten in filePathsWritten) + ".")

    # the warnings of ITK are switched off for the time of writing (ITK warns about each metadata entry which is skipped, e.g. with an empty value)
    warningDisplay = sitk.ProcessObject.GetGlobalWarningDisplay()
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    try:
        sitk.WriteImage(img, str(filePath), useCompression=useCompression, compressionLevel=compressionLevel, imageIO="MetaImageIO")
    except RuntimeError as error:
        raiseLogged(error)
    finally:
        sitk.ProcessObject.SetGlobalWarningDisplay(warningDisplay)

    # reminder of the change of the meaning of the .mhd extension (to be removed in a future version)
    if fileExtension == ".mhd":
        _logger.warning(f"The image was written to the header file '{filePathsWritten[0]}' and the separate data file '{filePathsWritten[1]}'. "
                        "Use the '.mha' extension to write a single file, which the earlier versions of FREDtools wrote for the '.mhd' extension. "
                        "This warning will be removed in a future version.")

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))


@overload
def readMHD(fileNames: PathLike, displayInfo: bool = False) -> SITKImage: ...  # type: ignore


@overload
def readMHD(fileNames: Iterable[PathLike], displayInfo: bool = False) -> tuple[SITKImage, ...]: ...


def readMHD(fileNames: Iterable[PathLike] | PathLike, displayInfo: bool = False) -> SITKImage | tuple[SITKImage, ...]:
    """Read MetaImage image to SimpleITK image object.

    The function reads a single MetaImage file or an iterable of MetaImage files
    and creates an instance or tuple of instances of a SimpleITK object.
    Both layouts of the format are read, regardless of the extension: a single file
    with the header and the data (usually with the .mha extension) and a header with
    a separate data file (usually with the .mhd extension).

    Parameters
    ----------
    fileNames : string or array_like
        A path or an iterable (list, tuple, etc.) of paths to MetaImage file.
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
        If a file is not a MetaImage file.
    RuntimeError
        If a file cannot be read by SimpleITK, for instance when the data
        file of a header is missing.

    See Also
    --------
    writeMHD : writing MetaImage file.
    SimpleITK.ReadImage : SimpleITK routine for reading files.

    Notes
    -----
    The layout of a file is recognised by its header and not by its extension.
    Therefore, the single files with the .mhd extension, which were written by
    the earlier versions of FREDtools, are read as well.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # if fileName is a single string then make it a single element list
    if isinstance(fileNames, PathLike):
        fileNames = [fileNames]
    fileNames = list(fileNames)

    img = []
    for fileName in fileNames:
        _isMHD(fileName, raiseError=True)
        try:
            img.append(sitk.ReadImage(str(fileName), imageIO="MetaImageIO"))
        except RuntimeError as error:
            raiseLogged(error)

    _logger.debug(f"Read {len(img)} {'file' if len(img) == 1 else 'files'} from:\n\t" + "\n\t".join(map(str, fileNames)))

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img[0]))

    return img[0] if len(img) == 1 else tuple(img)

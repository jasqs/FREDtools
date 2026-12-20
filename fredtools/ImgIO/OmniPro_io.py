from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def readOPG(fileName: PathLike, depth: float = 0, spacing: float = 7.619354838709677, displayInfo: bool = False) -> SITKImage:
    """Read OPG files from OmniPro software.

    The function reads a single OPG file exported from OmniPro software (IBA)
    and creates an instance of a SimpleITK object. The spacing of the image in X and Y
    is given by `spacing`. It is not taken from the coordinates in the file, because
    these are rounded. The coordinates give the position of the first detector, and
    `spacing` is checked against them.

    Parameters
    ----------
    fileName : string
        A path to OPG file.
    depth : scalar, optional
        A scalar defining the depth of a 3D image. Usually, it is the depth of the measurement. (def. 0)
    spacing : scalar, optional
        The spacing of the image in X and Y in [mm], i.e. the distance between the centers
        of the detectors. The default value is for the IBA MatriXX: the centers of the first
        and the last of its 32 detectors are 236.2 mm apart, which gives 236.2/31 mm.
        (def. 7.619354838709677)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image. The pixel values are converted
        to dose in [Gy] and the coordinates to [mm], regardless of the
        data and length units defined in the file.

    Raises
    ------
    ImportError
        If any of the required header lines ('Data Factor', 'Data Unit',
        'Length Unit'), the asciibody section, or the X/Y coordinate lines
        cannot be found in the file, or if the data or length unit cannot
        be recognised.
        If `spacing` differs by more than 0.01 mm from the spacing of the X or
        of the Y coordinates in the file. This occurs for a file of a detector
        with another spacing, and for coordinates that are not in ascending order.
    ValueError
        If `spacing` is not a positive scalar.

    Notes
    -----
    The spacing of the coordinates in the file is calculated from the first and
    the last coordinate. The steps between the coordinates cannot be used, because
    the coordinates are rounded: for the IBA MatriXX they are given with 0.001 cm,
    and the steps are 7.61 or 7.62 mm.
    """
    import fredtools as ft
    import SimpleITK as sitk
    import numpy as np
    import re

    # check the spacing parameter
    if not isinstance(spacing, Numeric) or isinstance(spacing, bool) or spacing <= 0:
        raiseLogged(ValueError(f"The value of spacing {spacing} is not correct. It must be a positive scalar."))

    data_factor_line = ft.getLineFromFile("^Data Factor:", fileName, kind="first")
    if data_factor_line is None:
        raiseLogged(ImportError("Could not find the Data Factor line."))
    DataFactor = float(re.findall(rf"^Data Factor:\s+({ft.re_number})", str(data_factor_line[1]))[0])

    data_unit_line = ft.getLineFromFile("^Data Unit:", fileName, kind="first")
    if data_unit_line is None:
        raiseLogged(ImportError("Could not find the Data Unit line."))
    DataUnit = re.findall(rf"^Data Unit:\s+(.+)", str(data_unit_line[1]))[0]

    length_unit_line = ft.getLineFromFile("^Length Unit:", fileName, kind="first")
    if length_unit_line is None:
        raiseLogged(ImportError("Could not find the Length Unit line."))
    LengthUnit = re.findall(rf"^Length Unit:\s+(.+)", str(length_unit_line[1]))[0]

    asciibodyStart = ft.getLineFromFile(r"^<asciibody>", fileName, kind="first")
    if asciibodyStart is None:
        raiseLogged(ImportError("Could not find the start of the asciibody section."))
    else:
        asciibodyStart = int(asciibodyStart[0])

    asciibodyEnd = ft.getLineFromFile(r"^</asciibody>", fileName, kind="first")
    if asciibodyEnd is None:
        raiseLogged(ImportError("Could not find the end of the asciibody section."))
    else:
        asciibodyEnd = int(asciibodyEnd[0])

    Xcoor_line = ft.getLineFromFile(rf"X\[{LengthUnit}\]", fileName, kind="first", startLine=int(asciibodyStart))
    if Xcoor_line is None:
        raiseLogged(ImportError("Could not find the X coordinates line."))
    Xcoor = Xcoor_line[1].replace(f"X[{LengthUnit}]", "").replace("\t", "")
    Xcoor = np.fromstring(Xcoor, sep=" ")

    with open(fileName, "r") as file:
        data = file.readlines()
    Ycoor_line = ft.getLineFromFile(rf"Y\[{LengthUnit}\]", fileName, kind="first", startLine=asciibodyStart)
    if Ycoor_line is None:
        raiseLogged(ImportError("Could not find the Y coordinates line."))
    data = data[Ycoor_line[0]: asciibodyEnd - 1]

    arr = []
    for dataLine in data:
        arr.append(np.fromstring(dataLine.replace("\t", ""), sep=" "))
    arr = np.stack(arr)
    Ycoor = arr[:, 0]
    arr = arr[:, 1:]
    arr = arr * DataFactor  # rescale data

    # rescale dose to [Gy]
    match DataUnit:
        case "Gy":
            arr = arr
        case "mGy":
            arr /= 1e3
        case "cGy":
            arr /= 1e2
        case "uGy":
            arr /= 1e6
        case _:
            raiseLogged(ImportError(f"Could not recognise data unit '{DataUnit}'."))

    # rescale length to [mm]
    match LengthUnit:
        case "mm":
            Xcoor = Xcoor
            Ycoor = Ycoor
        case "cm":
            Xcoor *= 10
            Ycoor *= 10
        case _:
            raiseLogged(ImportError(f"Could not recognise length unit '{LengthUnit}'."))

    # check the spacing against the coordinates of the file, separately in X and Y. The spacing of the coordinates is calculated
    # from the first and the last of them, because they are rounded (for the IBA MatriXX it is 7.61903 mm, 0.0003 mm from the default spacing).
    spacingAccuracy = 0.01  # [mm], a spacing with this error moves the last of 32 detectors by 0.31 mm
    for axisName, coor in (("X", Xcoor), ("Y", Ycoor)):
        if coor.size < 2:
            continue
        spacingFile = (coor[-1] - coor[0]) / (coor.size - 1)
        if abs(spacingFile - spacing) > spacingAccuracy:
            raiseLogged(ImportError(f"The spacing of {spacing:.3f} mm does not agree with the {axisName} coordinates in the file '{fileName}'. The spacing calculated from the coordinates is {spacingFile:.3f} mm, "
                                    f"and it must not differ from the `spacing` parameter by more than {spacingAccuracy} mm. Use the `spacing` parameter for a detector other than the IBA MatriXX. "
                                    f"The coordinates in the file must be in ascending order."))

    arr = np.expand_dims(arr, 0)

    img = sitk.GetImageFromArray(arr)
    # the spacing in X and Y is the `spacing` parameter and not the step of the coordinates in the file, which are rounded;
    # the spacing in Z of 0.1 mm is a placeholder for the single slice
    img.SetSpacing([float(spacing), float(spacing), 0.1])
    img.SetOrigin([Xcoor[0], Ycoor[0], depth])

    if displayInfo:
        strLog = [f"Read OPG file: {fileName}",
                  f"Original Data Unit:   {DataUnit}",
                  f"Original Data Factor: {DataFactor}",
                  f"Original Length Unit: {LengthUnit}"]
        _logger.info("\n\t".join(strLog) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def readOPD(fileName: PathLike, depth: Numeric = 0, returnImg=["Integral", "Sum"], raiseWarning: bool = True, displayInfo: bool = False) -> List[SITKImage]:
    """Read OPD files from OmniPro software.

    The function reads a single OPD file saved by OmniPro software (IBA)
    and creates a list of SimpleITK image objects. All the "Snap", "Integral"
    and "Sum" records found in the file are parsed and the images whose type
    matches `returnImg` are returned, in the order they appear in the file.

    Parameters
    ----------
    fileName : path
        A path to OPD file.
    depth : scalar, optional
        A scalar defining the depth of a 3D image in [mm] (it becomes the z origin).
        Usually, it is the depth of the measurement. (def. 0)
    returnImg : string or iterable of strings, optional
        A string or an iterable of strings determining the type of image to be returned.
        Usually it might take "Snap", "Integral" and/or "Sum". (def. ["Integral", "Sum"])
    raiseWarning : bool, optional
        Raise warnings. (def. True)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    list of SimpleITK Images
        A list of SimpleITK image objects matching `returnImg`.

    Notes
    -----
    The implementation in python has been done based on the MATLAB
    implementation prepared by Dawid Krzempek.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk
    import re

    # open and read binary file
    with open(fileName, "rb") as f:
        data = f.read()

    imgsStartIdx = [m.start() for m in re.finditer(b"Integral|Snap|Sum", data)]

    imgs = []
    imgsType = []
    imgNo = 0
    for imgStartIdx in imgsStartIdx:
        imgType = np.frombuffer(data, dtype="S4", count=1, offset=imgStartIdx)[0].decode()
        match imgType:
            case "Snap":
                imgType = np.frombuffer(data, dtype="S4", count=1, offset=imgStartIdx)[0].decode()
                imgNo = int(np.frombuffer(data, dtype="S4", count=1, offset=imgStartIdx + 5)[0])
            case "Inte":
                imgType = np.frombuffer(data, dtype="S8", count=1, offset=imgStartIdx)[0].decode()
                imgNo = int(np.frombuffer(data, dtype="S4", count=1, offset=imgStartIdx + 9)[0])
            case "Sum ":
                imgType = np.frombuffer(data, dtype="S3", count=1, offset=imgStartIdx)[0].decode()
                imgNo = int(np.frombuffer(data, dtype="S4", count=1, offset=imgStartIdx + 4)[0])

        # import image size
        imgSize = np.frombuffer(data, dtype=np.uint16, count=2, offset=imgStartIdx + 2603)
        # import image coordinates
        imgCornerVoxelsCenters = np.array(
            [
                np.frombuffer(data, dtype=np.float64, count=2, offset=imgStartIdx + 2617),
                np.frombuffer(data, dtype=np.float64, count=2, offset=imgStartIdx + 2635),
            ]
        )

        # calculate pixel size
        imgPixelSize = np.diff(imgCornerVoxelsCenters).squeeze() / (imgSize - 1)

        # import rescale factor
        imgRescaleFactor = np.frombuffer(data, dtype=np.float64, count=1, offset=imgStartIdx + 61)[0]

        # import relative dose distribution
        arr = np.frombuffer(data, dtype=np.uint32, count=1024, offset=imgStartIdx + 2673)
        arr = np.reshape(arr, imgSize)
        arr = arr.astype(float)

        # generate SimpleITK instance
        arr = arr * (imgRescaleFactor / 1000)  # rescale image
        arr = np.flipud(arr)
        arr = np.expand_dims(arr, 0)
        img = sitk.GetImageFromArray(arr)
        img.SetOrigin(list(imgCornerVoxelsCenters[:, 0]) + [depth])
        img.SetSpacing(list(imgPixelSize) + [0.1])
        img.SetMetaData("OPDimageType", imgType)
        img.SetMetaData("OPDimageNo", str(imgNo))

        imgs.append(img)
        imgsType.append(imgType)

    # check integral and/or sum
    if ("Integral" in imgsType) or ("Sum" in imgsType):
        imgSum = []
        for img in imgs:
            if img.GetMetaData("OPDimageType") == "Snap":
                imgSum.append(sitk.GetArrayViewFromImage(img))
            elif img.GetMetaData("OPDimageType") in ["Integral", "Sum"]:
                imgSum = np.sum(np.array(imgSum), axis=0)
                if not np.all(np.isclose(imgSum, sitk.GetArrayViewFromImage(img), rtol=0, atol=1E-4)) and raiseWarning:
                    _logger.warning(f"Checking the Integral/Sum failed. The sum of Snap images preceding the Integral/Sum image no {img.GetMetaData('OPDimageNo')} is not equal to the Integral/Sum image.")
                imgSum = []
            else:
                imgSum = []

    if isinstance(returnImg, str):
        returnImg = [returnImg]
    returnImg = [x.lower() for x in returnImg]

    imgs = list(filter(lambda x: x.GetMetaData("OPDimageType").lower() in returnImg, imgs))

    if displayInfo:
        strLog = [f"Found {len(imgsType)} images of types: ",
                  f"\t Snap: {np.sum([x == 'Snap' for x in imgsType])}",
                  f"\t Integral: {np.sum([x == 'Integral' for x in imgsType])}",
                  f"\t Sum: {np.sum([x == 'Sum' for x in imgsType])}",
                  f"\t Other: {np.sum([x not in ['Snap', 'Integral', 'Sum'] for x in imgsType])}",
                  f"Returned image types: {', '.join(returnImg).title()}",
                  f"Information about the last image:"]
        _logger.info("\n\t".join(strLog) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgs[-1]))

    return imgs

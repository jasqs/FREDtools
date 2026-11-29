from fredtools._typing import *
from fredtools import getLogger
_logger = getLogger(__name__)


def getExtent(img: SITKImage, displayInfo: bool = False) -> tuple[tuple[float, float], ...]:
    """
    Get the extent of an image.

    The function calculates the extent of an image, which is defined as the coordinates of the most side voxels' borders
    in each direction. The extent is assumed to be in millimeters.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        If True, a summary of the function results will be displayed. (def. False)

    Returns
    -------
    tuple
        A tuple of extent values in the form ((xmin, xmax), (ymin, ymax), ...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getExtMpl : Get the extent of a SimpleITK image object describing a slice in matplotlib format.
    """

    import numpy as np
    import fredtools as ft
    import itertools

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    if not _isDirectionIdentity(img):
        _logger.debug("The image direction array is not identity. The extent may be incorrect.")

    # cornersContinuousIndex = np.array(list(itertools.product(*list(zip([-0.5]*img.GetDimension(), np.array(img.GetSize())-1+0.5)), repeat=1)))
    # cornersPhysicalPoint = np.array([img.TransformContinuousIndexToPhysicalPoint(cornerContinuousIndex) for cornerContinuousIndex in cornersContinuousIndex])
    # extent = tuple(zip(np.min(cornersPhysicalPoint, axis=0), np.max(cornersPhysicalPoint, axis=0)))

    cornerLow = img.TransformContinuousIndexToPhysicalPoint(np.zeros(img.GetDimension(), dtype="float64") - 0.5)
    cornerHigh = img.TransformContinuousIndexToPhysicalPoint(np.array(img.GetSize(), dtype="float64") - 1 + 0.5)

    cornerLow = np.dot(np.abs(_getDirectionArray(img)).T, cornerLow).tolist()
    cornerHigh = np.dot(np.abs(_getDirectionArray(img)).T, cornerHigh).tolist()

    extent = tuple(zip(cornerLow, cornerHigh))

    if displayInfo:
        axesNames = ["x", "y", "z", "t"]
        strLog = []
        for ext, axisName in zip(extent, axesNames):
            strLog.append(f"{axisName}-spatial extent [mm] = " + ft.ImgAnalyse.imgInfo._generateExtentString(ext))
        _logger.info("Image extent:\n\t" + "\n\t".join(strLog))

    return extent


def getSize(img: SITKImage, displayInfo: bool = False) -> tuple[float, ...]:
    """Get the size of an image.

    This function calculates the size of an image in each direction. The size is defined as the absolute difference of
    the image extent. It is assumed that the coordinate system is in millimeters.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        If True, displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A tuple of sizes in each direction in the form (xSize, ySize, ...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getExtent : Get the extent of an image.
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    size = tuple(np.abs(np.diff(getExtent(img))).squeeze())

    if not _isDirectionIdentity(img):
        _logger.debug("The image direction array is not identity. The size may be incorrect.")

    if displayInfo:
        _logger.info("Image size:\n" + ft.ImgAnalyse.imgInfo._generatePositionString(size, "size"))

    return size


def getImageCenter(img: SITKImage, displayInfo: bool = False) -> tuple[float, ...]:
    """Get the centre of an image.

    The function calculates the centre of an image defined as a SimpleITK image object
    in each direction. It is assumed that the coordinate system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A Tuple of image centre coordinates in form (xCenter,yCenter,...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getMassCenter : get the centre of mass of an image.
    getMaxPosition : get the position of an image maximum.
    getMinPosition : get the position of an image minimum.
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    if not _isDirectionIdentity(img):
        _logger.debug("The image direction array is not identity. The image centre may be incorrect.")

    imgCenter = tuple(np.mean(np.array(getExtent(img)), 1).tolist())

    if displayInfo:
        _logger.info("Image centre:\n" + ft.ImgAnalyse.imgInfo._generatePositionString(imgCenter, "centre"))

    return imgCenter


def getMassCenter(img: SITKImage, displayInfo: bool = False) -> tuple[float, ...]:
    """Get the centre of mass of an image.

    The function calculates the centre of mass of an image defined as
    a SimpleITK image object in each direction. It is assumed that
    the coordinate system is in [mm]. Any NaN values are replaced with zeros.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A tuple of image centre of mass coordinates in form (xMassCenter,yMassCenter,...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getImageCenter : get the centre of an image.
    getMaxPosition : get the position of an image maximum.
    getMinPosition : get the position of an image minimum.
    """
    import numpy as np
    import itk
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    if ft._imgTypeChecker.isSITK_vector(img, raiseError=False):
        _logger.debug("The image is a vector image. Calculating the mass centre for the sum of components.")
        img = ft.sumVectorImg(img)

    # check if there are nan values in the image and replace them with zeros
    if np.any(np.isnan(sitk.GetArrayViewFromImage(img))):
        _logger.debug("Found NaN values in the image. Replacing them with zeros.")
        img = ft.setNaNImg(img, value=0)

    # check if the image is filled with zeros only
    if np.all(sitk.GetArrayViewFromImage(img) == 0):
        _logger.debug("Total mass of the image is zero (image filled with zeros). Returning image centre as the mass centre.")
        massCenter = getImageCenter(img)
    else:
        imgITK = ft.SITK2ITK(img)
        moments = itk.ImageMomentsCalculator.New(imgITK)  # type: ignore
        moments.Compute()
        massCenter = tuple(moments.GetCenterOfGravity())

    if displayInfo:
        _logger.info("Image mass centre:\n" + ft.ImgAnalyse.imgInfo._generatePositionString(massCenter, "mass centre"))

    return massCenter


def getMaxPosition(img: SITKImage, displayInfo: bool = False) -> tuple[float, ...]:
    """Get the maximum position of an image.

    The function calculates the position of the maximum voxel of
    an image defined as a SimpleITK image object.
    It is assumed that the coordinate system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        The object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A Tuple of image maximum voxel coordinates in form (xPosition,yPosition,...).

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getImageCenter : get the centre of an image.
    getMassCenter : get the centre of mass of an image.
    getMinPosition : get the position of an image minimum.
    """
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    maxPosition = np.asarray(ft.getVoxelPhysicalPoints(img == ft.getStatistics(img).GetMaximum(), insideMask=True))

    # check if only one maximum value exists and raise a warning
    if maxPosition.shape[0] != 1:
        _logger.warning("More than one maximum value was found. The first one was returned.")

    maxPosition = maxPosition[0]
    maxPosition = tuple(maxPosition)
    # get maximum position
    # maxPosition = np.unravel_index(np.nanargmax(arr), arr.shape[::-1], order="F")
    # maxPosition = img.TransformIndexToPhysicalPoint([int(pos) for pos in maxPosition])

    if displayInfo:
        _logger.info("Image maximum position:\n" + ft.ImgAnalyse.imgInfo._generatePositionString(maxPosition, "max position"))

    return maxPosition


def getMinPosition(img: SITKImage, displayInfo: bool = False) -> tuple[float, ...]:
    """Get the minimum position of an image.

    The function calculates the position of the minimum voxel of
    an image defined as a SimpleITK image object.
    It is assumed that the coordinate system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A Tuple of image minimum voxel coordinates in form (xPosition,yPosition,...).

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getImageCenter : get the centre of an image.
    getMassCenter : get the centre of mass of an image.
    getMaxPosition : get the position of an image maximum.
    """
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    minPosition = np.asarray(ft.getVoxelPhysicalPoints(img == ft.getStatistics(img).GetMinimum(), insideMask=True))

    # check if only one maximum value exists and raise a warning
    if minPosition.shape[0] != 1:
        _logger.warning("More than one minimum value was found. The first one was returned.")

    minPosition = minPosition[0]
    minPosition = tuple(minPosition)
    # get maximum position
    # minPosition = np.unravel_index(np.nanargmax(arr), arr.shape[::-1], order="F")
    # minPosition = img.TransformIndexToPhysicalPoint([int(pos) for pos in minPosition])

    if displayInfo:
        _logger.info("Image minimum position:\n" + ft.ImgAnalyse.imgInfo._generatePositionString(minPosition, "min position"))

    return minPosition


def getVoxelCentres(img: SITKImage, displayInfo: bool = False) -> tuple[tuple[float, ...], ...]:
    """Get voxel centres.

    The function gets voxels' centres in each direction of an image
    defined as a SimpleITK image object. It is assumed that the coordinate
    system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A tuple of tuples with voxels' centres in each
        direction in form ([x0,x1,...],[y0,y1,...],...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getVoxelEdges : get voxel edges.
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    voxelCentres = []
    for axis, axisSize in enumerate(img.GetSize()):
        voxelIndices = np.zeros([axisSize, img.GetDimension()], dtype=np.int32)
        voxelIndices[:, axis] = np.arange(axisSize, dtype=np.int32)
        voxelCentresAxis = np.array(ft.transformIndexToPhysicalPoint(img, voxelIndices))
        voxelCentres.append(tuple(voxelCentresAxis[:, axis].tolist()))

    if displayInfo:
        axesNames = ["x", "y", "z", "t"]
        strLog = []
        for vox, axisName in zip(voxelCentres, axesNames):
            strLog.append(f"{axisName}-spatial voxel centres [mm] = " + ft.ImgAnalyse.imgInfo._generateSpatialCentresString(vox))
        _logger.info("Image voxel centres:\n\t" + "\n\t".join(strLog))

    return tuple(voxelCentres)


def getVoxelEdges(img: SITKImage, displayInfo: bool = False) -> tuple[tuple[float, ...], ...]:
    """Get voxel edges.

    The function gets voxels' edges in each direction of an image
    defined as a SimpleITK image object. It is assumed that the coordinate
    system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple
        A tuple of tuples with voxels' edges in each
        direction in form ([x0,x1,...],[y0,y1,...],...)

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getVoxelCentres : get voxel centres.
    """
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    voxelEdges = []
    for axis, axisSize in enumerate(img.GetSize()):
        voxelIndices = np.zeros([axisSize + 1, img.GetDimension()], dtype=np.float64)
        voxelIndices[:, axis] = np.arange(axisSize + 1, dtype=np.float64) - 0.5
        voxelEdgesAxis = np.array(ft.transformContinuousIndexToPhysicalPoint(img, voxelIndices))
        voxelEdges.append(tuple(voxelEdgesAxis[:, axis]))

    if displayInfo:
        axesNames = ["x", "y", "z", "t"]
        strLog = []
        for vox, axisName in zip(voxelEdges, axesNames):
            strLog.append(f"{axisName}-spatial voxel edges [mm] = " + ft.ImgAnalyse.imgInfo._generateSpatialCentresString(vox))
        _logger.info("Image voxel edges:\n" + "\n\t".join(strLog))

    return tuple(voxelEdges)


def getVoxelPhysicalPoints(img: SITKImage, insideMask: bool = False, displayInfo: bool = False) -> NDArray:
    """Get physical positions of voxels.

    The function gets voxels' physical positions of an image
    defined as a SimpleITK image object. If the image is a binary mask, 
    then the voxel positions only inside the mask can be requested with
    insideMask parameter, otherwise all voxels' positions will be returned.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    insideMask : bool, optional
        Determine if only the voxels' positions inside the mask should be returned. 
        The `img` must describe a binary mask. (def. False)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    NxD numpy.array
        A numpy array of size NxD of float64 voxel positions, where N is the number
        of voxels and D is the dimension. The positions are equal to those of
        SimpleITK TransformIndexToPhysicalPoint, ordered with x fastest.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image, or if `insideMask`
        is True and `img` does not describe a binary mask.

    See Also
    --------
    getVoxelCentres : get voxel centres.
    createImgFromFunction : create an image from a function of the voxel centres.

    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # generate voxel positions for all voxels if insideMask == False
    if insideMask == False:
        imgMask = sitk.Cast(img, sitk.sitkUInt8)
        imgMask[:] = 1
    else:
        imgMask = img

    ft._imgTypeChecker.isSITK_maskBinary(imgMask, raiseError=True)

    # get all voxel positions
    PhysicalPointImageSource = sitk.PhysicalPointImageSource()
    PhysicalPointImageSource.SetReferenceImage(imgMask)
    # the default output type is a float32 vector, the float64 vector gives exactly the positions of TransformIndexToPhysicalPoint
    PhysicalPointImageSource.SetOutputPixelType(sitk.sitkVectorFloat64)
    imgMaskPhysPos = PhysicalPointImageSource.Execute()

    # get voxel positions in mask only
    arrMaskPhysPos = sitk.GetArrayViewFromImage(imgMaskPhysPos)
    voxelsIdx = np.where(sitk.GetArrayViewFromImage(imgMask))
    voxelsPos = arrMaskPhysPos[voxelsIdx]

    if displayInfo:
        _logger.info(f"Voxel positions returned/all: {voxelsPos.shape[0]}/{np.prod(imgMask.GetSize())}")

    return voxelsPos


def getVoxelCentresGrid(img: SITKImage, displayInfo: bool = False) -> tuple[NDArray, ...]:
    """Get physical positions of voxel centres as a grid.

    The function gets the physical positions of the centres of all voxels
    of an image defined as a SimpleITK image object, as one array for each
    physical coordinate (x, y, z, ...). Each array has the numpy shape of the
    image, so that it can be used directly together with the array of the image
    values given by the SimpleITK `GetArrayFromImage` function, for instance
    to calculate a function of the positions for each voxel or to select
    the positions of the voxels with a mask. It is assumed that the
    coordinate system is in [mm].

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    tuple of numpy.array
        A tuple of D float64 numpy arrays, where D is the dimension of the image,
        in form (X, Y, Z, ...), i.e. the first array holds the x coordinates. Each
        array has the numpy shape of the image, which is the reversed size of
        the image, e.g. (nz, ny, nx) for a 3D image. The element [k, j, i] of each
        array is the coordinate of the centre of the voxel with the index (i, j, k).
        The arrays are read-only.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
    getVoxelCentres : get voxel centres in each direction.
    getVoxelPhysicalPoints : get physical positions of voxels as a list of points.
    createImgFromFunction : create an image from a function of the voxel centres.
    arr : get the array of the image values without the axes of a single voxel.

    Notes
    -----
    The positions are calculated in float64 precision with the same formula as in
    SimpleITK, i.e. origin + direction * spacing * index, therefore, they are equal
    to the positions given by `getVoxelPhysicalPoints` or by the SimpleITK
    `TransformIndexToPhysicalPoint` function, also for the images with a non-identity
    direction.

    For an image with the axes along the axes of the coordinate system (an identity
    or a flipped direction), each coordinate changes along one axis of the image only.
    The arrays are then views repeating a single row of values (see `numpy.broadcast_to`),
    which need almost no memory. For a rotated image, each array needs 8 bytes per voxel.
    The arrays cannot be modified. Use `numpy.array` to get a copy that can be modified.

    The arrays have the shape of the array given by the SimpleITK `GetArrayFromImage` function.
    The function `arr` gives the array of the image values without the axes of a single voxel,
    therefore, for an image describing a slice or a profile, its shape is different.

    Examples
    --------
    Let's assume that the `img` is a 2D image with 4 voxels of 2 mm in X direction, starting
    at 10 mm, and with 3 voxels of 5 mm in Y direction, starting at 100 mm. The numpy shape
    of the image is (3, 4).

    >>> X, Y = fredtools.getVoxelCentresGrid(img)
    >>> X
    array([[10., 12., 14., 16.],
           [10., 12., 14., 16.],
           [10., 12., 14., 16.]])
    >>> Y
    array([[100., 100., 100., 100.],
           [105., 105., 105., 105.],
           [110., 110., 110., 110.]])

    Calculate the distance of each voxel from the point [12, 105] and get the positions
    and the values of the voxels closer than 4 mm to the point.

    >>> distance = numpy.sqrt((X - 12)**2 + (Y - 105)**2)
    >>> X[distance < 4]
    array([10., 12., 14.])
    >>> Y[distance < 4]
    array([105., 105., 105.])
    >>> values = SimpleITK.GetArrayFromImage(img)[distance < 4]
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # calculate the voxel centre positions in the same way as ITK, i.e. for each axis i:
    # point[i] = origin[i] + sum_j direction[i, j] * spacing[j] * index[j], summed in the same order,
    # so that the positions are the same as from the SimpleITK TransformIndexToPhysicalPoint function
    dim = img.GetDimension()
    shape = img.GetSize()[::-1]
    indexToPhysicalPoint = np.array(img.GetDirection()).reshape(dim, dim) * np.array(img.GetSpacing())
    voxelIndices = np.indices(shape, dtype=np.float64, sparse=True)[::-1]  # voxelIndices[0] is the X index
    voxelCentres = []
    for axis in range(dim):
        voxelCentresAxis = np.float64(img.GetOrigin()[axis])
        for indexAxis in range(dim):
            # a term which is exactly zero does not change the positions and is skipped, so that the array
            # stays small (a single row of values) for the images which are not rotated
            if indexToPhysicalPoint[axis, indexAxis] == 0:
                continue
            voxelCentresAxis = voxelCentresAxis + indexToPhysicalPoint[axis, indexAxis] * voxelIndices[indexAxis]
        # read-only view of the image shape
        voxelCentres.append(np.broadcast_to(voxelCentresAxis, shape))

    if displayInfo:
        axesNames = ["x", "y", "z", "t"]
        strLog = [f"shape of each array = {tuple(shape)}"]
        for voxelCentresAxis, axisName in zip(voxelCentres, axesNames):
            strLog.append(f"{axisName}-spatial voxel centres [mm] = from {voxelCentresAxis.min():f} to {voxelCentresAxis.max():f}")
        _logger.info("Image voxel centres grid:\n\t" + "\n\t".join(strLog))

    return tuple(voxelCentres)


def _getAxesVectorNotUnity(img: SITKImage) -> tuple[int, ...]:
    """Get a boolean vector of axes size unitary.

    The function calculates a boolean vector of size equal to the image dimension,
    in which the True values represent those axes whose size is more than one.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    tuple
        Tuple of the length of the `img` dimension with 1/0 (True/False) values.

    Examples
    --------
    Assuming that the `img` shape is [200,1,100,400] (4D image).

    >>> fredtools.ImgAnalyse.imgAnalyse._getAxesVectorNotUnity(img)
    (1,0,1,1)
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    axesVectorNotUnity = [int(axis != 1) for axis in img.GetSize()]

    return tuple(axesVectorNotUnity)


def _getAxesNumberNotUnity(img: SITKImage) -> tuple[int, ...]:
    """Get axis indexes for the axes of size different than one.

    The function calculates the indexes of the axes for which the size is more than one.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    tuple
        Tuple axis indexes.

    Examples
    --------
    Assuming that the `img` shape is [200,1,100,400] (4D image).

    >>> fredtools.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img)
    (0, 2, 3)
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    axesNumberNotUnity = [axis_idx for axis_idx, axis in enumerate(img.GetSize()) if axis != 1]

    return tuple(axesNumberNotUnity)


def _getAxesNumberUnity(img: SITKImage) -> tuple[int, ...]:
    """Get axis indexes for the axes of size equal to one.

    The function calculates the indexes of the axes for which the size is equal to one.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    tuple
        Tuple axis indexes.

    Examples
    --------
    Assuming that the `img` shape is [200,1,100,400] (4D image).

    >>> fredtools.ImgAnalyse.imgAnalyse._getAxesNumberUnity(img)
    (1,)
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    axesNumberUnity = [axis_idx for axis_idx, axis in enumerate(img.GetSize()) if axis == 1]

    return tuple(axesNumberUnity)


def _getDirectionArray(img: SITKImage) -> NDArray:
    """Get direction in the form of a 2D array.

    The function converts direction from an image defined as a SimpleITK image
    object to a 2D numpy array. It reshapes img.GetDirection() results
    in a tuple to a 2D numpy array.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    numpy.ndarray
        A 2D numpy array with direction.
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    return np.array(img.GetDirection()).reshape(img.GetDimension(), img.GetDimension())


def _isDirectionIdentity(img: SITKImage) -> bool:
    """Check image identity.

    The function checks if the image direction represents the identity matrix
    (1 in diagonal).

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    bool
        Is it an identity or not.
    """
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    identity = bool(np.all(np.identity(img.GetDimension(), dtype="int").flatten() == img.GetDirection()))

    return identity


def getExtMpl(img: SITKImage) -> tuple[float, float, float, float]:
    """Get the extent of a slice in a format consistent with imshow of matplotlib module.

    The function gets the extent of an image defined as a SimpleITK image object
    describing a slice. Extent means the coordinates of the most side pixels' borders
    in each direction and are returned in format (left, right, bottom, top), which is
    consistent with the ``extent`` optional parameter of ``imshow`` of
    ``matplotlib.pyplot`` module.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image describing a slice.

    Returns
    -------
    tuple
        A tuple of extent values in the form (left, right, bottom, top).

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image describing a slice.

    See Also
    --------
        matplotlib.pyplot.imshow : displaying 2D images.
        getExtent : get the extent of the image in each direction.
        getSize : get the size of the image in each direction.
        arr : get squeezed array from image.

    Examples
    --------
    Assuming that the `img` is describing a slice (e.g. the shape is [100,1,300,1]), the line:

    >>> matplotlib.pyplot.imshow(fredtools.arr(img), extent=fredtools.getExtMpl(img))

    will display a 2D image of the shape 100x300 px in real coordinates.
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK_slice(img, raiseError=True)

    extent = [list(extent) for axis_idx, extent in enumerate(ft.getExtent(img)) if axis_idx in _getAxesNumberNotUnity(img)]
    extent[1] = extent[1][::-1]
    extent = [inner for outer in extent for inner in outer]

    return extent[0], extent[1], extent[2], extent[3]


def pos(img: SITKImage) -> Union[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Get voxels' centres for axes of the size different than one.

    The function calculates the voxels' centres of an image defined
    as a SimpleITK image object in each direction, only for those axes for
    which the size is more than one. The function is useful for plotting profiles.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    tuple or list of tuples
        A tuple with voxels' centres for the image describing a profile
        (the size in only one direction is greater than one) or list of tuples
        for all directions for which the size is greater than one.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
        getVoxelCentres : get voxels' centres of the image in each direction.
        vec : get a vector with values for the image describing a profile.

    Examples
    --------
    Let's assume that the `img` is a 3D image describing a profile, so is of size [1,200,1].
    It is possible to get the voxels' centres only in the Y direction:

    >>> fredtools.pos(img)
    (-174.658203125,
     -173.974609375,
     ...
    )

    This can be used for plotting profiles. The line:

    >>> matplotlib.pyplot.plot(fredtools.pos(img), fredtools.vec(img))

    will plot the profile in the Y direction of the image.
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    pos = ft.getVoxelCentres(img)
    pos = tuple([pos[i] for i in range(img.GetDimension()) if not img.GetSize()[i] == 1])

    if len(pos) == 1:
        pos = pos[0]

    return pos


def arr(img: SITKImage) -> NDArray:
    """Get squeezed array from image.

    The function gets a squeezed array (with no unitary dimensions) from
    an image defined as a SimpleITK image object. This can be used for plotting

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.

    Returns
    -------
    numpy array
        A numpy array with no unitary dimensions.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
        pos : get voxels' centres for axes of size different than one.
        getExtMpl : Get the extent of a slice in a format consistent with imshow of matplotlib module.
        vec : get a vector with values for the image describing a profile.

    Examples
    --------
    Assuming that the `img` is describing a slice (e.g. the shape is [100,1,300,1]), the line:

    >>> matplotlib.pyplot.imshow(fredtools.arr(img), extent=fredtools.getExtMpl(img))

    will display a 2D image of the shape 100x300 px in real coordinates.
    """
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    arr = sitk.GetArrayFromImage(img).squeeze()

    return arr


def vec(img: SITKImage) -> NDArray:
    """Get 1D array from image describing a profile.

    The function gets a squeezed (with no unitary dimensions), 1D array from
    an image defined as a SimpleITK image object describing a profile.
    This can be used for plotting

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image describing a profile.

    Returns
    -------
    numpy array
        A 1D numpy array.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image describing a profile.

    See Also
    --------
        pos : get voxels' centres for axes of the size different than one.
        arr : Get squeezed array from image.

    Examples
    --------
    Assuming that the `img` is describing a profile (e.g. the shape is [1,1,300,1]), the line:

    >>> matplotlib.pyplot.plot(fredtools.pos(img), fredtools.vec(img))

    will plot the profile in the Z direction of the image.
    """
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK_profile(img, raiseError=True)
    arr = sitk.GetArrayFromImage(img).squeeze()

    return arr


def isPointInside(img: SITKImage, point: PointLike | Iterable[PointLike], displayInfo: bool = False) -> bool | tuple[bool, ...]:
    """Check if a point or a list of points is inside the extent of an image.

    This function checks if a point or a list of points are inside the extent
    of an image defined as a SimpleITK image object. The check is done along
    the axes of the image, therefore, it is valid also for an image with
    a non-identity direction (flipped or rotated). The points at the border
    of the image are considered to be inside the image.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    point : Iterable[float] | Iterable[Iterable[float]]
        An iterable (numpy array, list of lists, etc) of N points.
        Every point must be of the image dimension size.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    bool | tuple[bool, ...]
        A single boolean value if a single point is provided,
        or a tuple of boolean values if a list of points is provided.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.
    ValueError
        If `point` is not a point or a list of points of the image dimension size.

    See Also
    --------
    getExtent : Get the extent of the image in each direction.
    transformPhysicalPointToContinuousIndex : transform physical points to continuous indices.

    Notes
    -----
    A point is inside the image when its continuous index is from -0.5 to N-0.5
    along every axis of the image, where N is the number of voxels along the axis.
    The continuous indices are calculated in floating-point arithmetic, therefore,
    a point lying exactly at the border of the image can be found outside the image,
    depending on the rounding.

    Examples
    --------
    Let's assume that the `img` is a 3D image with extent:

    >>> fredtools.getExtent(img)
    ((-175.0, 174.3),
     (-354.6, -70.9),
     (-786.2, -524.6))

    It means that the `img` expands from -175.0 to 174.3, from -354.6 to -70.9,
    and from -786.2 to -524.6 in the X, Y, and Z directions, respectively. Let's check
    if the point [0,0,0] and a list of points [[0,0,0],[0,-100,-600],[-170,-350,-780]]
    are inside the image extent:

    >>> fredtools.isPointInside(img, [0,0,0])
    False
    >>> fredtools.isPointInside(img, [[0,0,0],[0,-100,-600],[-170,-350,-780]])
    (False, True, True)
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # convert point to numpy array
    point = np.array(point, ndmin=1)

    # check if it is 1D array and expand to 2D if needed
    if point.ndim == 1:
        point = np.expand_dims(point, 0)

    # validate the points dimension
    if point.ndim != 2 or point.shape[1] != img.GetDimension():
        error = ValueError(f"The parameter 'point' must be a point or a list of points of the image dimension size ({img.GetDimension()}) but an array of shape {point.shape} was given.")
        _logger.error(error)
        raise error

    # calculate the continuous indices of the points, i.e. their positions along the axes of the image in the units of voxels
    indexToPoint = _getDirectionArray(img) * np.array(img.GetSpacing())
    indices = (point - np.array(img.GetOrigin())) @ np.linalg.inv(indexToPoint).T

    # a point is inside the image when its continuous index is from -0.5 to size-0.5 along every axis of the image
    isIns = np.all((indices >= -0.5) & (indices <= np.array(img.GetSize()) - 0.5), axis=1)

    if displayInfo:
        if np.all(isIns):
            _logger.info("All points are inside the image.")
        else:
            _logger.info("Not all points are inside the image.")

    return bool(isIns[0]) if len(isIns) == 1 else tuple(isIns)


def getStatistics(img: SITKImage, displayInfo: bool = False) -> StatisticsImageFilter:
    """Get statistics of image

    The function gets basic statistics of an image defined as
    a SimpleITK image object. It is a wrapper for
    SimpleITK.StatisticsImageFilter routine executed on the image.
    If the image is a vector image, it is silently converted to a scalar
    image being the sum of the vector components (with `fredtools.sumVectorImg`)
    and a warning is logged; the statistics are then calculated for the sum of vectors.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK filter
        SimpleITK image filter with image statistics.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
        SimpleITK.StatisticsImageFilter : more about possible statistics.

    Examples
    --------
    It is assumed that the image is a 3D dose distribution.
    Some statistics of the image, like the mean, standard deviation
    or sum can be calculated.

    >>> stat=fredtools.getStatistics(img)
    >>> stat.GetMean()
    -732.6387321958799
    >>> stat.GetSigma()
    468.4351857326367
    >>> stat.GetSum()
    -33870013138.0
    """
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    if ft._imgTypeChecker.isSITK_vector(img):
        _logger.warning("The input image is a vector image. Statistics returned for the sum of vectors.")
        img = ft.sumVectorImg(img)

    stat = sitk.StatisticsImageFilter()
    stat.Execute(img)

    if displayInfo:
        strLog = [f"Image mean/std: {stat.GetMean()}/{stat.GetSigma()}",
                  f"Image min/max: {stat.GetMinimum()}/{stat.GetMaximum()}",
                  f"Image sum: {stat.GetSum()}"]
        _logger.info("Image statistics:\n\t" + "\n\t".join(strLog))

    return stat


def getIntegral(img: SITKImage, displayInfo: bool = False) -> Numeric:
    """Get integral of image

    The function calculates the integral of an image defined as
    a SimpleITK image object. The integral is calculated as the sum
    of all voxel values multiplied by the voxel volume, where the voxel
    volume is the product of the image spacing (assumed to be in mm), hence
    the integral is expressed in the voxel value units times mm³.
    If the image is a vector image, it is converted to a scalar image being
    the sum of the vector components (with `fredtools.sumVectorImg`) and
    a warning is logged; the integral is then calculated for the sum of vectors.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    float
        A float value with the integral of the image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image.

    See Also
    --------
        getStatistics : get basic statistics of the image.
    """
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    if ft._imgTypeChecker.isSITK_vector(img):
        _logger.warning("The input image is a vector image. Integral returned for the sum of vectors.")
        img = ft.sumVectorImg(img)

    stat = ft.getStatistics(img)
    voxelVolume = np.prod(img.GetSpacing())
    integral = stat.GetSum() * voxelVolume

    if displayInfo:
        _logger.info(f"Image integral: {integral}")

    return float(integral)


def getStructVolume(imgMask: SITKImage, displayInfo: bool = False) -> float:
    """Get volume of a structure mask

    The function calculates the volume of a structure described by a binary
    or a floating mask defined as a SimpleITK image object. The volume is
    the integral of the mask (see `fredtools.getIntegral`), i.e. the sum of
    the voxel values multiplied by the voxel volume, where the image spacing
    is assumed to be in mm, and it is expressed in cm³. For a floating mask,
    the voxel values describe the fractional occupancy of the voxels by the
    structure, hence the partial volumes of the voxels at the structure border
    are taken into account. If the mask holds the 'ROIName' metadata (as the
    masks produced by `fredtools.mapStructToImg` do), the structure name is
    included in the displayed summary.

    Parameters
    ----------
    imgMask : SimpleITK Image
        An object of a SimpleITK image describing a binary or a floating mask.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    float
        A float value with the volume of the structure in cm³.

    Raises
    ------
    TypeError
        If `imgMask` is not an instance of a SimpleITK image describing
        a binary or a floating mask.

    See Also
    --------
        getIntegral : get the integral of an image.
        mapStructToImg : map a structure from an RS dicom to an image, producing a mask.
        getDVHMask : calculate the DVH of a mask, including its volume.
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK_mask(imgMask, raiseError=True)

    # the integral of a mask is the sum of the voxel values times the voxel volume in mm³
    volume = ft.getIntegral(imgMask) / 1e3

    if displayInfo:
        # masks produced by mapStructToImg carry the structure name in the metadata
        if "ROIName" in imgMask.GetMetaDataKeys():
            _logger.info(f"Volume of the structure '{imgMask.GetMetaData('ROIName')}': {volume:.3f} cm³")
        else:
            _logger.info(f"Structure volume: {volume:.3f} cm³")

    return float(volume)


def compareImg(img1: SITKImage, img2: SITKImage, decimal: int = 3, displayInfo: bool = False) -> bool:
    """Compare two images pixel by pixel.

    The function gets two images defined as instances of a SimpleITK image
    object and compares them pixel by pixel. The comparison is done with
    a given decimal tolerance.

    Parameters
    ----------
    img1 : SimpleITK Image
        An object of a SimpleITK image.
    img2 : SimpleITK Image
        An object of a SimpleITK image.
    decimal: int, optional
        The number of decimal places to compare the images. (def. 3)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    bool
        A true/false value describing if the images are the same
        in the sense of the pixel values.

    Raises
    ------
    TypeError
        If `img1` or `img2` is not an instance of a SimpleITK image.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img1, raiseError=True)
    ft._imgTypeChecker.isSITK(img2, raiseError=True)

    if not ft.compareImgFoR(img1, img2):
        _logger.warning("The images have different FoR.")

    if not img1.GetPixelID() == img2.GetPixelID():
        _logger.warning(f"The images have different pixel types. The 'img1' type is {img1.GetPixelIDTypeAsString()} and 'img2' type is {img2.GetPixelIDTypeAsString()}.")

    try:
        np.testing.assert_array_almost_equal(sitk.GetArrayFromImage(img1), sitk.GetArrayFromImage(img2), decimal=decimal)
        if displayInfo:
            _logger.info(f"Images are equal within {decimal} decimal places.")
        return True
    except AssertionError:
        if displayInfo:
            _logger.info(f"Images are different within {decimal} decimal places.")
        return False


def compareImgFoR(img1: SITKImage, img2: SITKImage, decimal: int = 3, displayInfo: bool = False) -> bool:
    """Compare two images frame of reference

    The function gets two images defined as instances of a SimpleITK image
    object and compares the frame of reference, i.e. dimension, size, origin,
    spacing and direction.

    Parameters
    ----------
    img1 : SimpleITK Image
        An object of a SimpleITK image.
    img2 : SimpleITK Image
        An object of a SimpleITK image.
    decimal: int, optional
        Use rounding to a given number of decimals when comparing origin and spacing. (def. 3)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    bool
        A true/false value describing if the images are the same
        in the sense of the frame of reference.

    Raises
    ------
    TypeError
        If `img1` or `img2` is not an instance of a SimpleITK image.

    See Also
    --------
        compareImg : compare two images voxel by voxel.
        compareImgFoROverlap : check if the frames of reference of two images overlap.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img1, raiseError=True)
    ft._imgTypeChecker.isSITK(img2, raiseError=True)

    # compare dimension
    dimensionMatch = img1.GetDimension() == img2.GetDimension()

    # compare size
    sizeMatch = img1.GetSize() == img2.GetSize()

    # compare origin, spacing and direction (only possible for the same dimension)
    if dimensionMatch:
        originMatch = bool(np.all(np.round(np.array(img1.GetOrigin()), decimals=decimal) == np.round(np.array(img2.GetOrigin()), decimals=decimal)))
        spacingMatch = bool(np.all(np.round(np.array(img1.GetSpacing()), decimals=decimal) == np.round(np.array(img2.GetSpacing()), decimals=decimal)))
        directionMatch = bool(np.all(np.array(img1.GetDirection()) == np.array(img2.GetDirection())))
    else:
        originMatch = spacingMatch = directionMatch = False

    match = (dimensionMatch and sizeMatch and originMatch and spacingMatch and directionMatch)

    # compare values if displayInfo
    if match and displayInfo:
        # valuesMatch = np.allclose(sitk.GetArrayFromImage(img1), sitk.GetArrayFromImage(img2), rtol=0, atol=1 / (10**decimals), equal_nan=True)
        valuesMatch = ft.compareImg(img1, img2, decimal=decimal)
    else:
        valuesMatch = False

    if displayInfo:
        strLog = [
            f"Dimension matching:       {dimensionMatch}",
            f"Size matching:            {sizeMatch}",
            f"Origin matching:          {originMatch} ({decimal} decimals tolerance)",
            f"Spacing matching:         {spacingMatch} ({decimal} decimals tolerance)",
            f"Direction matching:       {directionMatch}",
            f"Pixel-to-pixel matching:  {valuesMatch} ({decimal} decimals tolerance)",
        ]
        _logger.info("FoRs matching:\n\t" + "\n\t".join(strLog))

    return bool(match)


def compareImgFoROverlap(img1: SITKImage, img2: SITKImage, decimal: int = 3, displayInfo: bool = False) -> bool:
    """Check if the frames of reference of two images overlap.

    The function gets two images defined as instances of a SimpleITK image
    object and checks if the volumes occupied by the images, i.e. the boxes enclosed
    by the outer edges of their voxels, overlap at least partially. The images can
    have different size, spacing, origin and direction, but they must have the
    same dimension. Images that only touch each other (with a common face, edge or
    corner but no common volume) are considered detached.

    Parameters
    ----------
    img1 : SimpleITK Image
        An object of a SimpleITK image.
    img2 : SimpleITK Image
        An object of a SimpleITK image.
    decimal: int, optional
        Use rounding to a given number of decimals of the overlap depth. (def. 3)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    bool
        A true/false value describing if the frames of reference
        of the images overlap at least partially.

    Raises
    ------
    TypeError
        If `img1` or `img2` is not an instance of a SimpleITK image.
    ValueError
        If `img1` and `img2` have different dimensions.

    See Also
    --------
        compareImgFoR : compare two images frame of reference.

    Notes
    -----
    The overlap is determined by the overlap depth, i.e. the radius of the largest sphere
    (circle for 2D images) that fits inside both images, found with linear programming
    (``scipy.optimize.linprog``). The images overlap if the overlap depth, given in the same
    length unit as the images (in [mm] by default) and rounded to `decimal` decimals, is positive.
    It is zero for touching images and negative for detached images. The method is exact for
    images of any dimension and any direction matrices.
    """
    import fredtools as ft
    import numpy as np
    from scipy.optimize import linprog

    ft._imgTypeChecker.isSITK(img1, raiseError=True)
    ft._imgTypeChecker.isSITK(img2, raiseError=True)

    if img1.GetDimension() != img2.GetDimension():
        error = ValueError(f"The images have different dimensions ({img1.GetDimension()} and {img2.GetDimension()}) and their overlap cannot be determined.")
        _logger.error(error)
        raise error
    dimension = img1.GetDimension()

    # each image occupies the box in which the continuous index along each axis j, i_j = a_j * (p - origin) with a_j being
    # the row j of the inverse direction matrix divided by the spacing, is within [-0.5, size_j - 0.5]. The linear program
    # maximises t, the distance of a point p from all faces of both boxes (constraint for each face: +-a_j * p + t * |a_j| <= bound),
    # so that the optimum is the radius of the largest sphere inside both images (positive for a common volume).
    A, b = [], []
    for img in (img1, img2):
        rows = np.linalg.inv(_getDirectionArray(img)) / np.array(img.GetSpacing())[:, None]
        rowsOrigin = rows @ np.array(img.GetOrigin())
        for row, rowOrigin, size in zip(rows, rowsOrigin, img.GetSize()):
            rowNorm = np.linalg.norm(row)
            A.append([*-row, rowNorm])  # lower face: i_j >= -0.5
            b.append(0.5 - rowOrigin)
            A.append([*row, rowNorm])  # upper face: i_j <= size_j - 0.5
            b.append(size - 0.5 + rowOrigin)
    result = linprog(c=[0] * dimension + [-1], A_ub=A, b_ub=b, bounds=[(None, None)] * (dimension + 1), method="highs")
    if not result.success:
        error = RuntimeError(f"The overlap of the images could not be determined: {result.message}")
        _logger.error(error)
        raise error
    overlapDepth = float(-result.fun)
    overlap = bool(np.round(overlapDepth, decimals=decimal) > 0)

    if displayInfo:
        strLog = [
            f"FoRs overlapping:  {overlap} ({decimal} decimals tolerance)",
            f"Overlap depth:     {overlapDepth:.{decimal}f} mm (radius of the largest sphere inside both images, negative when detached)",
        ]
        _logger.info("FoRs overlap:\n\t" + "\n\t".join(strLog))

    return overlap

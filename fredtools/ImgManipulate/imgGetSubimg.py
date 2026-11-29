from fredtools._typing import *
from fredtools import getLogger
_logger = getLogger(__name__)


def getSlice(img: SITKImage, point: PointLike, plane: str = "XY", displayInfo: bool = False, **kwargs) -> SITKImage:
    """Get 2D slice from image.

    The function calculates a 2D slice image through a specified
    `point` in a specified `plane` from an image defined as a SimpleITK
    image object. The slice is returned as an instance of a SimpleITK image
    object of the same dimension but describing a slice (the dimension
    of only two axes are different than one). The slice through a specified
    point is calculated with a specified `interpolation` type.

    Parameters
    ----------
    img : SimpleITK Image
        Object of a SimpleITK image.
    point : array_like
        Point to generate the 2D slice through. It should have the length
        of the image dimension. A warning will be generated if the point is
        not inside the image extent and `displayInfo` is True.
    plane : str, optional
        Plane to generate the 2D slice given as a string. The string
        should have the form of two letters from [XYZT] set with +/- signs
        (if no sign is provided, then + is assumed). For instance, it can be:
        `XY`,`ZY`,`-YX`, `Y-T`, etc. If the minus sign is found, then the
        image is flipped in the following direction. The order of the axis is
        important and the output will be generated in this way to be consistent
        with the axes displayed with matplotlib.pyplot.imshow. For instance,
        plane `Z-X` will display Z-axis on X-axis in imshow and Y-axis
        of imshow will be a reversed X-axis of the image. (def. 'XY')
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)
    **kwargs : optional
        Additional keyword arguments determining the interpolation method:

            -  interpolation : {'linear', 'nearest', 'spline'}, determines the interpolation method (def. 'linear').
               With 'nearest', a position lying exactly halfway between two voxels takes the voxel with the higher index, the same on every platform.
               'spline' is a B-spline interpolation passing through the voxel values, which can overshoot near sharp edges.
            -  splineOrder : int, order of spline interpolation, must be in range 1-5 (def. 3).

    Returns
    -------
    SimpleITK Image
        An instance of a SimpleITK image object describing a slice.

    Raises
    ------
    TypeError
        If `img` is not an instance of a 3D or 4D SimpleITK image object.
    AttributeError
        If the dimension of `point` does not match the `img` dimension,
        or if the `plane` parameter cannot be recognised.

    See Also
    --------
        matplotlib.pyplot.imshow : displaying 2D images.
        getExtent : get extent of the image in each direction.
        arr : get squeezed array from image.

    Examples
    --------
    The example below shows how to generate and display a 2D slice along 'ZX'
    (with reversed X) axes from a 3D image through a specified point of the 3D image.

    >>> img3D = fredtools.readMHD('imageCT.mhd')
    >>> sl2D = fredtools.getSlice(img3D, point=[0,-212.42,-654.8], plane='Z-X', displayInfo=True)
    >>> matplotlib.pyplot.imshow(fredtools.arr(sl2D), extent=fredtools.getExtMpl(sl2D))
    >>> matplotlib.pyplot.xlabel('Z [mm]')
    >>> matplotlib.pyplot.ylabel('X [mm] (reversed)')
    """
    import re
    import SimpleITK as sitk
    import fredtools as ft
    import numpy as np

    if not (ft._imgTypeChecker.isSITK3D(img) or ft._imgTypeChecker.isSITK4D(img)):
        error = TypeError(f"The object '{type(img)}' is not an instance of a 3D or 4D SimpleITK image.")
        _logger.error(error)
        raise error

    # check if point dimension matches the img dim.
    if len(list(point)) != img.GetDimension():
        error = AttributeError(f"Dimension of 'point' {point} does not match 'img' dimension {img.GetDimension()}.")
        _logger.error(error)
        raise error

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(**kwargs)

    # check if plane is in proper format
    plane = plane.upper()
    if not {"X", "Y", "Z", "T", "-", "+"}.issuperset(plane):
        error = AttributeError(f"Plane parameter '{plane}' cannot be recognised. Only letters 'X','Y','Z','T','-','+' are supported.")
        _logger.error(error)
        raise error
    if len(plane) > 4:
        error = AttributeError(f"Plane parameter '{plane}' cannot be recognised. The length of the plane parameter should be less than or equal to 4.")
        _logger.error(error)
        raise error

    # remove all signs from the plane definition
    planeSimple = re.sub("[-+]", "", plane)

    # determine available axis names based on img dimension
    axesNameAvailable = ["X", "Y", "Z", "T"][0: img.GetDimension()]

    # check if plane definition is correct for img dimension
    for planeSimpleAxis in planeSimple:
        if not planeSimpleAxis in axesNameAvailable:
            error = AttributeError(f"Axis '{planeSimpleAxis}' cannot be recognised for 'img' of dimension {img.GetDimension()}. Only {axesNameAvailable} are possible.")
            _logger.error(error)
            raise error

    # determine axes for slice
    axisNo = []
    for planeSimpleAxis in planeSimple:
        axisNo.append([i for i, x in enumerate([planeSimpleAxis == i for i in axesNameAvailable]) if x][0])
    axisVec = np.zeros(img.GetDimension())
    axisVec[axisNo] = 1

    # determine shape
    slSize = np.array(img.GetSize()) * axisVec
    slSize[slSize == 0] = 1

    # determine origin 3D
    slOrigin3D = np.array(point, dtype="float64")
    slOrigin3D[axisNo] = np.array(img.GetOrigin())[axisNo]

    # generate slice
    sl = sitk.Resample(img,
                       size=[int(x) for x in slSize],  # type: ignore
                       transform=ft._helper.getHalfwayToHigherIndexTransform(img, interpolator),  # halfway positions take the higher index (nearest)
                       outputSpacing=img.GetSpacing(),
                       outputDirection=img.GetDirection(),
                       outputOrigin=slOrigin3D,
                       interpolator=interpolator,
                       )

    # swap axes if requested
    if axisNo != sorted(axisNo):
        permuteOrder = list(range(img.GetDimension()))
        permuteOrder[axisNo[0]], permuteOrder[axisNo[1]] = permuteOrder[axisNo[1]], permuteOrder[axisNo[0]]
        sl = sitk.PermuteAxes(sl, order=permuteOrder)

    # flip axes if requested
    if "-" in plane:
        axesFlip = [False] * img.GetDimension()
        for axesNameAvailable_idx, axesNameAvailable in enumerate(axesNameAvailable):
            if not re.findall("(-){:s}".format(axesNameAvailable), plane):
                continue
            else:
                axesFlip[axesNameAvailable_idx] = True
        sl = sitk.Flip(sl, flipAxes=axesFlip)

    if displayInfo:
        if not ft.isPointInside(img, point):
            _logger.warning(f"Warning: the point {point} is not inside the image extent: {ft.getExtent(img)}.")
        _logger.info(f"Getting {plane} slice through point {np.array(point)}" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(sl))

    return sl


def getProfile(img: SITKImage, point: PointLike, axis: str = "X", displayInfo: bool = False, **kwargs) -> SITKImage:
    """Get 1D profile from image along an axis.

    The function calculates a 1D profile image through a specified
    `point` in a specified `axis` from an image defined as a SimpleITK
    image object. The profile is returned as an instance of a SimpleITK image
    object of the same dimension but describing a profile (the dimension
    of only one axes is different than one). The profile through a specified
    point is calculated with a specified `interpolation` type.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    point : array_like
        Point to generate the 1D profile through. It should have the length
        of the image dimension. A warning will be generated if the point is
        not inside the image extent and `displayInfo` is True.
    axis : str, optional
        Axis to generate the 1D profile given as a string. The string
        should have the form of one letter from [XYZT] set with +/- signs
        (if no sign is provided, then + is assumed). For instance, it can be:
        `X`,`Y`,`-Z`, etc. If the minus sign is found, then the
        image is flipped in the following direction. (def. 'X')
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)
    **kwargs : optional
        Additional keyword arguments determining the interpolation method:

            -  interpolation : {'linear', 'nearest', 'spline'}, determines the interpolation method (def. 'linear').
               With 'nearest', a position lying exactly halfway between two voxels takes the voxel with the higher index, the same on every platform.
               'spline' is a B-spline interpolation passing through the voxel values, which can overshoot near sharp edges.
            -  splineOrder : int, order of spline interpolation, must be in range 1-5 (def. 3).

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image describing a profile.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object, or if it
        already describes a profile.
    AttributeError
        If the dimension of `point` does not match the `img` dimension,
        or if the `axis` parameter cannot be recognised.

    See Also
    --------
        matplotlib.pyplot.plot : displaying profiles.
        pos : get voxels' centres for axes of size different than one.
        vec : get a vector with values for the img describing a profile.

    Examples
    --------
    The example below shows how to generate and display a 1D profile along 'Y'
    (reversed) axis from a 3D image through a specified point of the 3D image.

    >>> img3D = fredtools.readMHD('imageCT.mhd')
    >>> pr1D = fredtools.getProfile(img3D, point=[0,-212.42,-654.8], axis='-Y', displayInfo=True)
    >>> matplotlib.pyplot.plot(fredtools.pos(pr1D), fredtools.vec(pr1D))
    >>> matplotlib.pyplot.xlabel('Y [mm] (reversed)')
    >>> matplotlib.pyplot.ylabel('Values')
    """
    import re
    import warnings
    import SimpleITK as sitk
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # check if img is already a profile
    if ft._imgTypeChecker.isSITK_profile(img):
        error = TypeError(f"The object '{type(img)}' is already an instance SimpleITK image describing a profile.")
        _logger.error(error)
        raise error

    # check if point dimension matches the img dim.
    point = list(point)
    if (len(point) != img.GetDimension()) and (len(point) != len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))):
        error = AttributeError(f"Dimension of 'point' {point} is {len(point)}. The 'img' is of dimension {img.GetDimension()} but is describing a {len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))}D image. The 'point' should have dimension {len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))} or {img.GetDimension()}.")
        _logger.error(error)
        raise error

    # correct point is needed
    if len(point) < img.GetDimension():
        pointCorr = np.array(img.GetOrigin())
        pointCorr[list(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))] = point
        point = list(pointCorr)

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(**kwargs)

    # check if axis is in proper format
    axis = axis.upper()
    if not {"X", "Y", "Z", "T", "-", "+"}.issuperset(axis):
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. Only letters 'X','Y','Z','T','-','+' are supported.")
        _logger.error(error)
        raise error
    if len(axis) > 2:
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. The length of the plane parameter should be less than or equal to 2.")
        _logger.error(error)
        raise error

    # remove all signs from the axis definition
    axisSimple = re.sub("[-+]", "", axis)

    # determine available axis names based on img dimension
    axesNameAvailable = ["X", "Y", "Z", "T"][0: img.GetDimension()]

    # check if profile definition is correct for img dimension
    if not axisSimple in axesNameAvailable:
        error = AttributeError(f"Axis '{axisSimple}' cannot be recognised for 'img' of dimension {img.GetDimension()}. Only {axesNameAvailable} are possible.")
        _logger.error(error)
        raise error

    # determine axis for profile
    axisNo = [i for i, x in enumerate([axisSimple == i for i in axesNameAvailable]) if x][0]
    axisVec = np.zeros(img.GetDimension())
    axisVec[axisNo] = 1

    # determine shape
    prSize = np.array(img.GetSize()) * axisVec
    prSize[prSize == 0] = 1

    # determine origin
    prOrigin = list(point)
    prOrigin[axisNo] = img.GetOrigin()[axisNo]

    # generate profile
    prof = sitk.Resample(img,
                         size=[int(x) for x in prSize],  # type: ignore
                         transform=ft._helper.getHalfwayToHigherIndexTransform(img, interpolator),  # halfway positions take the higher index (nearest)
                         outputSpacing=img.GetSpacing(),
                         outputDirection=img.GetDirection(),
                         outputOrigin=prOrigin,
                         interpolator=interpolator,
                         )

    # flip axes if requested
    if "-" in axis:
        axesFlip = [False] * img.GetDimension()
        axesFlip[axisNo] = True
        prof = sitk.Flip(prof, flipAxes=axesFlip)

    if displayInfo:
        if not ft.isPointInside(img, point):
            _logger.warning(f"Warning: the point {point} is not inside the image extent: {ft.getExtent(img)}.")
        _logger.info(f"Getting {axis} profile through point {np.array(point)}" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(prof))

    return prof


def getPoint(img: SITKImage, point: PointLike, displayInfo: bool = False, **kwargs):
    """Get point value from image.

    The function calculates a point value in a specified `point` from an
    image defined as a SimpleITK image object. The point is returned as an
    instance of a SimpleITK image object of the same dimension but describing
    a point (the dimension of all axes is equal to one). The point value in
    a specified point is calculated with a specified `interpolation` type.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    point : array_like
        Point to generate the value. It should have the length of the image
        dimension. A warning will be generated if the point is not inside
        the image extent and `displayInfo` is True.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)
    **kwargs : optional
        Additional keyword arguments determining the interpolation method:

            -  interpolation : {'linear', 'nearest', 'spline'}, determines the interpolation method (def. 'linear').
               With 'nearest', a position lying exactly halfway between two voxels takes the voxel with the higher index, the same on every platform.
               'spline' is a B-spline interpolation passing through the voxel values, which can overshoot near sharp edges.
            -  splineOrder : int, order of spline interpolation, must be in range 1-5 (def. 3).

    Returns
    -------
    SimpleITK Image
        An instance of a SimpleITK image object describing a point.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object, or if it
        already describes a point.
    AttributeError
        If the dimension of `point` does not match the `img` dimension.

    Examples
    --------
    The example below shows how to generate a point value for various interpolation
    types from a 3D image in a specified point of the 3D image.

    >>> img3D = fredtools.readMHD('imageCT.mhd')
    >>> pointValue = fredtools.getPoint(img3D, point=[0,-212.42,-654.8])
    >>> fredtools.arr(pointValue)
    array(45, dtype=int16)
    >>> fredtools.arr(fredtools.getPoint(img3D, point=[0,-212.42,-654.8], interpolation='nearest'))
    array(37, dtype=int16)
    >>> fredtools.arr(fredtools.getPoint(img3D, point=[0,-212.42,-654.8], interpolation='linear'))
    array(45, dtype=int16)
    >>> fredtools.arr(fredtools.getPoint(img3D, point=[0,-212.42,-654.8], interpolation='spline', splineOrder=5))
    array(43, dtype=int16)
    """
    import warnings
    import SimpleITK as sitk
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # check if img is already a point
    if ft._imgTypeChecker.isSITK_point(img):
        error = TypeError(f"The object '{type(img)}' is already an instance SimpleITK image describing a point.")
        _logger.error(error)
        raise error

    # check if point dimension matches the img dim.
    point = list(point)
    if (len(point) != img.GetDimension()) and (len(point) != len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))):
        error = AttributeError(f"Dimension of 'point' {point} is {len(point)}. The 'img' is of dimension {img.GetDimension()} but is describing a {len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))}D image. The 'point' should have dimension {len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))} or {img.GetDimension()}.")
        _logger.error(error)
        raise error

    # correct point if needed
    if len(point) < img.GetDimension():
        pointCorr = np.array(img.GetOrigin(), dtype="float64")
        pointCorr[list(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))] = point
        point = list(pointCorr)

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(**kwargs)

    # generate point value
    pointVal = sitk.Resample(img,
                             size=[1] * img.GetDimension(),
                             transform=ft._helper.getHalfwayToHigherIndexTransform(img, interpolator),  # halfway positions take the higher index (nearest)
                             outputSpacing=img.GetSpacing(),
                             outputDirection=img.GetDirection(),
                             outputOrigin=[float(x) for x in point],
                             interpolator=interpolator,
                             )

    if displayInfo:
        if not ft.isPointInside(img, point):
            _logger.warning(f"Warning: the point {point} is not inside the image extent: {ft.getExtent(img)}.")
        if ft._imgTypeChecker.isSITK_vector(img):
            _logger.info(f"Getting value at point {np.array(point)}: vector of {len(ft.arr(pointVal))} values" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(pointVal))
            _logger.debug(f"Vector of point values:\n {ft.arr(pointVal)}")
        else:
            _logger.info(f"Getting value at point {np.array(point)}: {ft.arr(pointVal)}" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(pointVal))

    return pointVal


def getInteg(img: SITKImage, axis: str = "X", displayInfo: bool = False) -> SITKImage:
    """Get 1D integral profile from an image.

    The function calculates a 1D integral profile image along the specified `axis`
    from an image defined as a SimpleITK image object. The integral profile is
    returned as an instance of a SimpleITK image object of the same dimension
    but describing a profile (the dimension of only one axes is different than one).
    The integral means the sum of the voxel values multiplied by the voxel size
    along the accumulated directions.
    The routine is useful to calculate integral depth dose (IDD) distributions.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    axis : str, optional
        Axis to generate the 1D integral profile given as a string. The string
        should have the form of one letter from [XYZT] set with +/- signs
        (if no sign is provided, then + is assumed). For instance, it can be:
        `X`, `Y`, `-Z`, etc. If the minus sign is found, then the
        image is flipped in the following direction. (def. "X")
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Instance of a SimpleITK image object describing a profile.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object, or if it
        already describes a profile.
    AttributeError
        If the `axis` parameter cannot be recognised.

    See Also
    --------
        matplotlib.pyplot.plot : displaying profiles.
        pos : get voxels' centres for axes of size different than one.
        vec : get a vector with values for the img describing a profile.

    Examples
    --------
    The example below shows how to generate and display a 1D integral profile
    along Y axis from a 3D image.

    >>> img3D = fredtools.readMHD('imageCT.mhd')
    >>> in1D = fredtools.getInteg(img3D, axis='Y', displayInfo=True)
    >>> matplotlib.pyplot.plot(fredtools.pos(in1D), fredtools.vec(in1D))
    >>> matplotlib.pyplot.xlabel('Y [mm]')
    >>> matplotlib.pyplot.ylabel('Values per unitary volume')
    """
    import re
    import SimpleITK as sitk
    import fredtools as ft
    import numpy as np

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # check if img is already a profile or integral
    if ft._imgTypeChecker.isSITK_profile(img):
        error = TypeError(f"The object '{type(img)}' is already an instance SimpleITK image describing a profile or integral.")
        _logger.error(error)
        raise error

    # check if axis is in proper format
    axis = axis.upper()
    if not {"X", "Y", "Z", "T", "-", "+"}.issuperset(axis):
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. Only letters 'X','Y','Z','T','-','+' are supported.")
        _logger.error(error)
        raise error
    if len(axis) > 2:
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. The length of the plane parameter should be less than or equal to 2.")
        _logger.error(error)
        raise error

    # remove all signs from the axis definition
    axisSimple = re.sub("[-+]", "", axis)

    # determine available axis names based on img dimension
    axesNameAvailable = ["X", "Y", "Z", "T"][0: img.GetDimension()]

    # check if profile definition is correct for img dimension
    if not axisSimple in axesNameAvailable:
        error = AttributeError(f"Axis '{axisSimple}' cannot be recognised for 'img' of dimension {img.GetDimension()}. Only {axesNameAvailable} are possible.")
        _logger.error(error)
        raise error

    # determine axis to accumulate and axis of integral
    if not axisSimple in axesNameAvailable:
        error = AttributeError(f"Axis '{axisSimple}' cannot be recognised for 'img' of dimension {img.GetDimension()}. Only {axesNameAvailable} are possible.")
        _logger.error(error)
        raise error
    axesAcc = [i for i, x in enumerate([axisSimple == i for i in axesNameAvailable]) if not x]
    axesInteg = [i for i, x in enumerate([axisSimple == i for i in axesNameAvailable]) if x][0]

    # generate integ profile
    integ = img
    for axisAcc in axesAcc:
        integ = sitk.SumProjection(integ, projectionDimension=axisAcc)
    integ *= np.prod(np.array(img.GetSpacing())[axesAcc])

    # determine and set new origin
    origin = list(ft.getImageCenter(img))
    origin[ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(integ)[0]] = img.GetOrigin()[ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(integ)[0]]
    integ.SetOrigin(origin)

    # flip axes if requested
    if "-" in axis:
        axesFlip = [False] * img.GetDimension()
        axesFlip[axesInteg] = True
        integ = sitk.Flip(integ, flipAxes=axesFlip)

    if displayInfo:
        _logger.info(f"Getting integral profile along {axis} axis" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(integ))

    return integ


def getCumSum(img: SITKImage, axis: str = "X", displayInfo: bool = False) -> SITKImage:
    """Get cumulative sum image.

    The function calculates a cumulative sum image along the specified `axis`
    from an image defined as a SimpleITK image object. The cumulative sum image is
    returned as an instance of a SimpleITK image object of the same dimension.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    axis : str, optional
        An axis is used to generate the cumulative sum given as a string. The string
        should have the form of one letter from [XYZT] set. (def. "X")
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Instance of a SimpleITK image object describing the cumulative sum image
        (same size as `img`).

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    AttributeError
        If the `axis` parameter cannot be recognised.

    See Also
    --------
        getInteg : get 1D integral profile from an image.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    # validate imgCT
    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # check if axis is in proper format
    axis = axis.upper()
    if not {"X", "Y", "Z", "T"}.issuperset(axis):
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. Only letters 'X', 'Y', 'Z', 'T' are supported.")
        _logger.error(error)
        raise error
    if len(axis) > 1:
        error = AttributeError(f"Axis parameter '{axis}' cannot be recognised. The length of the plane parameter should be less than or equal to 1.")
        _logger.error(error)
        raise error

    # determine available axis names based on img dimension
    axesNameAvailable = ["X", "Y", "Z", "T"][0: img.GetDimension()]

    # check if the profile definition is correct for img dimension
    if not axis in axesNameAvailable:
        error = AttributeError(f"Axis '{axis}' cannot be recognised for 'img' of dimension {img.GetDimension()}. Only {axesNameAvailable} are possible.")
        _logger.error(error)
        raise error

    # determine axis along which to calculate the cumulative sum
    axisxyz = [i for i, x in enumerate([axis.upper() == i for i in axesNameAvailable]) if x][0]  # in xyz convention for simpleITK
    axisijk = [i for i, x in enumerate([axis.upper() == i for i in axesNameAvailable[::-1]]) if x][0]  # in ijk convention for numpy

    # calculate the cumulative sum along the requested axis
    arr = sitk.GetArrayFromImage(img)
    arrCumSum = np.cumsum(arr, axis=axisijk)
    imgCumSum = sitk.GetImageFromArray(arrCumSum)
    imgCumSum.CopyInformation(img)
    ft._helper.copyImgMetaData(img, imgCumSum)

    if displayInfo:
        _logger.info(f"Getting cumulative sum along {axis} axis" + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgCumSum))

    return imgCumSum


def _calcPointsAlongLine(pointA: PointLike, pointB: PointLike, spacing: Numeric) -> NDArray:
    """Calculate points along a line between two points with given spacing.

    Parameters
    ----------
    pointA : np.ndarray
        Starting point of the line.
    pointB : np.ndarray
        Ending point of the line.
    spacing : float
        Spacing between points along the line.

    Returns
    -------
    NDArray
        Array of points along the line.
    """
    import numpy as np

    pointA = np.array(pointA)
    pointB = np.array(pointB)

    # check points
    if not len(pointA) == len(pointB):
        error = ValueError(f"Points 'pointA' and 'pointB' must have the same dimension. Got {len(pointA)} and {len(pointB)}.")
        _logger.error(error)
        raise error

    lineLength = np.linalg.norm(pointB - pointA)
    lineDir = (pointB - pointA) / lineLength
    numPoints = int(np.ceil(lineLength / spacing)) + 1
    points = np.array([pointA + i * spacing * lineDir for i in range(numPoints)])

    return points


def _calcPositionsAlongLine(points: Iterable[PointLike], origin: PointLike) -> NDArray:
    """Calculate positions along a line with respect to an origin point.

    Parameters
    ----------
    points : Iterable[PointLike]
        Points along the line.
    origin : PointLike
        Origin point for position calculation.

    Returns
    -------
    NDArray
        Array of positions along the line.
    """
    import numpy as np

    origin = np.array(origin)
    points = np.array(points)
    lineDir = (points[-1] - points[0]) / np.linalg.norm(points[-1] - points[0])

    positions = np.linalg.norm(np.array(points) - origin, axis=1) * np.sign(np.dot(np.array(points) - origin, lineDir))

    return positions


def getProfilePoints(img: SITKImage, pointA: PointLike, pointB: PointLike, spacing: Numeric = 1, origin: Literal["start", "center", "image"] | PointLike = "center", displayInfo: bool = False, **kwargs) -> Tuple[tuple, tuple]:
    """Get 1D profile between points.

    The function gets a profile of an image defined as a SimpleITK
    image object, between two points, `pointA` and `pointB`, with a given step size (spacing).
    The values at the given points are interpolated from the image.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    pointA : array_like
        The starting point of the profile.
    pointB : array_like
        The ending point of the profile.
    spacing : scalar, optional
        The spacing between profile points. (def. 1)
    origin : {'start', 'center', 'image'} or array_like, optional
        The origin for the calculation of the profile positions.
        The following options are available:

            -  'start': positions calculated starting from `pointA`.
            -  'center': positions calculated with respect to the line centre.
            -  'image': positions calculated with respect to the image 0 point.
            -  array_like: positions calculated with respect to the given point.

        (def. 'center')
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)
    **kwargs : optional
        Additional keyword arguments determining the interpolation method:

            -  interpolation : {'linear', 'nearest', 'spline'}, determines the interpolation method (def. 'linear').
               With 'nearest', a position lying exactly halfway between two voxels takes the voxel with the higher index, the same on every platform.
               'spline' is a B-spline interpolation passing through the voxel values, which can overshoot near sharp edges.
               It is not available for 4D images.
            -  splineOrder : int, order of spline interpolation, must be in range 1-5 (def. 3).

    Returns
    -------
    tuple of two tuples
        A tuple of the positions along the profile line and a tuple of the
        interpolated values at the profile points. The points outside
        the image extent get numpy.nan values.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    ValueError
        If the dimension of `pointA`, `pointB` or the origin point does not
        match the `img` dimension, if the `origin` parameter cannot be
        recognised, or if the 'spline' interpolation is requested for a 4D image.

    See Also
    --------
        isPointInside : check if a point or a list of points is inside the extent of an image.

    Notes
    -----
    The profile points are checked to be inside the image along the axes of the image,
    therefore, the image can have a non-identity direction (flipped or rotated).

    The position of a profile point in the image is calculated in floating-point arithmetic,
    therefore, a point lying exactly at the border of the image gets the interpolated value
    or numpy.nan, depending on the rounding. With the 'nearest' interpolation, a point at the
    lower border of the image always gets the value and a point at the upper border always
    gets numpy.nan.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    # validate imgCT
    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # check if point dimension matches the img dim.
    pointA = np.array(pointA)
    pointB = np.array(pointB)
    if len(pointA) != img.GetDimension() or len(pointB) != img.GetDimension():
        error = ValueError(f"Point dimension {len(pointA)} or {len(pointB)} does not match image dimension {img.GetDimension()}.")
        _logger.error(error)
        raise error

    # check origin
    originPoint: PointLike = np.zeros(img.GetDimension())
    originStr: str = "unknown"
    if isinstance(origin, str):
        originStr = origin
        if originStr not in ["start", "center", "image"]:
            error = ValueError(f"Origin parameter '{originStr}' is not recognised. Available options are 'start', 'center', 'image' or a point-like object.")
            _logger.error(error)
            raise error
    elif isinstance(origin, Iterable) and all(isinstance(p, Numeric) for p in origin):
        originPoint = np.array(origin)
        originStr = "point"
        if len(originPoint) != img.GetDimension():
            error = ValueError(f"Origin point dimension {len(originPoint)} does not match image dimension {img.GetDimension()}.")
            _logger.error(error)
            raise error

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(**kwargs)

    # the spline interpolation is available only for 2D and 3D images
    if img.GetDimension() > 3 and interpolator not in [sitk.sitkNearestNeighbor, sitk.sitkLinear]:
        error = ValueError(f"The spline interpolation is not available for {img.GetDimension()}D images. Use the 'linear' or 'nearest' interpolation.")
        _logger.error(error)
        raise error

    # calculate points along the line
    points = _calcPointsAlongLine(pointA, pointB, spacing)

    # interpolate values at the points (for the spline interpolation, the B-spline coefficients are calculated once);
    # the points outside the image get NaN, and for the nearest-neighbour interpolation, a point lying exactly halfway
    # between two voxels takes the voxel with the higher index (a point exactly on the upper border of the image is,
    # therefore, outside the image, like in the other interpolating functions)
    interpolate = ft._helper.getImgPointInterpolator(img, interpolator)
    values = [interpolate(point) for point in points]
    pointsInsideFlag = [value is not None for value in values]
    values = [np.nan if value is None else value for value in values]

    # calculate positions along the line
    lineLength = np.linalg.norm(pointB - pointA)
    match originStr:
        case "start":
            # positions calculated starting from pointA
            positions: NDArray = np.linalg.norm(np.array(points) - pointA, axis=1)
        case "center":
            # positions calculated with respect to the line centre
            lineDir = (pointB - pointA) / lineLength
            centerPoint = (pointA + pointB) / 2
            positions: NDArray = np.array([np.linalg.norm(np.array(point) - centerPoint) * np.sign(np.dot(np.array(point) - centerPoint, lineDir)) for point in points])
        case "image":
            # positions calculated with respect to the image 0 point
            positions: NDArray = np.linalg.norm(np.array(points), axis=1)
        case "point":
            # positions calculated with respect to the given point
            lineDir = (pointB - pointA) / lineLength
            positions: NDArray = np.array([np.linalg.norm(np.array(point) - originPoint) * np.sign(np.dot(np.array(point) - originPoint, lineDir)) for point in points])
        case _:
            error = ValueError(f"Origin parameter '{origin}' is not recognised. Available options are 'start', 'center', 'image' or a point-like object.")
            _logger.error(error)
            raise error

    if displayInfo:
        strLog = [f"Profile with spacing {spacing} calculated between points:",
                  f"Point A: {ft.ImgAnalyse.imgInfo._generateSpatialCentresString(tuple(pointA))}",
                  f"Point B: {ft.ImgAnalyse.imgInfo._generateSpatialCentresString(tuple(pointB))}",
                  f"Total profile length: {lineLength} mm",
                  f"Profile points: {len(points)}",
                  f"Profile points inside image: {np.sum(pointsInsideFlag)}"]
        _logger.info("\n".join(strLog))

    return tuple([float(position) for position in positions]), tuple(values)

from fredtools._typing import *
from fredtools import getLogger
_logger = getLogger(__name__)


def raiseLogged(error: Exception) -> NoReturn:
    """Log an error and raise it.

    The function logs the message of an error at the ERROR level and raises the error.
    It replaces the three lines: creating the error, logging it and raising it. The error
    is logged as coming from the function in which the error is detected, with the logger
    of the module of that function, exactly as if the error was logged in that function.
    When the error is detected in a private helper, it is logged as coming from the function
    which uses the helper, i.e. from the first calling function which is not private.
    A function is private when its name, or the name of its class, starts with an underscore
    (but not methods like __init__), or when it is defined inside another function
    (including lambda functions).

    Parameters
    ----------
    error : Exception
        The error to be logged and raised, e.g. ValueError("The value must be positive.").

    Raises
    ------
    Exception
        The given error, always.

    Examples
    --------
    >>> def getSquareRoot(value):
    ...     if value < 0:
    ...         fredtools._helper.raiseLogged(ValueError(f"The value must not be negative but {value} was given."))
    ...     return value**0.5
    >>> getSquareRoot(-1)
    ERROR   : fredtools.someModule.getSquareRoot: The value must not be negative but -1 was given.
    ValueError: The value must not be negative but -1 was given.
    """
    import inspect

    def isPrivate(frame) -> bool:
        namesPrivate = [name for name in frame.f_code.co_qualname.split(".") if name.startswith(("_", "<")) and not (name.startswith("__") and name.endswith("__"))]
        return len(namesPrivate) > 0

    # the calling function, or the first function not being private which called it, looking only at the functions of this package
    frameCaller = getattr(inspect.currentframe(), "f_back", None)
    frame, stacklevel = frameCaller, 2
    frameLog, stacklevelLog = frameCaller, 2
    while frame is not None and str(frame.f_globals.get("__name__", "")).split(".")[0] == __name__.split(".")[0]:
        if not isPrivate(frame):
            frameLog, stacklevelLog = frame, stacklevel
            break
        frame, stacklevel = frame.f_back, stacklevel + 1

    getLogger(str(frameLog.f_globals.get("__name__", __name__)) if frameLog is not None else __name__).error(error, stacklevel=stacklevelLog)
    raise error


def setSITKInterpolator(interpolation: Literal['linear', 'nearest', 'spline'] = "linear", splineOrder:  Annotated[int, Field(strict=True, ge=1, le=5)] = 3) -> int:
    """Set SimpleITK interpolator for interpolation method.

    The function is setting a specific interpolation method for
    SimpleITK image objects.

    Parameters
    ----------
    interpolation : {'linear', 'nearest', 'spline'}, optional
        Determine the interpolation method. (def. 'linear')
    splineOrder : int, optional
        Order of spline interpolation. Must be in range 1-5. (def. 3)

    Returns
    -------
    interpolator
        An object of a SimpleITK interpolator.

    Raises
    ------
    ValueError
        If the interpolation method cannot be recognised or the spline order is not in range 1-5.

    Notes
    -----
    The 'spline' interpolation is a B-spline interpolation (SimpleITK sitkBSpline1-5): the B-spline
    coefficients of the whole image are calculated first (with mirror boundary conditions), so that the
    interpolated values pass through the voxel values. Near sharp edges, the values can overshoot the
    range of the voxel values. For an integer pixel type, they are limited to the range of the type.
    For an image axis of exactly 2 voxels, the spline orders 4 and 5 are not exact.

    The interpolators sitkBSplineResamplerOrder1-5 must not be used here, because they take the image
    itself as the B-spline coefficients, which smooths the image instead of interpolating it.
    """
    import SimpleITK as sitk

    # set interpolation method
    interpolator = sitk.sitkLinear
    match interpolation.lower():
        case "linear":
            interpolator = sitk.sitkLinear
        case "nearest":
            interpolator = sitk.sitkNearestNeighbor
        case "spline":
            if splineOrder > 5 or splineOrder < 1:
                error = ValueError(f"Spline order must be in range 1-5.")
                _logger.error(error)
                raise error
            match splineOrder:
                case 1:
                    interpolator = sitk.sitkBSpline1
                case 2:
                    interpolator = sitk.sitkBSpline2
                case 3:
                    interpolator = sitk.sitkBSpline3
                case 4:
                    interpolator = sitk.sitkBSpline4
                case 5:
                    interpolator = sitk.sitkBSpline5
        case _:
            error = ValueError(f"Interpolation type '{interpolation}' cannot be recognised. Only 'linear', 'nearest' and 'spline' are supported.")
            _logger.error(error)
            raise error

    _logger.debug(f"Setting SimpleITK interpolation method to '{interpolation}'" + (f" with spline order {splineOrder}." if interpolation.lower() == "spline" else "."))
    return interpolator


def getHalfwayToHigherIndexTransform(img: SITKImage, interpolator: int, transform: SITKTransform | None = None, shiftVoxelFraction: float = 1e-9) -> SITKTransform:
    """Get a transform making the nearest-neighbour interpolation the same on every platform.

    With the nearest-neighbour interpolation, a sampling position lying exactly halfway between
    two voxels of `img` has two equally near voxels. Which of them SimpleITK takes is decided by
    the last bits of the floating-point rounding, so it can differ between platforms (e.g. Linux on
    x86_64 and macOS on Apple Silicon). The returned transform moves every sampling position by a
    tiny fraction of a voxel towards the higher indices of `img`, so that a position lying halfway
    always takes the voxel with the higher index. Other sampling positions are not affected.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image to be interpolated.
    interpolator : int
        SimpleITK interpolator, e.g. from `fredtools._helper.setSITKInterpolator`.
    transform : SimpleITK Transform, optional
        Transform from the output to the `img` physical space used for the resampling,
        e.g. the rotation of `getImgBEV`. (def. None, meaning the identity)
    shiftVoxelFraction : float, optional
        Shift of every sampling position towards the higher indices of `img`, as a fraction of
        the voxel size. It must be much larger than the floating-point rounding errors (about
        1e-14 mm) and much smaller than a voxel. (def. 1e-9)

    Returns
    -------
    SimpleITK Transform
        For the nearest-neighbour interpolation, `transform` followed by the shift; otherwise
        `transform` itself (the identity if `transform` is None). It is passed to `SimpleITK.Resample`.
    """
    import numpy as np
    import SimpleITK as sitk

    if transform is None:
        transform = sitk.Transform(img.GetDimension(), sitk.sitkIdentity)

    if interpolator != sitk.sitkNearestNeighbor:
        return transform

    # shift by shiftVoxelFraction of a voxel along every axis of img, expressed in the physical space
    direction = np.array(img.GetDirection()).reshape(img.GetDimension(), img.GetDimension())
    shift = direction @ (np.array(img.GetSpacing()) * shiftVoxelFraction)

    # a composite transform applies the transform added last first: 'transform', then the shift in the img space
    halfwayTransform = sitk.CompositeTransform(img.GetDimension())
    halfwayTransform.AddTransform(sitk.TranslationTransform(img.GetDimension(), shift.tolist()))
    halfwayTransform.AddTransform(transform)

    return halfwayTransform


def getImgPointInterpolator(img: SITKImage, interpolator: int, shiftVoxelFraction: float = 1e-9) -> Callable:
    """Get a function interpolating the image at single physical points.

    The returned function converts a physical point to the continuous index of `img` and interpolates
    the image there. For a point inside the image, it gives the same value as SimpleITK's
    `EvaluateAtPhysicalPoint`, and for a point outside the image, it returns None instead of raising
    an error. A point is inside the image when its continuous index is from -0.5 to N-0.5 along every
    axis of the image, where N is the number of voxels along the axis, therefore, the image can have
    any direction (flipped or rotated). The continuous index is calculated in floating-point arithmetic,
    therefore, a point lying exactly at the border of the image can be found outside the image,
    depending on the rounding.

    For the nearest-neighbour interpolation, the value of the nearest voxel is taken, and a position
    lying exactly halfway between two voxels takes the voxel with the higher index, the same on every
    platform (see `getHalfwayToHigherIndexTransform`). Therefore, a point at the lower border of the
    image is inside the image and a point at the upper border is outside.

    For the B-spline interpolators (SimpleITK sitkBSpline1-5), SimpleITK's `EvaluateAtPhysicalPoint`
    calculates the B-spline coefficients of the whole image for every point, and it does not support
    vector images. The returned function calculates the coefficients only once (for every component of
    a vector image) and interpolates them with the B-spline resampler of the same order, which gives the
    same values as `EvaluateAtPhysicalPoint` with the B-spline interpolator. The coefficients can be
    calculated only for 2D and 3D images.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image to be interpolated.
    interpolator : int
        SimpleITK interpolator, e.g. from `fredtools._helper.setSITKInterpolator`.
    shiftVoxelFraction : float, optional
        Shift of a position towards the higher indices of `img` for the nearest-neighbour interpolation,
        as a fraction of the voxel size, the same as in `getHalfwayToHigherIndexTransform`. (def. 1e-9)

    Returns
    -------
    callable
        A function taking a physical point and returning the interpolated value (a float for a scalar
        image or a tuple of floats for a vector image), or None for a point outside the image.
    """
    import numpy as np
    import SimpleITK as sitk

    splineOrders = {sitk.sitkBSpline1: 1, sitk.sitkBSpline2: 2, sitk.sitkBSpline3: 3, sitk.sitkBSpline4: 4, sitk.sitkBSpline5: 5}

    if interpolator in splineOrders:
        # B-spline coefficients of the image (of every component of a vector image), calculated in double precision
        splineOrder = splineOrders[interpolator]
        if img.GetNumberOfComponentsPerPixel() > 1:
            components = [sitk.VectorIndexSelectionCast(img, componentIdx, sitk.sitkFloat64) for componentIdx in range(img.GetNumberOfComponentsPerPixel())]
        else:
            components = [sitk.Cast(img, sitk.sitkFloat64)]
        imgsEval = [sitk.BSplineDecomposition(component, splineOrder=splineOrder) for component in components]

        # the B-spline resampler interpolates an image of B-spline coefficients
        interpolatorEval = getattr(sitk, f"sitkBSplineResamplerOrder{splineOrder}")
    else:
        imgsEval = [img]
        interpolatorEval = interpolator

    size = np.array(img.GetSize())

    def interpolate(point):
        index = np.array(img.TransformPhysicalPointToContinuousIndex([float(x) for x in point]))
        if interpolator == sitk.sitkNearestNeighbor:
            # index of the nearest voxel, where a position lying exactly halfway between two voxels takes the voxel with the higher index
            index = np.floor(index + 0.5 + shiftVoxelFraction)
            if not np.all((index >= 0) & (index <= size - 1)):
                return None
        elif not np.all((index >= -0.5) & (index <= size - 0.5)):
            return None
        values = [imgEval.EvaluateAtContinuousIndex(index.tolist(), interpolatorEval) for imgEval in imgsEval]
        return tuple(values) if len(values) > 1 else values[0]

    return interpolate


def getSITKPixelID(dtype: DTypeLike, vector: bool = False) -> int:
    """Get SimpleITK pixel ID for a data type.

    The function converts a data type, given in any form accepted
    by `numpy.dtype`, to a SimpleITK pixel ID of a scalar or vector image.

    Parameters
    ----------
    dtype : data-type
        The data type in any form accepted by `numpy.dtype`, e.g. 'float32',
        'f4', numpy.int16 or float. The supported types are (u)int8, (u)int16,
        (u)int32, (u)int64, float32 and float64. The type bool is converted to uint8,
        because SimpleITK does not have a boolean pixel type.
    vector : bool, optional
        If True, the pixel ID of a vector image is returned. (def. False)

    Returns
    -------
    int
        SimpleITK pixel ID, e.g. sitk.sitkFloat32 or sitk.sitkVectorFloat32.

    Raises
    ------
    TypeError
        If `dtype` is None, cannot be interpreted as a numpy data type
        or is not supported.
    """
    import numpy as np
    import SimpleITK as sitk

    # numpy interprets None as float64, which might be misleading
    if dtype is None:
        error = TypeError("The data type cannot be None.")
        _logger.error(error)
        raise error

    # SimpleITK images always use the native byte order, so e.g. '>f4' is converted to float32
    try:
        dtypeNP = np.dtype(dtype).newbyteorder("=")
    except TypeError:
        error = TypeError(f"The data type '{dtype}' cannot be interpreted as a numpy data type.")
        _logger.error(error)
        raise error

    # SimpleITK has no boolean pixel type, a boolean image is a uint8 image with 0/1 values
    if dtypeNP == np.bool_:
        dtypeNP = np.dtype(np.uint8)

    # mapping of numpy data types to SimpleITK pixel IDs of scalar and vector images
    pixelIDs = {
        np.dtype(np.uint8): (sitk.sitkUInt8, sitk.sitkVectorUInt8),
        np.dtype(np.uint16): (sitk.sitkUInt16, sitk.sitkVectorUInt16),
        np.dtype(np.uint32): (sitk.sitkUInt32, sitk.sitkVectorUInt32),
        np.dtype(np.uint64): (sitk.sitkUInt64, sitk.sitkVectorUInt64),
        np.dtype(np.int8): (sitk.sitkInt8, sitk.sitkVectorInt8),
        np.dtype(np.int16): (sitk.sitkInt16, sitk.sitkVectorInt16),
        np.dtype(np.int32): (sitk.sitkInt32, sitk.sitkVectorInt32),
        np.dtype(np.int64): (sitk.sitkInt64, sitk.sitkVectorInt64),
        np.dtype(np.float32): (sitk.sitkFloat32, sitk.sitkVectorFloat32),
        np.dtype(np.float64): (sitk.sitkFloat64, sitk.sitkVectorFloat64),
    }

    if dtypeNP not in pixelIDs:
        error = TypeError(f"The data type '{dtypeNP}' is not supported. Only {', '.join([str(dtypeSupported) for dtypeSupported in pixelIDs])} and bool are supported.")
        _logger.error(error)
        raise error

    pixelID = pixelIDs[dtypeNP][1 if vector else 0]

    _logger.debug(f"Data type '{dtypeNP}' converted to SimpleITK pixel type '{sitk.GetPixelIDValueAsString(pixelID)}'.")
    return pixelID


def get1DInterpolator(x: Iterable[Numeric], y: Iterable[Numeric], interpolation: Literal['linear', 'nearest', 'spline'] = "linear", splineOrder:  Annotated[int, Field(strict=True, ge=1, le=5)] = 3):
    """Get a 1D interpolator for data points.

    The function creates a one-dimensional interpolator for the data points
    given as `x` and `y` values, using the requested interpolation method.
    The 'linear' and 'spline' interpolations are implemented with
    scipy.interpolate.make_interp_spline, whereas the 'nearest' interpolation
    is implemented locally: the nearest neighbour is selected based on the
    half-way points between consecutive `x` values, and the indices are clipped
    at the edges so that positions outside the `x` range map to the first or
    last data point. Note that a spline of order 0 is not equivalent to the
    'nearest' interpolation but to the 'previous' interpolation type.

    Parameters
    ----------
    x : array_like
        `X` values of the data points.
    y : array_like
        `Y` values of the data points.
    interpolation : {'linear', 'nearest', 'spline'}, optional
        Determine the interpolation method. (def. 'linear')
    splineOrder : int, optional
        Order of spline interpolation. Must be in range 1-5. (def. 3)

    Returns
    -------
    callable
        A callable interpolator that takes the position (or positions) to
        interpolate at and returns the interpolated value (or values).

    Raises
    ------
    ValueError
        If the interpolation method cannot be recognised or the spline order is not in range 1-5.
    """
    from scipy.interpolate import make_interp_spline
    from functools import partial
    import numpy as np

    def _nearest1Dinterpolator(x, y, xNew):
        x = np.asarray(x)
        y = np.asarray(y)
        xHalfWayPoints = (x[:-1] + x[1:]) / 2.0   # halfway points
        idx = np.searchsorted(xHalfWayPoints, xNew, side='left')
        idx = np.clip(idx, 0, len(x) - 1)  # clip the indices so that they are within the range of x indices.

        return y[idx]

    def nearest1Dinterpolator(x, y):
        return partial(_nearest1Dinterpolator, x, y)

    match interpolation.lower():
        case "linear":
            interpolator = make_interp_spline(x, y, k=1)
        case "nearest":
            interpolator = nearest1Dinterpolator(x, y)
        case "spline":
            if splineOrder > 5 or splineOrder < 1:
                error = ValueError(f"Spline order must be in range 1-5.")
                _logger.error(error)
                raise error
            interpolator = make_interp_spline(x, y, k=splineOrder)
            match splineOrder:
                case 1:
                    _logger.info("The spline order 1 is equivalent to 'linear' interpolation type.")
        case _:
            error = ValueError(f"Interpolation type '{interpolation}' cannot be recognised. Only 'linear', 'nearest' and 'spline' are supported.")
            _logger.error(error)
            raise error

    # _logger.debug(f"Setting 1D interpolation method to '{interpolation}'" + (f" with spline order {splineOrder}." if interpolation.lower() == "spline" else "."))
    return interpolator


def copyImgMetaData(imgSrc: SITKImage, imgDes: SITKImage) -> SITKImage:
    """Copy meta data to the image source to the image destination.

    Raises
    ------
    TypeError
        If `imgSrc` or `imgDes` is not an instance of a SimpleITK image object.
    """
    import fredtools as ft

    ft._imgTypeChecker.isSITK(imgSrc, raiseError=True)
    ft._imgTypeChecker.isSITK(imgDes, raiseError=True)
    for key in imgSrc.GetMetaDataKeys():
        imgDes.SetMetaData(key, imgSrc.GetMetaData(key))

    return imgDes


def checkJupyterMode() -> bool:
    """Check if the FREDtools was loaded from jupyter"""
    from IPython.core.getipython import get_ipython
    try:
        ipython = get_ipython()
        if ipython and ipython.config["IPKernelApp"]:
            return True
    except:
        pass
    return False


def checkMatplotlibBackend() -> str:
    """Check the matplotlib backend"""
    import matplotlib

    if "inline" in matplotlib.get_backend():
        return "inline"
    elif "ipympl" in matplotlib.get_backend():
        return "ipympl"
    else:
        return "unknown"


def checkGPUcupy() -> bool:
    """Check if the GPU is available and cupy is working"""

    try:
        import cupy as cp
    except ModuleNotFoundError:
        _logger.debug('Cupy is not installed. Install cupy to use GPU acceleration.')
        return False

    try:
        if cp.cuda.is_available():
            cp.arange(1)
            _logger.debug('Cupy and GPU are available and working.')
            return True
        else:
            _logger.debug('GPU is not available.')
            return False
    except RuntimeError as e:
        _logger.debug("Cupy is available but not working properly. Try checking the CUDA version and install correct cupy version (see more at https://docs.cupy.dev/en/latest/install.html).")
        _logger.debug(e)
        return False

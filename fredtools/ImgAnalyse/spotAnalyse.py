from fredtools._typing import *
from fredtools import getLogger
_logger = getLogger(__name__)


def findSpots(img: SITKImage, DCO: Annotated[Numeric, Field(strict=True, ge=0, le=1)] = 0.1, margin: NonNegativeFloat | Iterable[NonNegativeFloat] = 3, displayInfo: bool = False) -> SITKImage:
    """Find spots in 2D SITK image.

    The function identifies spots in a 2D SimpleITK image by applying a dose cut-off (DCO) to define the spot
    region, followed by morphological operations to refine the regions. The identified spots are then
    labelled and returned as a labelled image. In detail, the image is first smoothed with a median filter
    of a fixed 5x5 voxel kernel and binarised at `DCO` times the image maximum. The binary regions are dilated
    by `margin` (converted from mm to voxels), labelled as fully connected components with holes filled,
    and components smaller than 20 voxels are dropped. The remaining labels are sorted by size (the largest
    component gets label 1), and finally each label region is replaced by its axis-aligned bounding box,
    so each spot is described by a rectangular label region. If the image has no positive values (its maximum
    is not positive), no spots can be identified: a warning is logged and an empty label image is returned.

    Parameters
    ----------
    img : SITKImage
        2D SITK image.
    DCO : Numeric, optional
        Dose cut-off to define spot region. (def. 0.1)
    margin : Numeric | Iterable[Numeric], optional
        Non-negative margin around spot region in mm, given as a single value for all
        directions or as an iterable with one value per image dimension. (def. 3)
    displayInfo : bool, optional
        Display information about found spots. (def. False)

    Returns
    -------
    SITKImage
        Labelled image of found spots, of '8-bit unsigned integer' type and in the frame of reference
        of `img`. The voxels outside the spots are 0, so the image is filled with zeros if no spot was found.

    Raises
    ------
    TypeError
        If `img` is not a 2D SimpleITK image.
        If `margin` is not a scalar or an iterable of scalars with one value per image dimension.
    ValueError
        If `DCO` is not a positive scalar between 0 and 1.
        If any value of `margin` is negative.
    """
    import fredtools as ft
    import SimpleITK as sitk
    import numpy as np

    ft.ImgAnalyse._imgTypeChecker.isSITK2D(img, raiseError=True)
    # check DCO parameter
    if not isinstance(DCO, Numeric) or DCO <= 0 or DCO >= 1:
        error = ValueError(f"The value of DCO {DCO} is not correct. It must be a positive scalar between 0 and 1.")
        _logger.error(error)
        raise error
    # check margin parameter (a non-negative scalar or an iterable of non-negative scalars, one per image dimension)
    if isinstance(margin, Numeric):
        marginValues = [margin] * img.GetDimension()
    elif isinstance(margin, Iterable) and not isinstance(margin, str):
        marginValues = list(margin)
    else:
        error = TypeError(f"The `margin` parameter must be a scalar or an iterable of scalars. The parameter {margin} was used.")
        _logger.error(error)
        raise error
    if len(marginValues) != img.GetDimension() or not all(isinstance(value, Numeric) for value in marginValues):
        error = TypeError(f"The `margin` parameter must be a scalar or an iterable of {img.GetDimension()} scalars. The parameter {margin} was used.")
        _logger.error(error)
        raise error
    if any(value < 0 for value in marginValues):
        error = ValueError(f"The `margin` parameter must be non-negative. The parameter {margin} was used.")
        _logger.error(error)
        raise error

    # no spots can be identified in an image without positive values (the threshold at DCO*maximum would accept all voxels or be ill-defined)
    maxValue = ft.getStatistics(img).GetMaximum()
    if maxValue <= 0:
        _logger.warning(f"The maximum value of the image is {maxValue:g}, which is not positive. No spots can be identified and an empty label image is returned.")
        imgLabel = sitk.Image(img.GetSize(), sitk.sitkUInt8)
        imgLabel.CopyInformation(img)
        numberOfSpots = 0
    else:
        imgROI = sitk.BinaryThreshold(sitk.Median(img, [5, 5]), lowerThreshold=maxValue * DCO, upperThreshold=maxValue * 1.1)
        marginVoxels = np.round(np.array(marginValues) / np.array(img.GetSpacing())).astype(int).tolist()
        imgROI = sitk.BinaryDilate(imgROI, marginVoxels)

        imgLabel = sitk.BinaryImageToLabelMap(imgROI, fullyConnected=True)
        imgLabel = sitk.Cast(imgLabel, sitk.sitkUInt8)
        imgLabel = sitk.BinaryFillhole(imgLabel, fullyConnected=True)
        imgLabel = sitk.RelabelComponent(imgLabel, minimumObjectSize=20, sortByObjectSize=True)

        # label irregular mask to box mask
        labelShapeStatistics = sitk.LabelShapeStatisticsImageFilter()
        labelShapeStatistics.Execute(imgLabel)
        for label in labelShapeStatistics.GetLabels():
            boundingBox = labelShapeStatistics.GetBoundingBox(label)
            imgLabel[boundingBox[0]:(boundingBox[0]+boundingBox[2]+1), boundingBox[1]:(boundingBox[1]+boundingBox[3]+1)] = label
        numberOfSpots = labelShapeStatistics.GetNumberOfLabels()

    if displayInfo:
        strLog = [f"Found {numberOfSpots} spots. Label image:"]
        _logger.info("\n\t".join(strLog) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgLabel))

    return imgLabel


def fitSpotProfile(pos: ArrayLike, vec: ArrayLike, cutLevel: NonNegativeFloat | None = None, fixAmplitude: bool = False, fixCentreToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> fitResult:
    """Fit a gaussian-like function to profile.

    The function fits a gaussian-like function defined by `method` to a profile
    defined as `pos` and `vec` parameters, where they are vectors of positions and values, respectively.
    The fit is performed with the `fit` function. For the "singleGauss" method, the fitted model
    is `modelGauss1D` without a background, i.e. with the offset fixed to zero.

    Parameters
    ----------
    pos : array_like 1xN
        An iterable with the positions of the values.
    vec : array_like 1xN
        An iterable with the values corresponding to `pos`.
    cutLevel : scalar or None, optional
        Fraction of the maximum value of `vec` for which the fit will be performed.
        Only the points with values greater than or equal to max(`vec`)*`cutLevel`
        are used in the fit. With 0, the points with negative values are not used.
        With None, all the points are used, including the negative ones. (def. None)
    fixAmplitude : bool, optional
        Fix the amplitude to the maximum value of `vec` and do not use it
        in the fitting. (def. False)
    fixCentreToZero : bool, optional
        Fix the centre to zero and do not use it in the fitting. (def. False)
    method : {"singleGauss"}, optional
        Method of the fitting. Only single gaussian fitting is implemented now. (def. "singleGauss")

    Returns
    -------
    fitResult
        An object of the `fitResult` class with the results of the fit. For the "singleGauss" method,
        the parameters are 'amplitude', 'center', 'sigma' and 'offset', which is fixed to zero.

    Raises
    ------
    TypeError
        If `pos` or `vec` is not iterable, is not a one-dimensional vector,
        or if `pos` and `vec` are not of the same length.
    ValueError
        If the `method` is not recognised, if too few points are to be used in the fit (at least 3 points
        and more points than the fitted parameters are needed), or if the maximum value of the points
        to be used is not positive.

    See Also
    --------
    fitSpotImg : fit a 2D gaussian-like function to a spot image.
    fit : fit a model function to data.
    fitResult : result of a fit.
    modelGauss1D : model of a one-dimensional Gaussian with a constant offset.
    guessGauss1D : guess the start values of the parameters of the one-dimensional Gaussian model.

    Notes
    -----
    The start values of the parameters are estimated with `guessGauss1D`. The amplitude is limited
    to non-negative values and the sigma to positive values.

    The fit result describes all the points of the profile: `data`, `bestFit` and `residual` are
    arrays of the length of `vec`, and `usedMask` tells which points were used in the fit, i.e. which
    were not below the cut level. The number of the used points is `nData`.

    A cut level selects the points by their own values. When the data are noisy, the points near
    the cut level whose noise is positive are preferred, and the fitted sigma becomes too large.
    The effect grows with the noise and with the cut level: for a noise of 2% of the amplitude,
    the fitted sigma is too large by less than 1% for `cutLevel` up to 0.5 and by a few percent
    for `cutLevel` of 0.8. With `cutLevel=None`, all the points are used and the effect does not occur.

    Examples
    --------
    Fit a Gaussian to the points of a profile with the values of at least 20% of the maximum
    and get the fitted parameters, the uncertainty of the fitted sigma and the full width
    at half maximum with its uncertainty.

    >>> result = fredtools.fitSpotProfile(pos, vec, cutLevel=0.2)
    >>> result.bestValues
    {'amplitude': 7.092330861945428, 'center': 1.5184938240621777, 'sigma': 2.499049220377759, 'offset': 0.0}
    >>> result.params["sigma"].stderr
    0.021387031047437343
    >>> result.derive(lambda sigma: fredtools.sigma2fwhm(sigma))
    (5.884811197664513, 0.050362609195072364)
    """
    import numpy as np
    import fredtools as ft

    # check if pos and vec are both iterable, are vectors and have the same length
    if not isinstance(pos, Iterable) or not isinstance(vec, Iterable):
        error = TypeError(f"The input `pos` and `vec` must be both iterable.")
        _logger.error(error)
        raise error
    if np.array(pos).ndim != 1 or np.array(vec).ndim != 1:
        error = TypeError(f"The input `pos` and `vec` must be both one-dimensional vectors.")
        _logger.error(error)
        raise error
    if len(list(pos)) != len(list(vec)):
        error = TypeError(f"The input `pos` and `vec` must be of the same length.")
        _logger.error(error)
        raise error

    # use only the points with values not below the cut level (None means all the points)
    dataRange = None if cutLevel is None else (np.nanmax(np.asarray(vec)) * cutLevel, None)

    match method.lower():
        case "singlegauss":
            # single gaussian fit to profile, without a background
            params = ft.guessGauss1D(vec, pos, dataRange=dataRange, offset=0)
            if fixAmplitude:
                params["amplitude"] = ft.fitParam(np.nanmax(np.asarray(vec)), vary=False)
            if fixCentreToZero:
                params["center"] = ft.fitParam(0, vary=False)
            _logger.debug(f"Initial parameters: {params}")

            return ft.fit(ft.modelGauss1D, vec, pos, params=params, dataRange=dataRange)
        case _:
            error = ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment.")
            _logger.error(error)
            raise error


def fitSpotImg(img: SITKImage, cutLevel: NonNegativeFloat | None = None, fixAmplitude: bool = False, fixCentreToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> fitResult:
    """Fit a 2D gaussian-like function to spot image.

    The function fits a 2D gaussian-like function defined by `method` to a spot image
    defined as `img` parameter, which is a 2D SimpleITK image. The fit is performed with
    the `fit` function at the physical positions of the voxel centres. For the "singleGauss"
    method, the fitted model is `modelGauss2D` without a background, i.e. with the offset
    fixed to zero.

    Parameters
    ----------
    img : SITKImage
        2D SimpleITK image of the spot.
    cutLevel : scalar or None, optional
        Fraction of the maximum value of `img` for which the fit will be performed.
        Only the voxels with values greater than or equal to max(`img`)*`cutLevel`
        are used in the fit. With 0, the voxels with negative values are not used.
        With None, all the voxels are used, including the negative ones. (def. None)
    fixAmplitude : bool, optional
        Fix the amplitude to the maximum value of `img` and do not use it
        in the fitting. (def. False)
    fixCentreToZero : bool, optional
        Fix the centre to zero and do not use it in the fitting. (def. False)
    method : {"singleGauss"}, optional
        Method of the fitting. Only single gaussian fitting is implemented now. (def. "singleGauss")

    Returns
    -------
    fitResult
        An object of the `fitResult` class with the results of the fit. For the "singleGauss" method,
        the parameters are 'amplitude', 'centerX', 'centerY', 'sigmaX', 'sigmaY', 'rotation' (in degrees)
        and 'offset', which is fixed to zero.

    Raises
    ------
    TypeError
        If `img` is not a 2D SimpleITK image of a scalar pixel type.
    ValueError
        If the `method` is not recognised, if too few voxels are to be used in the fit (at least 6 voxels
        and more voxels than the fitted parameters are needed), or if the maximum value of the voxels
        to be used is not positive.

    See Also
    --------
    fitSpotProfile : fit a gaussian-like function to a profile.
    findSpots : find spots in a 2D image.
    fit : fit a model function to data.
    fitResult : result of a fit.
    modelGauss2D : model of a two-dimensional rotated Gaussian with a constant offset.
    guessGauss2D : guess the start values of the parameters of the two-dimensional Gaussian model.

    Notes
    -----
    The start values of the parameters are estimated with `guessGauss2D`. The amplitude is limited
    to non-negative values and the sigmas to positive values. The fit starts with the rotation in the range
    from -45 to 45 degrees, i.e. with `sigmaX` as the width along the axis of the spot which is closer
    to the X axis, and the fitted rotation is not limited. The same spot is described by the rotation changed
    by 180 degrees, and by the rotation changed by 90 degrees with `sigmaX` and `sigmaY` swapped (see `modelGauss2D`).
    For a round spot (`sigmaX` equal to `sigmaY`), the rotation cannot be determined: its fitted value
    is arbitrary and its uncertainty is large, and the other parameters are not affected.

    The fit result describes all the voxels of the image: `data`, `bestFit`, `residual` and `usedMask`
    are images with the frame of reference of `img`, and `usedMask` tells which voxels were used in the fit,
    i.e. which were not below the cut level. The number of the used voxels is `nData`.

    A cut level selects the voxels by their own values. When the image is noisy, the voxels near
    the cut level whose noise is positive are preferred, and the fitted sigmas become too large.
    The effect grows with the noise and with the cut level: for a noise of 2% of the amplitude,
    the fitted sigmas are too large by less than 1% for `cutLevel` up to 0.5 and by a few percent
    for `cutLevel` of 0.8. With `cutLevel=None`, all the voxels are used and the effect does not occur.

    Examples
    --------
    Fit a Gaussian to the voxels of a spot image with the values of at least 10% of the maximum
    and get the fitted parameters and the uncertainty of the fitted `sigmaX`.

    >>> result = fredtools.fitSpotImg(img, cutLevel=0.1)
    >>> result.bestValues
    {'amplitude': 9.967678658241248, 'centerX': 1.9929492906918742, 'centerY': -2.992105775410638,
     'sigmaX': 3.012686292869613, 'sigmaY': 5.03013765044176, 'rotation': 29.72428292358477, 'offset': 0.0}
    >>> result.params["sigmaX"].stderr
    0.0070061660384697

    Get the fitted spot as an image and display the summary of the fit.

    >>> imgFit = result.bestFit
    >>> print(result.report())
    """
    import fredtools as ft

    ft.ImgAnalyse._imgTypeChecker.isSITK2D(img, raiseError=True)

    # use only the voxels with values not below the cut level (None means all the voxels)
    dataRange = None if cutLevel is None else (ft.getStatistics(img).GetMaximum() * cutLevel, None)

    match method.lower():
        case "singlegauss":
            # single 2D gaussian fit to image, without a background
            params = ft.guessGauss2D(img, dataRange=dataRange, offset=0)
            if fixAmplitude:
                params["amplitude"] = ft.fitParam(ft.getStatistics(img).GetMaximum(), vary=False)
            if fixCentreToZero:
                params["centerX"] = ft.fitParam(0, vary=False)
                params["centerY"] = ft.fitParam(0, vary=False)
            _logger.debug(f"Initial parameters: {params}")

            return ft.fit(ft.modelGauss2D, img, params=params, dataRange=dataRange)
        case _:
            error = ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment.")
            _logger.error(error)
            raise error


def _sigmaSquaredModel(pos: NDArray, a: Numeric, b: Numeric, c: Numeric) -> NDArray:
    import numpy as np
    return a + b * pos + c * pos**2


def fitSigmaSquaredModel(pos: Iterable[Numeric], beamSize: Iterable[Numeric]) -> fitResult:
    """Fit sigma squared model to beam size data.

    The function fits the sigma squared model to the beam size data provided.
    The model is defined as: σ²(z) = a + b*z + c*z², where σ is the beam size
    at position z, and a, b, c are the parameters to be fitted. Note that the
    fit is performed on the squared beam size, i.e. ``beamSize**2``.
    The fit is performed with the `fit` function.

    Parameters
    ----------
    pos : Iterable[Numeric]
        Positions where the beam sizes were measured.
    beamSize : Iterable[Numeric]
        Measured beam sizes at the corresponding positions.

    Returns
    -------
    fitResult
        An object of the `fitResult` class with the results of the fit. The parameters are 'a', 'b' and 'c',
        and the parameter 'c' is limited to non-negative values. The `data` and `bestFit` of the result
        are the squared beam sizes.

    Raises
    ------
    TypeError
        If `pos` or `beamSize` is not iterable, is not a one-dimensional vector,
        or if `pos` and `beamSize` are not of the same length.
    ValueError
        If fewer than 4 points are given, because the fit needs more points than the fitted parameters.

    See Also
    --------
    fit : fit a model function to data.
    fitResult : result of a fit.

    Examples
    --------
    Fit the model to the beam sizes measured at several positions and calculate the fitted
    beam size at a given position.

    >>> result = fredtools.fitSigmaSquaredModel(pos, beamSize)
    >>> result.bestValues
    {'a': 9.10313763996811, 'b': 0.004040803834976309, 'c': 0.0001968416450660723}
    >>> float(numpy.sqrt(result.eval(50.0)))
    3.13006101288491
    """
    import numpy as np
    import fredtools as ft

    # check if pos and beamSize are both iterable, are vectors and have the same length
    if not isinstance(pos, Iterable) or not isinstance(beamSize, Iterable):
        error = TypeError(f"The input `pos` and `beamSize` must be both iterable.")
        _logger.error(error)
        raise error
    if np.array(pos).ndim != 1 or np.array(beamSize).ndim != 1:
        error = TypeError(f"The input `pos` and `beamSize` must be both one-dimensional vectors.")
        _logger.error(error)
        raise error
    if len(list(pos)) != len(list(beamSize)):
        error = TypeError(f"The input `pos` and `beamSize` must be of the same length.")
        _logger.error(error)
        raise error

    return ft.fit(_sigmaSquaredModel, np.array(beamSize)**2, np.array(pos), params={"a": 1.0, "b": 1.0, "c": ft.fitParam(1.0, min=0.0)})

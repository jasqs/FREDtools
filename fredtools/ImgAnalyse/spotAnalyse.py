from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def findSpots(img: SITKImage, DCO: Annotated[Numeric, Field(strict=True, ge=0, le=1)] = 0.1, margin: NonNegativeFloat | Iterable[NonNegativeFloat] = 3, displayInfo: bool = False) -> SITKImage:
    """Find spots in 2D SITK image.

    The function finds the spots in a 2D SimpleITK image and returns a label image, in which each spot
    is a rectangular label region. The function does not filter the image. It does these steps:

    1. The image is binarised. A voxel is in a region when its value is not below the threshold.
       The threshold is `DCO` times the maximum of `img`.
    2. The voxels that touch each other, also by a corner, make one region. The regions smaller
       than 20 voxels are removed.
    3. The regions are dilated by `margin`, which is converted from mm to voxels, and the holes
       in the regions are filled. The regions that touch each other after the dilation make one region.
    4. The regions are labelled and sorted by size. The largest region gets label 1.
    5. Each region is replaced by its bounding box, which is a rectangle along the axes of the image.

    If the maximum of the image is not positive, no spots can be found. Then a warning is logged
    and an empty label image is returned.

    Parameters
    ----------
    img : SITKImage
        2D SITK image.
    DCO : Numeric, optional
        Dose cut-off to define spot region, as a fraction of the maximum of `img`. (def. 0.1)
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

    See Also
    --------
    fitSpotImg : fit a 2D gaussian-like function to a spot image.
    cropImgToMask : crop image to mask boundary.

    Notes
    -----
    The function does not filter the image. The threshold is calculated from the maximum of the image
    that is given, and it is applied to the same image. Thus one voxel with a very high value increases
    the threshold for all the spots. Filter a noisy image (e.g. a scan of a film) before the search
    and give the filtered copy to the function. The label image has the frame of reference of the image
    that is given. Thus the labels can be used with the image that was not filtered.

    The rule of 20 voxels is applied to the regions before the dilation by `margin`. A spot is found
    only when it has at least 20 connected voxels with values not below the threshold. One voxel or
    a small group of voxels with high values does not become a spot.

    The label image is of the '8-bit unsigned integer' type, which holds the labels from 1 to 255.
    Thus the function can label 255 spots at most. If the image has more spots, the labels are not
    correct: some spots get no label and other spots share one label. No error or warning is given.

    Examples
    --------
    Find the spots in a noisy image, e.g. a scan of a film. Filter a copy of the image with a median
    filter and find the spots in the copy. Here the radius of the filter is 1 mm. The filter takes
    the radius in voxels, and its window has 2*radius+1 voxels in each direction.

    >>> radius = [round(1.0 / spacing) for spacing in img.GetSpacing()]
    >>> imgSearch = SimpleITK.Median(img, radius)
    >>> imgLabel = fredtools.findSpots(imgSearch, DCO=0.1, margin=5)

    Use the labels with the image that was not filtered. Crop this image to the largest spot
    and fit the spot.

    >>> imgSpot = fredtools.cropImgToMask(img, imgLabel == 1)
    >>> result = fredtools.fitSpotImg(imgSpot, cutLevel=0.1)
    """
    import fredtools as ft
    import SimpleITK as sitk
    import numpy as np

    ft.ImgAnalyse._imgTypeChecker.isSITK2D(img, raiseError=True)
    # check DCO parameter
    if not isinstance(DCO, Numeric) or DCO <= 0 or DCO >= 1:
        raiseLogged(ValueError(f"The value of DCO {DCO} is not correct. It must be a positive scalar between 0 and 1."))
    # check margin parameter (a non-negative scalar or an iterable of non-negative scalars, one per image dimension)
    if isinstance(margin, Numeric):
        marginValues = [margin] * img.GetDimension()
    elif isinstance(margin, Iterable) and not isinstance(margin, str):
        marginValues = list(margin)
    else:
        raiseLogged(TypeError(f"The `margin` parameter must be a scalar or an iterable of scalars. The parameter {margin} was used."))
    if len(marginValues) != img.GetDimension() or not all(isinstance(value, Numeric) for value in marginValues):
        raiseLogged(TypeError(f"The `margin` parameter must be a scalar or an iterable of {img.GetDimension()} scalars. The parameter {margin} was used."))
    if any(value < 0 for value in marginValues):
        raiseLogged(ValueError(f"The `margin` parameter must be non-negative. The parameter {margin} was used."))

    # no spots can be identified in an image without positive values (the threshold at DCO*maximum would accept all voxels or be ill-defined)
    maxValue = ft.getStatistics(img).GetMaximum()
    if maxValue <= 0:
        _logger.warning(f"The maximum value of the image is {maxValue:g}, which is not positive. No spots can be identified and an empty label image is returned.")
        imgLabel = sitk.Image(img.GetSize(), sitk.sitkUInt8)
        imgLabel.CopyInformation(img)
        numberOfSpots = 0
    else:
        # the regions are fully connected, i.e. the voxels that touch each other also by a corner make one region
        connectedComponent = sitk.ConnectedComponentImageFilter()
        connectedComponent.SetFullyConnected(True)

        # threshold the image as it is (no filtering) at DCO times its maximum
        imgROI = sitk.BinaryThreshold(img, lowerThreshold=maxValue * DCO, upperThreshold=maxValue)
        # remove the regions smaller than 20 voxels before the dilation, so that single voxels with high values do not become spots
        imgROI = sitk.RelabelComponent(connectedComponent.Execute(imgROI), minimumObjectSize=20) > 0
        # dilate the regions by the margin
        marginVoxels = np.round(np.array(marginValues) / np.array(img.GetSpacing())).astype(int).tolist()
        imgROI = sitk.BinaryDilate(imgROI, marginVoxels)
        # fill the holes of all the regions (a hole is the background connected by the voxel faces, because the regions are fully connected)
        imgROI = sitk.BinaryFillhole(imgROI, fullyConnected=False)
        # label the regions sorted by size (the largest region gets label 1)
        imgLabel = sitk.RelabelComponent(connectedComponent.Execute(imgROI), sortByObjectSize=True)
        imgLabel = sitk.Cast(imgLabel, sitk.sitkUInt8)

        # label irregular mask to box mask (the bounding box is given as the first index and the size in each direction)
        labelShapeStatistics = sitk.LabelShapeStatisticsImageFilter()
        labelShapeStatistics.Execute(imgLabel)
        for label in labelShapeStatistics.GetLabels():
            boundingBox = labelShapeStatistics.GetBoundingBox(label)
            imgLabel[boundingBox[0]:(boundingBox[0]+boundingBox[2]), boundingBox[1]:(boundingBox[1]+boundingBox[3])] = label
        numberOfSpots = labelShapeStatistics.GetNumberOfLabels()

    if displayInfo:
        strLog = [f"Found {numberOfSpots} spots. Label image:"]
        _logger.info("\n\t".join(strLog) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgLabel))

    return imgLabel


def fitSpotProfile(pos: ArrayLike, vec: ArrayLike, cutLevel: NonNegativeFloat | None = None, fixAmplitude: bool = False, fixCenterToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> fitResult:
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
    fixCenterToZero : bool, optional
        Fix the center to zero and do not use it in the fitting. (def. False)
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
        raiseLogged(TypeError(f"The input `pos` and `vec` must be both iterable."))
    if np.array(pos).ndim != 1 or np.array(vec).ndim != 1:
        raiseLogged(TypeError(f"The input `pos` and `vec` must be both one-dimensional vectors."))
    if len(list(pos)) != len(list(vec)):
        raiseLogged(TypeError(f"The input `pos` and `vec` must be of the same length."))

    # use only the points with values not below the cut level (None means all the points)
    dataRange = None if cutLevel is None else (np.nanmax(np.asarray(vec)) * cutLevel, None)

    match method.lower():
        case "singlegauss":
            # single gaussian fit to profile, without a background
            params = ft.guessGauss1D(vec, pos, dataRange=dataRange, offset=0)
            if fixAmplitude:
                params["amplitude"] = ft.fitParam(np.nanmax(np.asarray(vec)), vary=False)
            if fixCenterToZero:
                params["center"] = ft.fitParam(0, vary=False)
            _logger.debug(f"Initial parameters: {params}")

            return ft.fit(ft.modelGauss1D, vec, pos, params=params, dataRange=dataRange)
        case _:
            raiseLogged(ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment."))


def fitSpotImg(img: SITKImage, cutLevel: NonNegativeFloat | None = None, fixAmplitude: bool = False, fixCenterToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> fitResult:
    """Fit a 2D gaussian-like function to spot image.

    The function fits a 2D gaussian-like function defined by `method` to a spot image
    defined as `img` parameter, which is a 2D SimpleITK image. The fit is performed with
    the `fit` function at the physical positions of the voxel centers. For the "singleGauss"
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
    fixCenterToZero : bool, optional
        Fix the center to zero and do not use it in the fitting. (def. False)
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
            if fixCenterToZero:
                params["centerX"] = ft.fitParam(0, vary=False)
                params["centerY"] = ft.fitParam(0, vary=False)
            _logger.debug(f"Initial parameters: {params}")

            return ft.fit(ft.modelGauss2D, img, params=params, dataRange=dataRange)
        case _:
            raiseLogged(ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment."))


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
        raiseLogged(TypeError(f"The input `pos` and `beamSize` must be both iterable."))
    if np.array(pos).ndim != 1 or np.array(beamSize).ndim != 1:
        raiseLogged(TypeError(f"The input `pos` and `beamSize` must be both one-dimensional vectors."))
    if len(list(pos)) != len(list(beamSize)):
        raiseLogged(TypeError(f"The input `pos` and `beamSize` must be of the same length."))

    return ft.fit(_sigmaSquaredModel, np.array(beamSize)**2, np.array(pos), params={"a": 1.0, "b": 1.0, "c": ft.fitParam(1.0, min=0.0)})

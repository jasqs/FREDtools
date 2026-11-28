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


def _single1DGaussModel(pos: ArrayLike, amplitude: Numeric, centre: Numeric, sigma: Numeric) -> NDArray:
    import numpy as np
    pos = np.array(pos)
    return amplitude * np.exp(-((pos - centre) ** 2) / (2 * sigma ** 2))


def fitSpotProfile(pos: ArrayLike, vec: ArrayLike, cutLevel: NonNegativeFloat | None = 0, fixAmplitude: bool = False, fixCentreToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> LMFitModelResult:
    """Fit a gaussian-like function to profile.

    The function fits a gaussian-like function defined by `method` to a profile
    defined as `pos` and `vec` parameters, where they are vectors of positions and values, respectively.

    Parameters
    ----------
    pos : array_like 1xN
        An iterable with the positions of the values.
    vec : array_like 1xN
        An iterable with the values corresponding to `pos`.
    cutLevel : scalar or None, optional
        Fraction of the maximum value of `vec` for which the fit will be performed.
        Only the points with values greater than or equal to max(`vec`)*`cutLevel`
        are kept for the fit. With 0, the points with negative values are not used.
        With None, all the points are used, including the negative ones. (def. 0)
    fixAmplitude : bool, optional
        Fix the amplitude to the maximum value of `vec` and do not use it
        in the fitting. (def. False)
    fixCentreToZero : bool, optional
        Fix the centre to zero and do not use it in the fitting. (def. False)
    method : {"singleGauss"}, optional
        Method of the fitting. Only single gaussian fitting is implemented now. (def. "singleGauss")

    Returns
    -------
    lmfit.model.ModelResult
        An instance of lmfit.model.ModelResult class.

    Raises
    ------
    TypeError
        If `pos` or `vec` is not iterable, is not a one-dimensional vector,
        or if `pos` and `vec` are not of the same length.
    ValueError
        If the `method` is not recognised.
    """
    from lmfit import Model
    import numpy as np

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

    prof = [np.array(pos), np.array(vec)]

    # cut data above cutLevel (None means no cut)
    if cutLevel is not None:
        cutConst = np.where(prof[1] >= (np.max(prof[1]) * cutLevel))
        prof[0] = prof[0][cutConst]
        prof[1] = prof[1][cutConst]

    match method.lower():
        case "singlegauss":
            # single gaussian fit to profile
            # calculate initial params
            initAmplitude = np.max(prof[1])
            initCentre = np.mean(prof[0][np.where(prof[1] == initAmplitude)])
            initSigma = np.ptp(prof[0][np.where(prof[1] >= (initAmplitude / 2))[0]] / 2.355)

            if fixCentreToZero:
                initCentre = 0

            gmodel = Model(_single1DGaussModel)
            gmodel.set_param_hint("amplitude", vary=not fixAmplitude)
            gmodel.set_param_hint("centre", vary=not fixCentreToZero)
            result = gmodel.fit(data=prof[1], pos=prof[0], amplitude=initAmplitude, centre=initCentre, sigma=initSigma)
            return result
        case _:
            error = ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment.")
            _logger.error(error)
            raise error


def _single2DGaussModel(x: NDArray, y: NDArray, amplitude: Numeric, centerX: Numeric, centerY: Numeric, sigmaX: Numeric, sigmaY: Numeric, rotation: Numeric) -> NDArray:
    import numpy as np
    rotationRad = np.deg2rad(rotation)
    # rotationRad = ft.wrapAngle(rotationRad)
    gauss2D = amplitude * np.exp(-((x - centerX)*np.cos(rotationRad) + (y - centerY)*np.sin(rotationRad))**2/(2*sigmaX**2)
                                 - ((x - centerX)*np.sin(rotationRad) - (y - centerY)*np.cos(rotationRad))**2/(2*sigmaY**2))
    return gauss2D


def fitSpotImg(img: SITKImage, cutLevel: NonNegativeFloat | None = 0, fixAmplitude: bool = False, fixCentreToZero: bool = False, method: Literal["singleGauss"] = "singleGauss") -> LMFitModelResult:
    """Fit a 2D gaussian-like function to spot image.

    The function fits a 2D gaussian-like function defined by `method` to a spot image
    defined as `img` parameter, which is a 2D SimpleITK image.

    Parameters
    ----------
    img : SITKImage
        2D SimpleITK image of the spot.
    cutLevel : scalar or None, optional
        Fraction of the maximum value of `img` for which the fit will be performed.
        Only the voxels with values greater than or equal to max(`img`)*`cutLevel`
        are kept for the fit (the others are set to zero). With 0, the voxels with
        negative values are set to zero. With None, all the voxels are used unchanged,
        including the negative ones. (def. 0)
    fixAmplitude : bool, optional
        Fix the amplitude to the maximum value of `img` and do not use it
        in the fitting. (def. False)
    fixCentreToZero : bool, optional
        Fix the centre to zero and do not use it in the fitting. (def. False)
    method : {"singleGauss"}, optional
        Method of the fitting. Only single gaussian fitting is implemented now. (def. "singleGauss")

    Returns
    -------
    lmfit.model.ModelResult
        An instance of lmfit.model.ModelResult class.

    Raises
    ------
    TypeError
        If `img` is not a 2D SimpleITK image.
    ValueError
        If the `method` is not recognised.
    """
    from lmfit import Model
    import numpy as np
    import SimpleITK as sitk
    import fredtools as ft
    from scipy.spatial.transform import Rotation

    ft.ImgAnalyse._imgTypeChecker.isSITK2D(img, raiseError=True)

    # cut data above cutLevel (None means no cut)
    if cutLevel is None:
        imgTh = img
    else:
        imgTh = sitk.Threshold(img, lower=ft.getStatistics(img).GetMaximum()*cutLevel, upper=ft.getStatistics(img).GetMaximum()*1.1, outsideValue=0)

    match method.lower():
        case "singlegauss":
            # single gaussian fit to profile
            # calculate initial params
            initAmplitude = ft.getStatistics(imgTh).GetMaximum()
            labelShapeStatistics = sitk.LabelShapeStatisticsImageFilter()
            labelShapeStatistics.ComputeOrientedBoundingBoxOn()
            labelShapeStatistics.Execute(sitk.BinaryThreshold(imgTh, lowerThreshold=ft.getStatistics(imgTh).GetMaximum()*0.5, upperThreshold=ft.getStatistics(imgTh).GetMaximum()))
            rotationMatrix = np.identity(3)
            rotationMatrix[1:3, 1:3] = np.reshape(labelShapeStatistics.GetOrientedBoundingBoxDirection(1), [2, 2])
            initRotation = Rotation.from_matrix(rotationMatrix)
            initRotation = ft.wrapAngle(initRotation.as_euler("xyz")[0])
            initRotation = np.rad2deg(initRotation % np.pi)
            initSigma = ft.fwhm2sigma(labelShapeStatistics.GetOrientedBoundingBoxSize(1)[::-1])
            initCenter = ft.getMassCenter(imgTh)
            _logger.debug(f"Initial parameters: Amplitude={initAmplitude:.5f}, Centre={initCenter}, Sigma={initSigma}, Rotation={initRotation:.5f}°")

            gmodel = Model(_single2DGaussModel, independent_vars=['x', 'y'])
            params = gmodel.make_params()
            if fixAmplitude:
                params.add("amplitude", value=initAmplitude, vary=False)
            else:
                params.add("amplitude", value=initAmplitude, min=0)

            if fixCentreToZero:
                params.add("centerX", value=0, vary=False)
                params.add("centerY", value=0, vary=False)
            else:
                params.add("centerX", value=initCenter[0])
                params.add("centerY", value=initCenter[1])

            params.add("sigmaX", value=initSigma[0], min=1E-6)
            params.add("sigmaY", value=initSigma[1], min=1E-6)
            params.add("rotation", value=initRotation)  # initial rotation wrapped to [0, 180) degrees; the fitted value is unconstrained

            # copies and not views of the images, because the fit result keeps the arrays after the images are deleted
            arr = sitk.GetArrayFromImage(imgTh)
            PhysicalPointImageSource = sitk.PhysicalPointImageSource()
            PhysicalPointImageSource.SetReferenceImage(imgTh)
            imgPhysPos = PhysicalPointImageSource.Execute()
            arrPhysPos = sitk.GetArrayFromImage(imgPhysPos)

            result = gmodel.fit(data=arr, x=arrPhysPos[:, :, 0], y=arrPhysPos[:, :, 1], params=params)
            return result

        case _:
            error = ValueError(f"The method '{method}' can not be recognised. Only 'singleGauss' is available at the moment.")
            _logger.error(error)
            raise error


def _sigmaSquaredModel(pos: NDArray, a: Numeric, b: Numeric, c: Numeric) -> NDArray:
    import numpy as np
    return a + b * pos + c * pos**2


def fitSigmaSquaredModel(pos: Iterable[Numeric], beamSize: Iterable[Numeric]) -> LMFitModelResult:
    """Fit sigma squared model to beam size data.

    The function fits the sigma squared model to the beam size data provided.
    The model is defined as: σ²(z) = a + b*z + c*z², where σ is the beam size
    at position z, and a, b, c are the parameters to be fitted. Note that the
    fit is performed on the squared beam size, i.e. ``beamSize**2``.

    Parameters
    ----------
    pos : Iterable[Numeric]
        Positions where the beam sizes were measured.
    beamSize : Iterable[Numeric]
        Measured beam sizes at the corresponding positions.

    Returns
    -------
    lmfit.model.ModelResult
        An instance of lmfit.model.ModelResult class.
    """
    from lmfit import Model
    import numpy as np

    gmodel = Model(_sigmaSquaredModel, independent_vars=['pos'])
    params = gmodel.make_params()
    params.add("a", value=1.0)
    params.add("b", value=1.0)
    params.add("c", value=1.0, min=0.0)

    result = gmodel.fit(data=np.array(beamSize)**2, pos=np.array(pos), params=params)
    return result

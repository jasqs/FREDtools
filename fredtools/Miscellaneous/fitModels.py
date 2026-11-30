from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


def modelGauss1D(x: ArrayLike, amplitude: Numeric, center: Numeric, sigma: Numeric, offset: Numeric = 0) -> NDArray:
    """Model of a one-dimensional Gaussian with a constant offset.

    The function calculates a Gaussian on a constant background, defined as:
    amplitude * exp(-(x - center)^2 / (2 * sigma^2)) + offset. It can be used as
    a model function in `fit`, with the start values of the parameters guessed
    with `guessGauss1D`.

    Parameters
    ----------
    x : array_like
        Positions at which the model is calculated.
    amplitude : scalar
        Height of the Gaussian above the offset.
    center : scalar
        Position of the maximum of the Gaussian.
    sigma : scalar
        Width of the Gaussian given as one standard deviation.
    offset : scalar, optional
        Constant value added to the Gaussian (background). (def. 0)

    Returns
    -------
    numpy.array
        Values of the model at the positions `x`, of the shape of `x`.

    See Also
    --------
    guessGauss1D : guess the start values of the parameters of the one-dimensional Gaussian model.
    modelGauss2D : model of a two-dimensional rotated Gaussian with a constant offset.
    fit : fit a model function to data.

    Examples
    --------
    Fit the model to a profile given as arrays of positions and values, with the start values
    guessed from the data and with the offset fitted together with the other parameters.

    >>> params = fredtools.guessGauss1D(vec, pos)
    >>> result = fredtools.fit(fredtools.modelGauss1D, vec, pos, params=params)

    Fit the model without the background, i.e. with the offset fixed to zero.

    >>> params = fredtools.guessGauss1D(vec, pos, offset=0)
    >>> result = fredtools.fit(fredtools.modelGauss1D, vec, pos, params=params)
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    return amplitude * np.exp(-(x - center)**2 / (2 * sigma**2)) + offset


def modelGauss2D(x: ArrayLike, y: ArrayLike, amplitude: Numeric, centerX: Numeric, centerY: Numeric, sigmaX: Numeric, sigmaY: Numeric, rotation: Numeric = 0, offset: Numeric = 0) -> NDArray:
    """Model of a two-dimensional rotated Gaussian with a constant offset.

    The function calculates a two-dimensional Gaussian of different widths along
    its two axes, rotated by any angle, on a constant background. It is defined as:
    amplitude * exp(-u^2 / (2 * sigmaX^2) - v^2 / (2 * sigmaY^2)) + offset, where
    u = (x - centerX) * cos(rotation) + (y - centerY) * sin(rotation) and
    v = (x - centerX) * sin(rotation) - (y - centerY) * cos(rotation) are the positions
    along the two axes of the Gaussian. It can be used as a model function in `fit`,
    with the start values of the parameters guessed with `guessGauss2D`.

    Parameters
    ----------
    x : array_like
        X positions at which the model is calculated.
    y : array_like
        Y positions at which the model is calculated, of the shape of `x`
        or of a shape that can be broadcast with it.
    amplitude : scalar
        Height of the Gaussian above the offset.
    centerX : scalar
        X position of the maximum of the Gaussian.
    centerY : scalar
        Y position of the maximum of the Gaussian.
    sigmaX : scalar
        Width of the Gaussian, given as one standard deviation, along its first axis,
        which is the X axis rotated by `rotation`.
    sigmaY : scalar
        Width of the Gaussian, given as one standard deviation, along its second axis,
        which is perpendicular to the first one.
    rotation : scalar, optional
        Angle in degrees between the X axis and the first axis of the Gaussian,
        counted from the X axis towards the Y axis. (def. 0)
    offset : scalar, optional
        Constant value added to the Gaussian (background). (def. 0)

    Returns
    -------
    numpy.array
        Values of the model at the given positions, of the (broadcast) shape of `x` and `y`.

    See Also
    --------
    guessGauss2D : guess the start values of the parameters of the two-dimensional Gaussian model.
    modelGauss1D : model of a one-dimensional Gaussian with a constant offset.
    fit : fit a model function to data.

    Notes
    -----
    The same Gaussian is described by more than one set of the parameters: the rotation
    changed by 180 degrees gives the same shape, and so does the rotation changed by 90 degrees
    with `sigmaX` and `sigmaY` swapped. For a round Gaussian (`sigmaX` equal to `sigmaY`), the shape
    does not depend on the rotation, so the rotation cannot be fitted and should be fixed.

    Examples
    --------
    Fit the model to a 2D SimpleITK image of a spot, with the start values guessed from the image.

    >>> params = fredtools.guessGauss2D(img)
    >>> result = fredtools.fit(fredtools.modelGauss2D, img, params=params)

    Fit a Gaussian with the axes along the X and Y directions and without the background,
    i.e. with the rotation and the offset fixed to zero.

    >>> params = fredtools.guessGauss2D(img, offset=0)
    >>> params["rotation"] = fredtools.fitParam(0, vary=False)
    >>> result = fredtools.fit(fredtools.modelGauss2D, img, params=params)
    """
    import numpy as np

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rotationRad = np.deg2rad(rotation)
    return amplitude * np.exp(-((x - centerX) * np.cos(rotationRad) + (y - centerY) * np.sin(rotationRad))**2 / (2 * sigmaX**2)
                              - ((x - centerX) * np.sin(rotationRad) - (y - centerY) * np.cos(rotationRad))**2 / (2 * sigmaY**2)) + offset


def modelPolynomial(degree: NonNegativeInt) -> Callable[..., NDArray]:
    """Create a model of a polynomial of a given degree.

    The function creates a model function of a polynomial of a given degree, defined
    as: c0 + c1 * x + c2 * x^2 + ... + cN * x^N, where N is the degree. The created
    function has the form polynomial(x, c0, c1, ..., cN) and can be used as a model
    function in `fit`, with the start values of the parameters guessed with `guessPolynomial`.

    Parameters
    ----------
    degree : int
        Degree of the polynomial, not negative. For instance, the degree 0 gives
        a constant, 1 a straight line and 2 a parabola.

    Returns
    -------
    callable
        Model function polynomial(x, c0, c1, ..., cN) with `degree` + 1 parameters, where
        `x` is an array of positions and c0, c1, ..., cN are the coefficients, starting
        from the constant term. It returns an array of the shape of `x`.

    Raises
    ------
    TypeError
        If `degree` is not an integer.
    ValueError
        If `degree` is negative.

    See Also
    --------
    guessPolynomial : guess the start values of the parameters of the polynomial model.
    fit : fit a model function to data.

    Examples
    --------
    Create a model of a parabola and calculate it for the coefficients c0=1, c1=0 and c2=2.

    >>> parabola = fredtools.modelPolynomial(2)
    >>> parabola([0, 1, 2], 1, 0, 2)
    array([1., 3., 9.])

    Fit the parabola to data given as arrays of positions and values.

    >>> params = fredtools.guessPolynomial(vec, pos, 2)
    >>> result = fredtools.fit(parabola, vec, pos, params=params)
    >>> result.bestValues
    {'c0': 1.0823631508167932, 'c1': 0.006599407074944046, 'c2': 1.9998406980262358}
    """
    import numpy as np

    if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, (int, np.integer)):
        raiseLogged(TypeError(f"The degree of the polynomial must be an integer but '{degree}' of type '{type(degree)}' was given."))
    if degree < 0:
        raiseLogged(ValueError(f"The degree of the polynomial must not be negative but {degree} was given."))

    return _polynomial(int(degree))


class _polynomial:
    """Model function of a polynomial of a given degree, polynomial(x, c0, c1, ..., cN), created by `modelPolynomial`.

    It is an object of a class defined in the module, and not a function defined inside `modelPolynomial`,
    so that it can be pickled, e.g. to return a fit result from another process.
    """

    def __init__(self, degree: int):
        import inspect

        self.degree = degree
        self._names = [f"c{idx}" for idx in range(degree + 1)]
        self.__name__ = f"polynomial{degree}"
        self.__doc__ = f"Polynomial of degree {degree}: " + " + ".join(["c0", "c1 * x"][:degree + 1] + [f"c{idx} * x^{idx}" for idx in range(2, degree + 1)]) + "."
        self.__signature__ = inspect.Signature([inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in ["x"] + self._names])

    def __repr__(self) -> str:
        return f"<model function {self.__name__}{self.__signature__}>"

    def __reduce__(self):
        return (_polynomial, (self.degree,))

    def __call__(self, *args, **kwargs) -> NDArray:
        import numpy as np

        arguments = self.__signature__.bind(*args, **kwargs).arguments
        x = np.asarray(arguments["x"], dtype=np.float64)
        # Horner's method, starting from the coefficient of the highest power
        values = np.zeros(x.shape, dtype=np.float64)
        for name in reversed(self._names):
            values = values * x + arguments[name]
        return values


def _getGuessData(data: Any, pos: Any, mask: Any, dataRange: Any, posNo: int, pointsNoMin: int) -> tuple[list[NDArray], NDArray]:
    """Get the positions and the values of the data points to be used, as one-dimensional arrays, for guessing the start values
    of a model of `posNo` positions, which needs at least `pointsNoMin` points."""
    import numpy as np
    from fredtools.Miscellaneous.fit import _getData

    dataPrepared = _getData(data, pos, mask, dataRange, None)
    dataArr, posArrs, usedArr = dataPrepared["dataArr"], dataPrepared["posArrs"], dataPrepared["usedArr"]
    if len(posArrs) != posNo:
        raiseLogged(ValueError(f"The model has {posNo} position(s) but the data has {len(posArrs)}, i.e. {len(posArrs)} position array(s) were given or the image is of dimension {len(posArrs)}."))
    if int(usedArr.sum()) < pointsNoMin:
        raiseLogged(ValueError(f"At least {pointsNoMin} data points are needed to guess the start values but only {int(usedArr.sum())} are to be used."))
    return [np.broadcast_to(posArr, dataArr.shape)[usedArr] for posArr in posArrs], dataArr[usedArr]


def _getGaussMoments(positions: list[NDArray], values: NDArray, offset: Numeric | None) -> tuple[float, float, NDArray, NDArray]:
    """Estimate the offset, the amplitude, the center and the covariance matrix (squared widths) of a Gaussian peak in one or two dimensions.

    The offset, when not given, is the 5th percentile of the values, and the amplitude is the maximum above the offset. The center and
    the covariance matrix are the first and the second moments of the positions, weighted with the values above the offset, for the points
    of the peak, i.e. with the values above half of the amplitude (or all the points, when all are above it). The covariance matrix is
    corrected for using only the top part of the Gaussian, and the widths are not smaller than half of the mean distance between the points.
    """
    import numpy as np
    from scipy.special import erf

    if offset is not None and (isinstance(offset, (bool, np.bool_)) or not isinstance(offset, (int, float, np.integer, np.floating))):
        raiseLogged(TypeError(f"The offset must be a number or None but '{offset}' of type '{type(offset)}' was given."))
    if offset is not None and not np.isfinite(offset):
        raiseLogged(ValueError(f"The offset must be finite but {offset} was given."))
    offsetStart = float(np.percentile(values, 5)) if offset is None else float(offset)
    amplitudeStart = float(values.max()) - offsetStart
    if not amplitudeStart > 0:
        raiseLogged(ValueError("The start values cannot be guessed, because the data have no peak: the maximum of the used data points is not above the offset."))

    # points of the peak and the fraction of the amplitude above which they are
    level = max(offsetStart + amplitudeStart / 2, float(values.min()))
    isPeak = values >= level
    fraction = min(max((level - offsetStart) / amplitudeStart, 0.5), 1 - 1E-6)
    weights = values[isPeak] - offsetStart
    positionsPeak = np.stack([position[isPeak] for position in positions], axis=0)
    center = positionsPeak @ weights / weights.sum()
    covariance = ((positionsPeak - center[:, np.newaxis]) * weights) @ (positionsPeak - center[:, np.newaxis]).T / weights.sum()

    # second moment, in units of sigma^2, of a Gaussian restricted to the values above the fraction of its amplitude
    if len(positions) == 1:
        radius = np.sqrt(-2 * np.log(fraction))
        momentRestricted = 1 - 2 * radius * fraction / np.sqrt(2 * np.pi) / erf(radius / np.sqrt(2))
    else:
        momentRestricted = (2 - (2 - 2 * np.log(fraction)) * fraction) / (2 * (1 - fraction))
    covariance = covariance / momentRestricted

    # the widths not smaller than half of the mean distance between the points
    distance = float(np.prod([np.ptp(position) for position in positions if np.ptp(position) > 0]) / values.size) ** (1 / len(positions)) if any(np.ptp(position) > 0 for position in positions) else 1.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, (distance / 2)**2, None)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    return offsetStart, amplitudeStart, center, covariance


def guessGauss1D(data: ArrayLike, pos: ArrayLike, mask: ArrayLike | None = None, dataRange: Sequence[Numeric | None] | None = None, offset: Numeric | None = None) -> dict[str, fitParam]:
    """Guess the start values of the parameters of the one-dimensional Gaussian model.

    The function estimates the parameters of the `modelGauss1D` model from data
    given as arrays of values and positions, and returns them in the form to be
    given to `fit` as `params`. The returned parameters can be changed before
    the fit, e.g. to fix some of them or to change their limits.

    Parameters
    ----------
    data : array_like
        Data to be fitted, as in `fit`.
    pos : array_like
        Positions of the data points, as in `fit`.
    mask : array_like, optional
        Mask of the data points to be used, as in `fit`. (def. None)
    dataRange : sequence of two scalars or None, optional
        Range (min, max) of the data values to be used, as in `fit`. (def. None)
    offset : scalar, optional
        Known value of the constant offset (background), e.g. 0 for data without a background.
        The offset is then fixed to this value and not varied in the fit. If None, the start
        value of the offset is estimated from the data and the offset is varied in the fit. (def. None)

    Returns
    -------
    dict
        Dictionary of the parameter names ('amplitude', 'center', 'sigma' and 'offset') and
        `fitParam` objects with the start values. The amplitude is limited to non-negative
        values and the sigma to positive values.

    Raises
    ------
    TypeError
        If `data`, `pos`, `mask` or `offset` are of a wrong type.
    ValueError
        If `data` is not given with a single array of positions, if fewer than 3 data points are
        to be used, if `offset` is not finite, or if the data have no peak above the offset.

    See Also
    --------
    modelGauss1D : model of a one-dimensional Gaussian with a constant offset.
    guessGauss2D : guess the start values of the parameters of the two-dimensional Gaussian model.
    fit : fit a model function to data.

    Notes
    -----
    The same `mask` and `dataRange` should be given here and to `fit`. The estimation assumes
    a single peak of positive values, sampled at positions which are spaced more or less regularly:
    the start value of the offset is the 5th percentile of the used data values, the amplitude is
    the maximum above the offset, and the center and the sigma are calculated from the positions of
    the points with the values above half of the amplitude, weighted with their values.

    When only the top of the peak is used (e.g. the points below half of the maximum are excluded with
    `dataRange`), the data do not show the background, and the offset should be given with `offset`.

    Examples
    --------
    >>> params = fredtools.guessGauss1D(vec, pos)
    >>> params
    {'amplitude': fitParam(value=7.202721887846977, min=0.0, max=inf, vary=True),
     'center': fitParam(value=1.6643742053579433, min=-inf, max=inf, vary=True),
     'sigma': fitParam(value=2.548979782983144, min=2.548979782983144e-06, max=inf, vary=True),
     'offset': fitParam(value=-0.12459074777693419, min=-inf, max=inf, vary=True)}
    >>> result = fredtools.fit(fredtools.modelGauss1D, vec, pos, params=params)
    >>> result.bestValues
    {'amplitude': 7.0977605233129255, 'center': 1.5158130529044276, 'sigma': 2.4959199288306975, 'offset': -0.0012157684494673584}
    """
    import numpy as np
    import fredtools as ft

    positions, values = _getGuessData(data, pos, mask, dataRange, posNo=1, pointsNoMin=3)
    offsetStart, amplitudeStart, center, covariance = _getGaussMoments(positions, values, offset)
    sigmaStart = float(np.sqrt(covariance[0, 0]))
    return {"amplitude": ft.fitParam(amplitudeStart, min=0),
            "center": ft.fitParam(float(center[0])),
            "sigma": ft.fitParam(sigmaStart, min=sigmaStart * 1E-6),
            "offset": ft.fitParam(offsetStart, vary=offset is None)}


def guessGauss2D(data: ArrayLike | SITKImage, pos: tuple[ArrayLike, ...] | None = None, mask: ArrayLike | SITKImage | None = None, dataRange: Sequence[Numeric | None] | None = None,
                 offset: Numeric | None = None) -> dict[str, fitParam]:
    """Guess the start values of the parameters of the two-dimensional Gaussian model.

    The function estimates the parameters of the `modelGauss2D` model from data
    given as a 2D SimpleITK image or as arrays of values and positions, and returns
    them in the form to be given to `fit` as `params`. The returned parameters can be
    changed before the fit, e.g. to fix some of them or to change their limits.

    Parameters
    ----------
    data : array_like or SimpleITK Image
        Data to be fitted, as in `fit`: an array of any shape or a 2D SimpleITK image.
    pos : tuple of two array_like, optional
        X and Y positions of the data points, as in `fit`. It is required when `data`
        is an array, and it must be None when `data` is a SimpleITK image. (def. None)
    mask : array_like or SimpleITK Image, optional
        Mask of the data points to be used, as in `fit`. (def. None)
    dataRange : sequence of two scalars or None, optional
        Range (min, max) of the data values to be used, as in `fit`. (def. None)
    offset : scalar, optional
        Known value of the constant offset (background), e.g. 0 for data without a background.
        The offset is then fixed to this value and not varied in the fit. If None, the start
        value of the offset is estimated from the data and the offset is varied in the fit. (def. None)

    Returns
    -------
    dict
        Dictionary of the parameter names ('amplitude', 'centerX', 'centerY', 'sigmaX', 'sigmaY',
        'rotation' and 'offset') and `fitParam` objects with the start values. The amplitude is limited
        to non-negative values and the sigmas to positive values. The start value of the rotation
        is in the range from -45 to 45 degrees, i.e. `sigmaX` is the width along the axis of
        the Gaussian which is closer to the X axis.

    Raises
    ------
    TypeError
        If `data`, `pos`, `mask` or `offset` are of a wrong type.
    ValueError
        If `data` is not a 2D image or is not given with two arrays of positions, if fewer than 6 data
        points are to be used, if `offset` is not finite, or if the data have no peak above the offset.

    See Also
    --------
    modelGauss2D : model of a two-dimensional rotated Gaussian with a constant offset.
    guessGauss1D : guess the start values of the parameters of the one-dimensional Gaussian model.
    fit : fit a model function to data.

    Notes
    -----
    The same `mask` and `dataRange` should be given here and to `fit`. The estimation assumes
    a single peak of positive values, sampled at positions which are spaced more or less regularly
    (e.g. the voxels of an image): the start value of the offset is the 5th percentile of the used
    data values, the amplitude is the maximum above the offset, and the center, the sigmas and
    the rotation are calculated from the positions of the points with the values above half of
    the amplitude, weighted with their values.

    When only the top of the peak is used (e.g. the voxels below half of the maximum are excluded with
    `dataRange`), the data do not show the background, and the offset should be given with `offset`.

    Examples
    --------
    Fit a spot in a 2D SimpleITK image without a background, using only the voxels with
    the values above half of the maximum.

    >>> valueMax = fredtools.getStatistics(img).GetMaximum()
    >>> params = fredtools.guessGauss2D(img, dataRange=(0.5 * valueMax, None), offset=0)
    >>> result = fredtools.fit(fredtools.modelGauss2D, img, params=params, dataRange=(0.5 * valueMax, None))
    """
    import numpy as np
    import fredtools as ft

    positions, values = _getGuessData(data, pos, mask, dataRange, posNo=2, pointsNoMin=6)
    offsetStart, amplitudeStart, center, covariance = _getGaussMoments(positions, values, offset)
    # the axis of the Gaussian which is closer to the X axis is taken as its first axis, which gives the rotation from -45 to 45 degrees
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    idxFirst = int(np.argmax(np.abs(eigenvectors[0, :])))
    axisFirst = eigenvectors[:, idxFirst] * (1 if eigenvectors[0, idxFirst] >= 0 else -1)
    sigmaXStart, sigmaYStart = float(np.sqrt(eigenvalues[idxFirst])), float(np.sqrt(eigenvalues[1 - idxFirst]))
    return {"amplitude": ft.fitParam(amplitudeStart, min=0),
            "centerX": ft.fitParam(float(center[0])),
            "centerY": ft.fitParam(float(center[1])),
            "sigmaX": ft.fitParam(sigmaXStart, min=sigmaXStart * 1E-6),
            "sigmaY": ft.fitParam(sigmaYStart, min=sigmaYStart * 1E-6),
            "rotation": ft.fitParam(float(np.rad2deg(np.arctan2(axisFirst[1], axisFirst[0])))),
            "offset": ft.fitParam(offsetStart, vary=offset is None)}


def guessPolynomial(data: ArrayLike, pos: ArrayLike, degree: NonNegativeInt, mask: ArrayLike | None = None, dataRange: Sequence[Numeric | None] | None = None) -> dict[str, fitParam]:
    """Guess the start values of the parameters of the polynomial model.

    The function calculates the coefficients of the polynomial of a given degree, i.e.
    of the model created with `modelPolynomial`, from data given as arrays of values
    and positions, and returns them in the form to be given to `fit` as `params`.
    The returned parameters can be changed before the fit, e.g. to fix some of them.

    Parameters
    ----------
    data : array_like
        Data to be fitted, as in `fit`.
    pos : array_like
        Positions of the data points, as in `fit`.
    degree : int
        Degree of the polynomial, not negative.
    mask : array_like, optional
        Mask of the data points to be used, as in `fit`. (def. None)
    dataRange : sequence of two scalars or None, optional
        Range (min, max) of the data values to be used, as in `fit`. (def. None)

    Returns
    -------
    dict
        Dictionary of the parameter names ('c0', 'c1', ..., up to the degree) and `fitParam`
        objects with the start values, without limits.

    Raises
    ------
    TypeError
        If `data`, `pos` or `mask` are of a wrong type, or if `degree` is not an integer.
    ValueError
        If `data` is not given with a single array of positions, if `degree` is negative,
        or if the number of the data points to be used is not larger than the degree.

    See Also
    --------
    modelPolynomial : create a model of a polynomial of a given degree.
    fit : fit a model function to data.

    Notes
    -----
    The same `mask` and `dataRange` should be given here and to `fit`. A polynomial is linear
    in its coefficients, so the start values are calculated directly with the linear least
    squares method (`numpy.polynomial.Polynomial.fit`) and are already the best values for
    the data without uncertainties. The fit is still needed for the uncertainties of the coefficients,
    for the data with uncertainties (`dataError`), or when some coefficients are fixed or limited.

    Examples
    --------
    >>> params = fredtools.guessPolynomial(vec, pos, 2)
    >>> result = fredtools.fit(fredtools.modelPolynomial(2), vec, pos, params=params)
    """
    import inspect
    import numpy as np
    import fredtools as ft

    names = list(inspect.signature(modelPolynomial(degree)).parameters)[1:]
    positions, values = _getGuessData(data, pos, mask, dataRange, posNo=1, pointsNoMin=len(names))
    # positions shifted and scaled to the range from -1 to 1 for the numerical stability, and the coefficients converted back
    polynomial = np.polynomial.Polynomial.fit(positions[0], values, deg=len(names) - 1).convert()
    coefficients = np.zeros(len(names))
    coefficients[:polynomial.coef.size] = polynomial.coef
    return {name: ft.fitParam(float(coefficient)) for name, coefficient in zip(names, coefficients)}

from fredtools._typing import *
from fredtools import getLogger
from fredtools._helper import raiseLogged
_logger = getLogger(__name__)


class _modelEvaluationError(Exception):
    """Raised inside the fit when the model function fails or returns non-finite values for the tested parameter values."""


class fitParam:
    """Parameter of a model function fitted with `fit`.

    The class describes a single parameter of a model function: its start value,
    the limits and whether it is varied in the fit. The `fit` function takes
    the parameters as a dictionary of the parameter names and the objects of this
    class (or just numbers, when only the start value is to be given), and returns
    them in the same form in the fit result, with the fitted values and their
    uncertainties.

    Parameters
    ----------
    value : scalar
        Start value of the parameter. For a parameter which is not varied,
        it is the value used in the fit.
    min : scalar, optional
        Lower limit of the parameter. (def. -inf)
    max : scalar, optional
        Upper limit of the parameter. (def. inf)
    vary : bool, optional
        Determine if the parameter is varied in the fit (True) or kept at `value` (False). (def. True)

    Attributes
    ----------
    value : scalar
        Value of the parameter: the start value before the fit and the fitted value in a fit result.
    min : scalar
        Lower limit of the parameter.
    max : scalar
        Upper limit of the parameter.
    vary : bool
        True if the parameter is varied in the fit.
    stderr : float
        Uncertainty (one standard deviation) of the fitted value. It is NaN before the fit
        and when the uncertainty could not be calculated (e.g. when the parameter ended on
        a limit or the fit did not converge), and it is 0 for a parameter which was not varied.
    initValue : float
        Start value used in the fit (NaN before the fit).
    atLimit : bool
        True if the fitted value ended on the lower or the upper limit.

    See Also
    --------
    fit : fit a model function to data.
    fitResult : result of a fit.

    Notes
    -----
    The value, the limits and `vary` are stored as given and can be changed at any time. They are checked
    by `fit`, which raises an error for values which are not numbers, for a start value which is not finite or
    is outside the limits, and for a lower limit which is not smaller than the upper limit. In a fit result,
    the value and the limits are floats.

    Examples
    --------
    A parameter with a start value of 3, which must be positive.

    >>> fredtools.fitParam(3, min=0)
    fitParam(value=3.0, min=0.0, max=inf, vary=True)

    A parameter fixed to zero.

    >>> fredtools.fitParam(0, vary=False)
    fitParam(value=0.0, min=-inf, max=inf, vary=False)
    """

    def __init__(self, value: Numeric, min: Numeric = float("-inf"), max: Numeric = float("inf"), vary: bool = True):
        self.value: Numeric = value
        self.min: Numeric = min
        self.max: Numeric = max
        self.vary: bool = vary
        self.stderr: float = float("nan")
        self.initValue: float = float("nan")
        self.atLimit: bool = False

    def __repr__(self) -> str:
        import numpy as np

        def formatValue(value):
            return repr(float(value)) if isinstance(value, (int, float, np.number)) and not isinstance(value, bool) else repr(value)

        strRepr = f"fitParam(value={formatValue(self.value)}"
        if not np.isnan(self.initValue):
            strRepr += f", stderr={formatValue(self.stderr)}, initValue={formatValue(self.initValue)}"
        strRepr += f", min={formatValue(self.min)}, max={formatValue(self.max)}, vary={self.vary}"
        if self.atLimit:
            strRepr += ", atLimit=True"
        return strRepr + ")"

    def _copyValidated(self, name: str) -> "fitParam":
        """Get a validated copy of the parameter (with float values), to be used and modified by the fit."""
        import numpy as np

        for attrName in ["value", "min", "max"]:
            attr = getattr(self, attrName)
            if isinstance(attr, (bool, np.bool_)) or not isinstance(attr, (int, float, np.integer, np.floating)):
                raiseLogged(TypeError(f"The '{attrName}' of the parameter '{name}' must be a number but '{attr}' of type '{type(attr)}' was given."))
        if not isinstance(self.vary, (bool, np.bool_)):
            raiseLogged(TypeError(f"The 'vary' of the parameter '{name}' must be a boolean but '{self.vary}' of type '{type(self.vary)}' was given."))
        value, minValue, maxValue = float(self.value), float(self.min), float(self.max)
        if not np.isfinite(value):
            raiseLogged(ValueError(f"The value of the parameter '{name}' must be finite but {value} was given."))
        if np.isnan(minValue) or np.isnan(maxValue) or not minValue < maxValue:
            raiseLogged(ValueError(f"The lower limit of the parameter '{name}' must be smaller than the upper limit but the limits [{minValue}, {maxValue}] were given."))
        if not minValue <= value <= maxValue:
            raiseLogged(ValueError(f"The value {value} of the parameter '{name}' is outside its limits [{minValue}, {maxValue}]."))
        return fitParam(value, min=minValue, max=maxValue, vary=bool(self.vary))


class _model:
    """Model function with its position and parameter arguments recognised from the signature of the function."""

    def __init__(self, func: Callable[..., Any]):
        import inspect

        if not callable(func):
            raiseLogged(TypeError(f"The parameter 'func' must be callable. The object of type '{type(func)}' was given."))
        try:
            arguments = list(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):
            arguments = None
        if arguments is None:
            raiseLogged(TypeError(f"The arguments of the model function '{func}' cannot be recognised. Use a function defined with 'def' or 'lambda', with explicitly named arguments."))
        for argument in arguments:
            if argument.kind in [inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD]:
                raiseLogged(TypeError(f"The model function must have explicitly named arguments but '{func}' takes '*{argument.name}' or '**{argument.name}'. "
                                      "Wrap it in a function defined with 'def' or 'lambda' with the positions and the parameters as named arguments."))
        self.func = func
        self.arguments = arguments
        self.posNo: int = 0
        self.posNames: list[str] = []
        self.paramNames: list[str] = []

    def setPosNo(self, posNo: int, posReason: str) -> None:
        """Set the number of the position arguments, which are the first arguments of the model function. The remaining arguments are the parameters.
        The `posReason` describes in the error messages where the number of the positions comes from."""
        import inspect

        if len(self.arguments) < posNo + 1:
            raiseLogged(ValueError(f"The model function must have {posNo} position argument(s), because {posReason}, followed by at least one parameter "
                                   f"but it has only {len(self.arguments)} argument(s): {[argument.name for argument in self.arguments]}."))
        for argument in self.arguments[:posNo]:
            if argument.kind == inspect.Parameter.KEYWORD_ONLY:
                raiseLogged(TypeError(f"The first {posNo} argument(s) of the model function are the positions and cannot be keyword-only arguments but '{argument.name}' is."))
        self.posNo = posNo
        self.posNames = [argument.name for argument in self.arguments[:posNo]]
        self.paramNames = [argument.name for argument in self.arguments[posNo:]]
        self._paramNamesKeyword = [argument.name for argument in self.arguments[posNo:] if argument.kind == inspect.Parameter.KEYWORD_ONLY]
        self._paramNamesPositional = [name for name in self.paramNames if name not in self._paramNamesKeyword]

    def getParamDefaults(self) -> dict[str, Any]:
        """Get the default values of the parameters defined in the signature of the model function."""
        import inspect

        return {argument.name: argument.default for argument in self.arguments[self.posNo:] if argument.default is not inspect.Parameter.empty}

    def evalPoints(self, posPoints: Sequence[NDArray], values: dict[str, float]) -> NDArray:
        """Calculate the model for points given as one-dimensional position arrays of the same length. A one-dimensional float64 array is returned."""
        import numpy as np

        modelValues = self.func(*posPoints, *[values[name] for name in self._paramNamesPositional], **{name: values[name] for name in self._paramNamesKeyword})
        try:
            # a model can return a single value for all points (e.g. a constant)
            modelValues = np.array(np.broadcast_to(np.asarray(modelValues, dtype=np.float64), posPoints[0].shape))
        except (TypeError, ValueError):
            raiseLogged(ValueError(f"The model function must return an array of numbers of the shape of its position arguments {posPoints[0].shape} "
                                   f"(or a single number) but it returned an object of type '{type(modelValues)}' and shape {np.shape(modelValues)}."))
        return modelValues

    def evalGrid(self, posArrs: Sequence[NDArray], values: dict[str, float], shape: tuple[int, ...]) -> NDArray:
        """Calculate the model for position arrays which can be broadcast to `shape`. A float64 array of this shape is returned.
        The model function is always called with one-dimensional arrays."""
        import numpy as np

        posPoints = [np.broadcast_to(posArr, shape).reshape(-1) for posArr in posArrs]
        for posPoint in posPoints:
            posPoint.setflags(write=False)
        return np.array(self.evalPoints(posPoints, values)).reshape(shape)


def _getFloatArr(values: Any, description: str) -> NDArray:
    """Convert an array-like object of real numbers to a float64 array."""
    import numpy as np

    try:
        arr = np.asanyarray(values)
    except (TypeError, ValueError):
        arr = np.array(None)
    if arr.dtype.kind not in "iuf":
        raiseLogged(TypeError(f"The {description} must be given as an array of real numbers but an object of type '{type(values)}' was given."))
    # a copy, so that the result does not change when the given array is changed later, with the masked elements of a masked array as NaN
    if isinstance(arr, np.ma.MaskedArray):
        return np.ma.filled(arr.astype(np.float64), np.nan)
    return np.array(arr, dtype=np.float64)


def _getPosArrs(pos: Any, posNo: int | None = None) -> tuple[NDArray, ...]:
    """Convert the positions given as a single array or as a tuple of arrays to a tuple of float64 arrays."""
    posArrs = tuple(_getFloatArr(posAxis, "positions (a single array or, for more than one position argument of the model function, a tuple of arrays)") for posAxis in (pos if isinstance(pos, tuple) else (pos,)))
    if posNo is not None and len(posArrs) != posNo:
        raiseLogged(ValueError(f"The model function has {posNo} position argument(s) but {len(posArrs)} position array(s) were given. Several position arrays must be given as a tuple."))
    return posArrs


def _getJacobian(residual: Callable[[NDArray], NDArray], values: NDArray, lower: NDArray, upper: NDArray, central: bool = False, relative: bool = False, noiseNorm: float = 0.0) -> tuple[NDArray, NDArray]:
    """Calculate the derivatives of the residuals over the varied parameters with finite differences.

    The step of a parameter is a fixed fraction of max(1, abs(value)), the same rule as used by SciPy, or of abs(value)
    with relative=True. A step is made only inside the limits and it is used only if it gives finite residuals, otherwise
    the step to the other side is taken. With central=True the more accurate central differences are used where the steps
    to both sides can be used. When the residuals do not change for the step by more than their rounding errors, estimated
    from `noiseNorm` (the norm of the data from which the residuals are calculated), the step is enlarged by a factor of 1000,
    up to four times. The derivatives and the absolute steps are returned.
    """
    import numpy as np

    stepFraction = np.sqrt(np.finfo(np.float64).eps)
    residualValues = residual(values)
    noise = 100 * np.finfo(np.float64).eps * (np.linalg.norm(residualValues) + noiseNorm)
    jacobian = np.empty((residualValues.size, values.size), dtype=np.float64)
    steps = np.empty(values.size, dtype=np.float64)
    for idx in range(values.size):
        scale = abs(values[idx]) if (relative and values[idx] != 0) else max(1.0, abs(values[idx]))
        step = stepFraction * scale * (1.0 if values[idx] >= 0 else -1.0)
        residualSteps: dict[int, tuple[float, NDArray]] = {}
        for attempt in range(5):
            # residuals for the steps to both sides (central differences) or to the first side which can be used
            residualStepsAttempt: dict[int, tuple[float, NDArray]] = {}
            for direction in [1, -1]:
                valuesStep = values.copy()
                valuesStep[idx] += direction * step
                if lower[idx] <= valuesStep[idx] <= upper[idx]:
                    residualStep = residual(valuesStep)
                    if np.all(np.isfinite(residualStep)):
                        residualStepsAttempt[direction] = (float(valuesStep[idx]), residualStep)
                if not central and residualStepsAttempt:
                    break
            if not residualStepsAttempt:
                break
            residualSteps, steps[idx] = residualStepsAttempt, abs(step)
            # a larger step when the residuals do not change by more than their rounding errors
            if noiseNorm > 0 and all(np.linalg.norm(residualStep - residualValues) <= noise for valueStep, residualStep in residualSteps.values()):
                step = step * 1E3
            else:
                break
        if central and len(residualSteps) == 2:
            jacobian[:, idx] = (residualSteps[1][1] - residualSteps[-1][1]) / (residualSteps[1][0] - residualSteps[-1][0])
        elif residualSteps:
            valueStep, residualStep = next(iter(residualSteps.values()))
            jacobian[:, idx] = (residualStep - residualValues) / (valueStep - values[idx])
        else:
            raise _modelEvaluationError(f"The derivative over the parameter number {idx + 1} of the varied parameters cannot be calculated around its value {values[idx]}, "
                                        "because the model function returns non-finite values there or the limits of the parameter leave no room for a step.")
    return jacobian, steps


def _getCovariance(jacobian: NDArray, jacobianNoise: NDArray) -> NDArray | None:
    """Calculate the covariance matrix of the parameters (not scaled by the reduced chi-square) as the inverse of J^T J.

    The derivatives are normalised for each parameter, so that the result does not depend on the units of the data
    and of the parameters. None is returned if the parameters are not determined, i.e. when a derivative is not finite,
    when the derivatives over a parameter are not larger than the level of their rounding errors `jacobianNoise` (the model
    does not depend on the parameter), or when the derivatives over some parameters are linearly dependent.
    """
    import numpy as np

    if jacobian.shape[1] == 0 or not np.all(np.isfinite(jacobian)):
        return None
    jacobianNorm = np.linalg.norm(jacobian, axis=0)
    if not np.all(jacobianNorm > jacobianNoise):
        return None
    _, singularValues, VT = np.linalg.svd(jacobian / jacobianNorm, full_matrices=False)
    if not singularValues[-1] > 1E-8 * singularValues[0]:
        return None
    return ((VT.T / singularValues**2) @ VT) / np.outer(jacobianNorm, jacobianNorm)


class fitResult:
    """Result of a fit made with `fit`.

    The class holds the results of fitting a model function to data: the fitted
    parameters with their uncertainties, the statistics of the fit, the data and
    the fitted model in the format of the input data (numpy arrays or SimpleITK
    images). Its methods calculate the fitted model and its uncertainty at any
    positions (`eval`, `evalStd`), quantities derived from the parameters
    with their uncertainties (`derive`) and a text summary of the fit (`report`).
    The objects of this class are created by the `fit` function.

    Attributes
    ----------
    func : callable
        The fitted model function.
    data : numpy.array or SimpleITK Image
        The data given to the fit: a float64 numpy array (a copy of the given data, with NaN
        for the masked elements of a masked array), or the SimpleITK image.
    pos : numpy.array, tuple of numpy.array or None
        The positions of the data points given to the fit, as float64 numpy arrays (copies).
        It is None when the data is a SimpleITK image.
    dataError : float, numpy.array, SimpleITK Image or None
        The uncertainties of the data points given to the fit: a float, a float64 numpy array
        (a copy of the given array, with NaN for the masked elements of a masked array), or the SimpleITK image.
    params : dict
        Dictionary of the parameter names and `fitParam` objects, holding the fitted values,
        their uncertainties, the start values, the limits and the flags telling if a parameter
        was varied and if it ended on a limit, in the order of the model function arguments.
    varNames : tuple of str
        Names of the varied parameters. The rows and columns of `covar` and `correl` are in this order.
    covar : numpy.array or None
        Covariance matrix of the varied parameters. The rows and columns of the parameters which
        ended on a limit are NaN. It is None when the uncertainties could not be calculated.
    correl : numpy.array or None
        Correlation matrix of the varied parameters, in the same form as `covar`.
    chiSquare : float
        Sum of the squared residuals of the used data points, each divided by its uncertainty when `dataError` was given.
    redChiSquare : float
        Reduced chi-square, i.e. `chiSquare` divided by `nFree`.
    nData : int
        Number of the data points used in the fit, i.e. without the excluded points.
    nVarys : int
        Number of the varied parameters.
    nFree : int
        Number of the degrees of freedom, i.e. `nData` - `nVarys`.
    nFev : int
        Number of the evaluations of the model function during the fit.
    success : bool
        True if the fit converged.
    message : str
        Description of how the fit ended.
    method : str
        Algorithm used by the fit: 'lm' (Levenberg-Marquardt), 'trf' (Trust Region Reflective) or 'dogbox'.

    See Also
    --------
    fit : fit a model function to data.
    fitParam : parameter of a model function.
    """

    def __init__(self, **kwargs):
        # the objects are created by the fit function only
        self.func: Callable[..., Any] = kwargs["func"]
        self.data: Any = kwargs["data"]
        self.pos: Any = kwargs["pos"]
        self.dataError: Any = kwargs["dataError"]
        self.params: dict[str, fitParam] = kwargs["params"]
        self.varNames: tuple[str, ...] = kwargs["varNames"]
        self.covar: NDArray | None = kwargs["covar"]
        self.correl: NDArray | None = kwargs["correl"]
        self.chiSquare: float = kwargs["chiSquare"]
        self.redChiSquare: float = kwargs["redChiSquare"]
        self.nData: int = kwargs["nData"]
        self.nVarys: int = kwargs["nVarys"]
        self.nFree: int = kwargs["nFree"]
        self.nFev: int = kwargs["nFev"]
        self.success: bool = kwargs["success"]
        self.message: str = kwargs["message"]
        self.method: str = kwargs["method"]
        self._model: _model = kwargs["model"]
        self._dataArr: NDArray = kwargs["dataArr"]  # float64 array of the data
        self._posArrs: tuple[NDArray, ...] = kwargs["posArrs"]  # positions of the data points, which can be broadcast to the data shape
        self._usedArr: NDArray = kwargs["usedArr"]  # boolean array of the data points used in the fit
        self._img: SITKImage | None = kwargs["img"]  # the data image, or None when the data is an array
        self._bestFitArr: NDArray | None = None
        self._stepRelative: bool = kwargs["stepRelative"]  # True if the steps of the numerical derivatives are relative to the parameter values

    def __repr__(self) -> str:
        strValues = ", ".join([f"{name}={param.value:g}" for name, param in self.params.items()])
        return f"fitResult(success={self.success}, method='{self.method}', nData={self.nData}, nVarys={self.nVarys}, chiSquare={self.chiSquare:g}, redChiSquare={self.redChiSquare:g}, bestValues: {strValues})"

    def _toInputFormat(self, arr: NDArray, img: SITKImage | None, mask: bool = False) -> NDArray | SITKImage:
        """Convert an array to a SimpleITK image with the frame of reference of `img`, or return the array if `img` is None."""
        import SimpleITK as sitk

        if img is None:
            return arr
        imgOut = sitk.GetImageFromArray(arr.astype("uint8") if mask else arr, isVector=False)
        imgOut.CopyInformation(img)
        return imgOut

    def _getBestFitArr(self) -> NDArray:
        """Get the fitted model at the positions of all the data points, calculated at the first use."""
        if self._bestFitArr is None:
            self._bestFitArr = self._model.evalGrid(self._posArrs, self.bestValues, shape=self._dataArr.shape)
        return self._bestFitArr

    @property
    def bestValues(self) -> dict[str, float]:
        """dict: Fitted values of all the parameters (for a parameter which was not varied, its fixed value)."""
        return {name: float(param.value) for name, param in self.params.items()}

    @property
    def initValues(self) -> dict[str, float]:
        """dict: Start values of all the parameters."""
        return {name: float(param.initValue) for name, param in self.params.items()}

    @property
    def usedMask(self) -> NDArray | SITKImage:
        """numpy.array or SimpleITK Image: Data points used in the fit, as a boolean array of the shape of the data
        or, when the data is a SimpleITK image, as a binary mask image with the frame of reference of the data."""
        return self._toInputFormat(self._usedArr.copy(), self._img, mask=True)

    @property
    def bestFit(self) -> NDArray | SITKImage:
        """numpy.array or SimpleITK Image: Fitted model at the positions of all the data points, also of the points excluded
        from the fit, as an array of the shape of the data or, when the data is a SimpleITK image, as a float64 image with
        the frame of reference of the data."""
        return self._toInputFormat(self._getBestFitArr().copy(), self._img)

    @property
    def residual(self) -> NDArray | SITKImage:
        """numpy.array or SimpleITK Image: Difference between the data and the fitted model (data - bestFit) at all the data
        points, in the same form as `bestFit`. It is not divided by the uncertainties of the data."""
        return self._toInputFormat(self._dataArr - self._getBestFitArr(), self._img)

    def eval(self, pos: ArrayLike | tuple[ArrayLike, ...] | SITKImage | None = None) -> NDArray | SITKImage:
        """Calculate the fitted model at given positions.

        The method calculates the model function with the fitted values of the
        parameters at the positions of the data points, at any other positions
        or at the voxel centers of a SimpleITK image.

        Parameters
        ----------
        pos : array_like, tuple of array_like, SimpleITK Image or None, optional
            Positions at which the model is calculated:

                -  None: the positions of the data points, which gives `bestFit`.
                -  array_like or tuple of array_like: the positions in the same form as in `fit`, i.e.
                   a single array for a model of a single position argument, or a tuple of N arrays
                   for a model of N position arguments. The arrays must be of the same shape or
                   of shapes that can be broadcast to a common shape.
                -  SimpleITK Image: the centers of the voxels of the image, which must be of the dimension
                   equal to the number of the position arguments of the model.

            (def. None)

        Returns
        -------
        numpy.array or SimpleITK Image
            The model values: for None in the same form as `bestFit`, for arrays as a float64 array of
            the (broadcast) shape of the positions, and for an image as a float64 image with
            the frame of reference of that image.

        Raises
        ------
        TypeError
            If `pos` is not an array of numbers, a tuple of such arrays or a SimpleITK image.
        ValueError
            If the number of the position arrays or the dimension of the image is different from the number
            of the position arguments of the model, or if the position arrays cannot be broadcast to a common shape.

        See Also
        --------
        evalStd : calculate the standard deviation of the fitted model at given positions.

        Examples
        --------
        Calculate the fitted model of a profile on a finer grid of positions.

        >>> profileFine = result.eval(numpy.linspace(-20, 20, 401))

        Calculate the fitted model of an image on the voxels of another image.

        >>> imgModel = result.eval(imgOther)
        """
        if pos is None:
            return self.bestFit
        posArrs, shape, img = self._getPositions(pos)
        return self._toInputFormat(self._model.evalGrid(posArrs, self.bestValues, shape=shape), img)

    def evalStd(self, pos: ArrayLike | tuple[ArrayLike, ...] | SITKImage | None = None) -> NDArray | SITKImage:
        """Calculate the standard deviation of the fitted model at given positions.

        The method calculates the standard deviation, i.e. the uncertainty, of the fitted
        model, which follows from the uncertainties of the fitted parameters and
        the correlations between them, at the positions of the data points, at any
        other positions or at the voxel centers of a SimpleITK image. It describes how
        well the fitted curve or surface itself is known (often shown as a band around
        the fitted curve), not the scatter of the single data points around it.

        Parameters
        ----------
        pos : array_like, tuple of array_like, SimpleITK Image or None, optional
            Positions at which the standard deviation is calculated, in the same form as in `eval`:
            None for the positions of the data points, an array or a tuple of arrays for any
            positions, or a SimpleITK image for the centers of its voxels. (def. None)

        Returns
        -------
        numpy.array or SimpleITK Image
            The standard deviation of the model, in the same form as the result of `eval` for the same `pos`.
            All the values are NaN when the uncertainties of the parameters could not be calculated
            (`covar` is None).

        Raises
        ------
        TypeError
            If `pos` is not an array of numbers, a tuple of such arrays or a SimpleITK image.
        ValueError
            If the number of the position arrays or the dimension of the image is different from the number
            of the position arguments of the model, or if the position arrays cannot be broadcast to a common shape.

        See Also
        --------
        eval : calculate the fitted model at given positions.
        derive : calculate a quantity derived from the fitted parameters with its uncertainty.

        Notes
        -----
        The standard deviation is calculated with the linear propagation of the covariance matrix of
        the parameters, with the derivatives of the model over the parameters calculated numerically.
        The parameters which were not varied or which ended on a limit do not contribute to it.

        Examples
        --------
        Calculate the fitted model of a profile and its standard deviation on a fine grid of positions,
        to plot the fitted curve with its uncertainty band.

        >>> posFine = numpy.linspace(-20, 20, 401)
        >>> model, modelStd = result.eval(posFine), result.evalStd(posFine)
        >>> matplotlib.pyplot.plot(posFine, model)
        >>> matplotlib.pyplot.fill_between(posFine, model - modelStd, model + modelStd, alpha=0.3)
        """
        import numpy as np

        posArrs, shape, img = self._getPositions(pos)
        posPoints = [np.broadcast_to(posArr, shape).reshape(-1) for posArr in posArrs]
        for posPoint in posPoints:
            posPoint.setflags(write=False)
        std = self._getStd(lambda values: self._model.evalPoints(posPoints, values), list(self.params))
        return self._toInputFormat(np.array(np.broadcast_to(std, (int(np.prod(shape, dtype=int)),))).reshape(shape), img)

    def derive(self, func: Callable[..., Any]) -> tuple[float, float] | tuple[NDArray, NDArray]:
        """Calculate a quantity derived from the fitted parameters with its uncertainty.

        The method calculates the value of a function of the fitted parameters,
        e.g. the full width at half maximum from the sigma of a Gaussian or a ratio
        of two parameters, and its uncertainty (one standard deviation), which follows
        from the uncertainties of the parameters and the correlations between them.

        Parameters
        ----------
        func : callable
            Function calculating the quantity from the parameters. Its arguments must be named
            as the parameters of the fitted model, and it can take any subset of them,
            e.g. lambda sigma: 2.355 * sigma. It must return a number or an array of numbers.

        Returns
        -------
        tuple
            The value of the quantity and its uncertainty, as two floats or, when `func` returns
            an array, as two float64 numpy arrays of the shape of the returned array. The uncertainty is NaN
            when the uncertainties of the parameters could not be calculated (`covar` is None).

        Raises
        ------
        TypeError
            If `func` is not callable, its arguments cannot be recognised or it does not return numbers.
        ValueError
            If an argument of `func` is not a parameter of the fitted model.

        See Also
        --------
        evalStd : calculate the standard deviation of the fitted model at given positions.

        Notes
        -----
        The uncertainty is calculated with the linear propagation of the covariance matrix of
        the parameters, with the derivatives of `func` over the parameters calculated numerically.
        It is a good estimate when `func` is close to linear within the uncertainties of the parameters.
        The parameters which were not varied or which ended on a limit do not contribute to it.

        Examples
        --------
        The full width at half maximum of a fitted Gaussian with its uncertainty.

        >>> result.derive(lambda sigma: 2.355 * sigma)
        (5.876487797286922, 0.0365737380390084)

        The ratio of the two widths of a fitted 2D Gaussian. The correlation between the two
        parameters is taken into account.

        >>> ratio, ratioError = result.derive(lambda sigmaX, sigmaY: sigmaX / sigmaY)
        """
        import inspect
        import numpy as np

        if not callable(func):
            raiseLogged(TypeError(f"The parameter 'func' must be callable. The object of type '{type(func)}' was given."))
        try:
            arguments = list(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):
            arguments = None
        if arguments is None or any(argument.kind in [inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD] for argument in arguments):
            raiseLogged(TypeError(f"The arguments of the function '{func}' cannot be recognised. Use a function with explicitly named arguments, named as the parameters of the fitted model."))
        names = [argument.name for argument in arguments]
        namesUnknown = [name for name in names if name not in self.params]
        if namesUnknown:
            raiseLogged(ValueError(f"The argument(s) {namesUnknown} of the function are not parameters of the fitted model. The parameters of the fitted model are {list(self.params)}."))

        def _function(values: dict[str, float]) -> NDArray:
            quantity = np.asarray(func(**{name: values[name] for name in names}))
            if quantity.dtype.kind not in "iuf":
                raiseLogged(TypeError(f"The function must return a number or an array of real numbers but it returned an object of type '{type(quantity)}' with elements of type '{quantity.dtype}'."))
            return quantity.astype(np.float64)

        value = _function(self.bestValues)
        uncertainty = np.array(np.broadcast_to(self._getStd(lambda values: _function(values).reshape(-1), names), (value.size,))).reshape(value.shape)
        return (float(value), float(uncertainty)) if value.ndim == 0 else (value, uncertainty)

    def report(self) -> str:
        """Get a summary of the fit as a text.

        The method prepares a readable summary of the fit: how the fit ended, the number
        of the data points, the chi-square statistics, the fitted values of the parameters with
        their uncertainties, start values and limits, and the correlations between the parameters.
        The same text is logged by the `fit` function called with `displayInfo` equal to True.

        Returns
        -------
        str
            The summary of the fit. The lines after the first one are indented with tabulators, as in the other
            summaries displayed by FREDtools. Only the correlations with the absolute value of at least 0.1 are listed.

        Examples
        --------
        >>> print(result.report())
        Fit of the model function 'gauss' with the method 'trf': converged
                message:              `ftol` termination condition is satisfied.
                data points used/all: 81/81
                varied parameters:    3
                model evaluations:    29
                chi-square:           0.673
                reduced chi-square:   0.008629
                parameters:
                        amplitude = 7.09689 +/- 0.0383 (0.54%), start value 5
                        center    = 1.51582 +/- 0.0155 (1%), start value 0
                        sigma     = 2.49532 +/- 0.0155 (0.62%), start value 4, limits [1e-06, inf]
                correlations:
                        amplitude, sigma = -0.577
        """
        import numpy as np

        funcName = getattr(self.func, "__name__", type(self.func).__name__)
        strReport = [f"Fit of the model function '{funcName}' with the method '{self.method}': " + ("converged" if self.success else "NOT converged"),
                     f"message:              {self.message}",
                     f"data points used/all: {self.nData}/{self._dataArr.size}",
                     f"varied parameters:    {self.nVarys}",
                     f"model evaluations:    {self.nFev}",
                     f"chi-square:           {self.chiSquare:.4g}",
                     f"reduced chi-square:   {self.redChiSquare:.4g}",
                     "parameters:"]
        nameWidth = max(len(name) for name in self.params)
        for name, param in self.params.items():
            strParam = f"\t{name:<{nameWidth}} = {param.value:.6g}"
            if not param.vary:
                strParam += " (fixed)"
            elif param.atLimit:
                strParam += f" (at the {'lower' if abs(param.value - param.min) <= abs(param.max - param.value) else 'upper'} limit)"
            elif np.isnan(param.stderr):
                strParam += " (uncertainty not calculated)"
            else:
                strParam += f" +/- {param.stderr:.3g}" + (f" ({abs(param.stderr / param.value) * 100:.2g}%)" if param.value != 0 else "")
            if param.vary:
                strParam += f", start value {param.initValue:.6g}"
                if np.isfinite(param.min) or np.isfinite(param.max):
                    strParam += f", limits [{param.min:.6g}, {param.max:.6g}]"
            strReport.append(strParam)
        if self.correl is not None:
            correlations = [(self.varNames[idx1], self.varNames[idx2], self.correl[idx1, idx2]) for idx1 in range(self.nVarys) for idx2 in range(idx1 + 1, self.nVarys)]
            correlations = sorted([correlation for correlation in correlations if np.isfinite(correlation[2]) and abs(correlation[2]) >= 0.1], key=lambda correlation: -abs(correlation[2]))
            if correlations:
                strReport.append("correlations:")
                pairWidth = max(len(f"{name1}, {name2}") for name1, name2, _ in correlations)
                strReport.extend([f"\t{name1 + ', ' + name2:<{pairWidth}} = {correlation:.3f}" for name1, name2, correlation in correlations])
        return "\n\t".join(strReport)

    def _getPositions(self, pos: Any) -> tuple[Sequence[NDArray], tuple[int, ...], SITKImage | None]:
        """Get the position arrays, the shape to which they are broadcast and the image defining the output format (or None for an array),
        for the positions given as None (the data points), as arrays or as a SimpleITK image."""
        import numpy as np
        import fredtools as ft

        if pos is None:
            return self._posArrs, self._dataArr.shape, self._img

        if ft._imgTypeChecker.isSITK(pos):
            imgPos = cast(SITKImage, pos)
            if imgPos.GetDimension() != self._model.posNo:
                raiseLogged(ValueError(f"The image of dimension {imgPos.GetDimension()} was given but the model function has {self._model.posNo} position argument(s)."))
            return ft.getVoxelCentersGrid(imgPos), imgPos.GetSize()[::-1], imgPos

        posArrs = _getPosArrs(pos, self._model.posNo)
        try:
            shape = np.broadcast_shapes(*[posArr.shape for posArr in posArrs])
        except ValueError:
            shape = None
        if shape is None:
            raiseLogged(ValueError(f"The position arrays of shapes {[posArr.shape for posArr in posArrs]} cannot be broadcast to a common shape."))
        return posArrs, shape, None

    def _getStd(self, function: Callable[[dict[str, float]], NDArray], names: Sequence[str]) -> NDArray:
        """Calculate the standard deviation of a function of the parameters `names`, returning a one-dimensional array, with the linear
        propagation of the covariance matrix. Only the varied parameters which did not end on a limit contribute to the uncertainty.
        A single NaN is returned when the covariance matrix is not available, and a single zero when no parameter contributes."""
        import numpy as np

        if self.covar is None:
            return np.array(np.nan)
        namesFree = [name for name in self.varNames if name in names and not self.params[name].atLimit]
        if not namesFree:
            return np.array(0.0)
        idxFree = [self.varNames.index(name) for name in namesFree]
        covarFree = self.covar[np.ix_(idxFree, idxFree)]
        valuesBest = self.bestValues
        jacobian, _ = _getJacobian(lambda valuesFree: function({**valuesBest, **dict(zip(namesFree, [float(value) for value in valuesFree]))}),
                                   np.array([valuesBest[name] for name in namesFree]),
                                   np.array([self.params[name].min for name in namesFree], dtype=np.float64), np.array([self.params[name].max for name in namesFree], dtype=np.float64), central=True, relative=self._stepRelative)
        # variance as J C J^T for each element of the function result (a negative value can result only from rounding errors)
        return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", jacobian, covarFree, jacobian), 0, None))


def _getData(data: Any, pos: Any, mask: Any, dataRange: Any, dataError: Any) -> dict[str, Any]:
    """Validate and convert the data, the positions, the mask, the range of the data values and the uncertainties of the data given
    as arrays or as SimpleITK images, and find the data points to be used.

    A dictionary is returned with: img (the data image or None for an array), dataArr (float64 array of the data), posArrs (tuple of position
    arrays which can be broadcast to the shape of the data), errorArr (float64 array of the uncertainties of the shape of the data, or None),
    usedArr (boolean array of the data points to be used), dataGiven, posGiven and errorGiven (the data, the positions and the uncertainties of the data
    in the form to be stored in the fit result).
    """
    import numpy as np
    import SimpleITK as sitk
    import fredtools as ft

    # ---------- data, positions, mask and uncertainties of the data ----------
    img: SITKImage | None = None
    if ft._imgTypeChecker.isSITK(data):
        img = cast(SITKImage, data)
        if ft._imgTypeChecker.isSITK_vector(img) or ("label" in img.GetPixelIDTypeAsString()):
            raiseLogged(TypeError(f"Only scalar images are supported. The image of type '{img.GetPixelIDTypeAsString()}' was given."))
        if pos is not None:
            raiseLogged(ValueError("The parameter 'pos' must be None when the data is a SimpleITK image, because the positions are the voxel centers of the image."))
        dataArr = sitk.GetArrayFromImage(img).astype(np.float64)
        posArrs = ft.getVoxelCentersGrid(img)
        dataGiven: Any = img
        posGiven: Any = None
        errorGiven: Any = dataError

        maskArr = None
        if mask is not None:
            if not ft._imgTypeChecker.isSITK(mask):
                raiseLogged(TypeError(f"The mask must be a SimpleITK image when the data is a SimpleITK image but an object of type '{type(mask)}' was given."))
            imgMask = cast(SITKImage, mask)
            # a binary mask of any dimension (the statistics filter used by the checker of binary masks does not work for 4D images)
            maskArr = None if ("vector" in imgMask.GetPixelIDTypeAsString() or "label" in imgMask.GetPixelIDTypeAsString()) else sitk.GetArrayFromImage(imgMask)
            if maskArr is None or imgMask.GetPixelID() != sitk.sitkUInt8 or not np.all((maskArr == 0) | (maskArr == 1)):
                raiseLogged(TypeError("The mask image must describe a binary mask, i.e. it must be of type '8-bit unsigned integer' and contain only voxels with values 0 or 1."))
            if not ft.compareImgFoR(img, imgMask):
                raiseLogged(ValueError("The mask must have the same frame of reference (size, origin, spacing and direction) as the data image."))
            maskArr = maskArr.astype(bool)

        errorArr = None
        if dataError is not None:
            if ft._imgTypeChecker.isSITK(dataError):
                imgError = cast(SITKImage, dataError)
                if ft._imgTypeChecker.isSITK_vector(imgError) or ("label" in imgError.GetPixelIDTypeAsString()):
                    raiseLogged(TypeError(f"Only scalar images are supported as the data uncertainties. The image of type '{imgError.GetPixelIDTypeAsString()}' was given."))
                if not ft.compareImgFoR(img, imgError):
                    raiseLogged(ValueError("The image of the data uncertainties must have the same frame of reference (size, origin, spacing and direction) as the data image."))
                errorArr = sitk.GetArrayFromImage(imgError).astype(np.float64)
            elif isinstance(dataError, (int, float, np.integer, np.floating)) and not isinstance(dataError, (bool, np.bool_)):
                errorArr = np.full(dataArr.shape, float(dataError))
                errorGiven = float(dataError)
            else:
                raiseLogged(TypeError(f"The data uncertainties must be a number or a SimpleITK image when the data is a SimpleITK image but an object of type '{type(dataError)}' was given."))
    else:
        for argumentName, argument in {"mask": mask, "dataError": dataError}.items():
            if ft._imgTypeChecker.isSITK(argument):
                raiseLogged(TypeError(f"The parameter '{argumentName}' cannot be a SimpleITK image when the data is an array."))
        dataArr = _getFloatArr(data, "data (or a SimpleITK image)")
        if dataArr.ndim == 0 or dataArr.size == 0:
            raiseLogged(ValueError(f"The data must be an array with at least one dimension and one element but an array of shape {dataArr.shape} was given."))
        if pos is None:
            raiseLogged(ValueError("The parameter 'pos' with the positions of the data points is required when the data is an array."))
        posArrs = _getPosArrs(pos)
        for posArr in posArrs:
            try:
                np.broadcast_to(posArr, dataArr.shape)
            except ValueError:
                raiseLogged(ValueError(f"The position array of shape {posArr.shape} cannot be broadcast to the shape of the data {dataArr.shape}. Several position arrays must be given as a tuple."))
        dataGiven = dataArr
        posGiven = posArrs if isinstance(pos, tuple) else posArrs[0]
        errorGiven = None

        maskArr = None
        if mask is not None:
            maskArr = np.asarray(mask)
            if maskArr.dtype != bool:
                if not (np.issubdtype(maskArr.dtype, np.number) and np.all((maskArr == 0) | (maskArr == 1))):
                    raiseLogged(TypeError("The mask must be a boolean array or an array with values 0 and 1 only."))
                maskArr = maskArr.astype(bool)
            if maskArr.shape != dataArr.shape:
                raiseLogged(ValueError(f"The mask of shape {maskArr.shape} must have the same shape as the data {dataArr.shape}."))

        errorArr = None
        if dataError is not None:
            errorArr = _getFloatArr(dataError, "data uncertainties (or a single number)")
            errorGiven = float(errorArr) if errorArr.ndim == 0 else errorArr
            try:
                errorArr = np.array(np.broadcast_to(errorArr, dataArr.shape))
            except ValueError:
                raiseLogged(ValueError(f"The data uncertainties of shape {errorArr.shape} must be a single number or an array of the shape of the data {dataArr.shape}."))

    rangeMin, rangeMax = None, None
    if dataRange is not None:
        try:
            rangeMin, rangeMax = dataRange
            rangeMin = None if rangeMin is None else float(rangeMin)
            rangeMax = None if rangeMax is None else float(rangeMax)
        except (TypeError, ValueError):
            raiseLogged(ValueError(f"The parameter 'dataRange' must be a sequence of two values (min, max), each a number or None, but '{dataRange}' was given."))
        if (rangeMin is not None and np.isnan(rangeMin)) or (rangeMax is not None and np.isnan(rangeMax)) or (rangeMin is not None and rangeMax is not None and rangeMin > rangeMax):
            raiseLogged(ValueError(f"The parameter 'dataRange' must be (min, max) with min not larger than max but '{dataRange}' was given."))

    # ---------- data points used in the fit ----------
    usedArr = np.isfinite(dataArr)
    if img is None:
        for posArr in posArrs:
            usedArr &= np.isfinite(np.broadcast_to(posArr, dataArr.shape))
    if maskArr is not None:
        usedArr &= maskArr
    with np.errstate(invalid="ignore"):
        if rangeMin is not None:
            usedArr &= dataArr >= rangeMin
        if rangeMax is not None:
            usedArr &= dataArr <= rangeMax
        if errorArr is not None:
            errorNotPositive = usedArr & np.isfinite(errorArr) & (errorArr <= 0)
            if errorNotPositive.any():
                _logger.warning(f"{int(errorNotPositive.sum())} data point(s) with zero or negative uncertainty were excluded from the fit.")
            usedArr &= np.isfinite(errorArr) & (errorArr > 0)

    return {"img": img, "dataArr": dataArr, "posArrs": posArrs, "errorArr": errorArr, "usedArr": usedArr, "dataGiven": dataGiven, "posGiven": posGiven, "errorGiven": errorGiven}


def fit(func: Callable[..., Any], data: ArrayLike | SITKImage, pos: ArrayLike | tuple[ArrayLike, ...] | None = None, params: Mapping[str, Numeric | fitParam] | None = None,
        mask: ArrayLike | SITKImage | None = None, dataRange: Sequence[Numeric | None] | None = None, dataError: Numeric | ArrayLike | SITKImage | None = None,
        absoluteError: bool = False, solverOptions: dict[str, Any] | None = None, displayInfo: bool = False) -> fitResult:
    """Fit a model function to data.

    The function fits a model function, defined by the user as an ordinary python
    function, to data of any dimension with the least squares method, i.e. it searches
    for the values of the model parameters giving the smallest sum of the squared
    differences between the data and the model. The data can be given as a numpy array
    with the positions of the data points, or as a SimpleITK image, for which the
    positions are the physical positions of the voxel centers. Data points can be
    excluded from the fit with a mask, with a range of the data values, or by setting
    them to NaN. The parameters can be limited or fixed. The fit result holds the fitted
    values of the parameters with their uncertainties, the statistics of the fit,
    and the fitted model in the format of the input data.

    Parameters
    ----------
    func : callable
        Model function in the form func(x, y, ..., parameterA, parameterB, ...). The first
        N arguments are the positions and all the following arguments are the parameters
        of the model, where N is the number of the position arrays given in `pos` or
        the dimension of the image. The function is always called with one-dimensional
        float64 numpy arrays of the same length as the positions (one element for each
        point) and with numbers as the parameters, and must return an array with one value
        for each point (or a single number for all the points). The position arrays are
        read-only, therefore, the function must not modify them in place.
    data : array_like or SimpleITK Image
        Data to be fitted: an array of any shape or a SimpleITK image of a scalar pixel type.
        The masked elements of a numpy masked array are not used.
    pos : array_like or tuple of array_like, optional
        Positions of the data points. It is required when `data` is an array, in the form
        of a single array for a model of a single position argument, or of a tuple of N
        arrays for a model of N position arguments. Each array must be of the shape
        of `data` or of a shape that can be broadcast to it (see e.g. `numpy.meshgrid`).
        It must be None when `data` is a SimpleITK image: the positions are then the physical
        positions of the voxel centers (see `getVoxelCentersGrid`), and N is always equal to
        the image dimension, e.g. a model function of a 3D image is func(x, y, z, ...). (def. None)
    params : dict, optional
        Dictionary of the parameter names and their start values, given as numbers
        or as `fitParam` objects with the start value, the limits and the flag telling
        if the parameter is varied. A parameter not present in the dictionary takes
        the default value defined in the signature of `func` as the start value. (def. None)
    mask : array_like or SimpleITK Image, optional
        Mask of the data points to be used in the fit. When `data` is an array, it is a boolean
        array of the shape of `data` (True for the points to be used). When `data` is a SimpleITK
        image, it is a SimpleITK image describing a binary mask with the same frame of reference
        as `data`. (def. None)
    dataRange : sequence of two scalars or None, optional
        Range (min, max) of the data values to be used in the fit: only the data points with
        the values between min and max, including both, are used. None can be given for min or
        max to not limit the range from this side. (def. None)
    dataError : scalar, array_like or SimpleITK Image, optional
        Uncertainties (standard deviations) of the data points, given as a single number
        for all the points or, when `data` is an array, as an array of the shape of `data` or, when `data`
        is a SimpleITK image, as a SimpleITK image with the same frame of reference as `data`. The points
        with smaller uncertainties have more influence on the fit. If None, all the data
        points have the same influence. (def. None)
    absoluteError : bool, optional
        Determine the meaning of `dataError`. If False, they are relative weights only:
        the uncertainties of the parameters are scaled by the scatter of the data around the
        fitted model and do not depend on the overall scale of `dataError`. If True, they are
        the real standard deviations of the data and the uncertainties of the parameters
        follow from them directly. (def. False)
    solverOptions : dict, optional
        Additional options given to `scipy.optimize.least_squares`, e.g. {"max_nfev": 1000}
        to change the maximum number of the solver steps or {"loss": "soft_l1", "method": "trf"}
        for a fit less sensitive to outliers. The options 'fun', 'x0', 'bounds', 'args' and 'kwargs'
        cannot be given. See Notes for the options set by the function. (def. None)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    fitResult
        An object of the `fitResult` class with the results of the fit.

    Raises
    ------
    TypeError
        If `func` is not callable or its arguments cannot be recognised (e.g. it takes
        a variable number of arguments), if `data` is a vector or a label SimpleITK image, if the mask
        image is not a binary mask, or if `data`, `pos`, `params`, `mask`, `dataError` or `solverOptions`
        are of a wrong type (e.g. not numbers, or an array given with an image or an image given
        with an array).
    ValueError
        If `data` is empty or is a single number, if `pos` is missing for an array, is given for an image,
        or cannot be broadcast to the shape of the data, if the number of the positions and the parameters
        does not match the arguments of `func`, if a parameter is unknown, has no start value, has a start
        value which is not finite or is outside the limits, or has the lower limit not smaller than the upper
        limit, if no parameter is varied, if `mask` or `dataError` do not match the shape or the frame
        of reference of `data`, if `dataRange` is not a pair (min, max), if `absoluteError` is True without
        `dataError`, if an option in `solverOptions` is not recognised or not allowed (also the method 'lm'
        for parameters with limits and the option 'jac' equal to 'cs'), if the number of the used data points
        is not larger than the number of the varied parameters, or if the model function returns values
        of a wrong shape or non-finite values for the start values of the parameters.
    Exception
        Any error raised by the model function for the start values of the parameters.

    See Also
    --------
    fitParam : parameter of a model function.
    fitResult : result of a fit.
    getVoxelCentersGrid : get physical positions of voxel centers as a grid.
    scipy.optimize.least_squares : the solver used by the function.

    Notes
    -----
    **Excluded data points.** The following data points are not used in the fit: the points
    outside the `mask`, the points with the data values outside the `dataRange`, the points with
    non-finite data values or positions (NaN or infinite), the points with a non-finite, zero or
    negative `dataError`, and the masked elements when the data, the positions or `dataError` are
    numpy masked arrays. They are removed from the data before the fit, therefore, they are not
    counted in the number of data points and do not influence the uncertainties of the parameters.
    The fitted model (`bestFit` of the result) is nevertheless calculated for all the data points,
    and `usedMask` of the result shows which points were used.

    **Algorithm.** The fit is made with `scipy.optimize.least_squares`. If no varied parameter has
    a limit, the Levenberg-Marquardt algorithm of MINPACK is used (method 'lm'). Otherwise,
    the Trust Region Reflective algorithm is used (method 'trf'), which keeps the parameters inside
    the limits during the whole fit. The derivatives of the model over the parameters are calculated
    numerically, with a step of about 1.5e-8 of the parameter value, but not smaller than 1.5e-8.
    The step is enlarged when the model does not change measurably for it, e.g. for a parameter
    starting from zero in data of very large values. The same steps are used for the uncertainties.
    Therefore, the parameters on which the model depends non-linearly should not be smaller than
    about 1e-6 (e.g. a width should not be given as 1e-9 m but as 1 nm). For smaller parameters,
    steps relative to the parameter values can be requested with `solverOptions`, e.g. {"diff_step": 1e-8}.
    The algorithm, its tolerances and the calculation of the derivatives can be changed with `solverOptions`.

    **Uncertainties.** The uncertainties of the parameters (`stderr`) are one standard deviation,
    calculated from the covariance matrix of the varied parameters. Without `dataError` or with
    `absoluteError` equal to False, the covariance matrix is scaled by the reduced chi-square
    of the fit, i.e. the uncertainties of the data are estimated from the scatter of the data
    around the fitted model. With `absoluteError` equal to True, it is not scaled. A parameter which
    ended on its limit has no uncertainty (NaN) and is marked with `atLimit`. A parameter is taken
    as ended on a limit when it is closer to the limit than a tenth of its uncertainty (calculated
    for the other parameters kept fixed) and the fit without the limit would go beyond it.
    The uncertainties of the other parameters are then calculated as if it was fixed at the limit. If the data do not determine all the parameters
    (e.g. the rotation of a round spot), no uncertainties are given and a warning is logged.

    **No convergence.** If the fit does not converge, e.g. the maximum number of the solver steps
    is reached or the model function raises an error during the fit, no error is raised: a warning
    is logged and the result has `success` equal to False, with the best values of the parameters
    found so far and without uncertainties. Parameter values for which the model function returns
    non-finite values (e.g. outside the domain of a square root or a logarithm) are not accepted
    by the solver, which then tries a smaller step, so the fit goes on.

    **Solver options.** The function sets some options of `scipy.optimize.least_squares` differently
    from its defaults, unless they are given in `solverOptions`: the parameters are scaled with
    `x_scale` equal to 'jac', and with the methods 'trf' and 'dogbox' the fit is not ended by the tolerance
    of the gradient (`gtol` equal to None), because this tolerance is absolute and would stop the fit of
    data of very small values at the start values. The option `max_nfev` limits the number of the solver
    steps, and the model function is calculated more often, also for the derivatives. The derivatives
    are calculated by SciPy, and not by this function, when the option `jac` ('2-point', '3-point' or
    a function) or the option `diff_step` is given. A function given as `jac` takes an array with the values
    of the varied parameters, in the order of `varNames` of the result, and must return the derivatives
    of the residuals over these parameters, as an array of the shape (number of the used data points,
    number of the varied parameters), where the residuals are the model minus the data for the used
    data points, divided by `dataError` when it is given. A `loss` other than 'linear' needs the method
    'trf' or 'dogbox', and the uncertainties of the parameters are then not corrected for the smaller
    influence of the outliers.

    **Memory.** The data, the positions and `dataError` given as arrays are copied, so the result does
    not change when they are changed after the fit. The model function is calculated for the used
    data points only, but the derivatives need an array of the number of the used points times
    the number of the varied parameters (and a few times more with limits), which can be gigabytes
    for an image of tens of millions of voxels.

    Examples
    --------
    Fit a Gaussian to a profile given as arrays of positions and values, with the center fixed to zero
    and with the sigma limited to positive values.

    >>> def gauss(x, amplitude, center, sigma):
    ...     return amplitude * numpy.exp(-(x - center)**2 / (2 * sigma**2))
    >>> result = fredtools.fit(gauss, vec, pos, params={"amplitude": vec.max(),
    ...                                                 "center": fredtools.fitParam(0, vary=False),
    ...                                                 "sigma": fredtools.fitParam(3, min=1E-6)})
    >>> result.bestValues
    {'amplitude': 7.056627306323629, 'center': 0.0, 'sigma': 2.5089330349459655}
    >>> result.params["sigma"]
    fitParam(value=2.5089330349459655, stderr=0.01597807978481477, initValue=3.0, min=1e-06, max=inf, vary=True)
    >>> result.bestFit.shape == vec.shape
    True

    Fit a 2D Gaussian to a 2D SimpleITK image, using only the voxels with the values above half
    of the maximum. The positions are taken from the image and the fitted model is an image.

    >>> def gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY):
    ...     return amplitude * numpy.exp(-(x - centerX)**2 / (2 * sigmaX**2) - (y - centerY)**2 / (2 * sigmaY**2))
    >>> valueMax = fredtools.getStatistics(img).GetMaximum()
    >>> result = fredtools.fit(gauss2D, img, dataRange=(0.5 * valueMax, None),
    ...                        params={"amplitude": valueMax, "centerX": 0, "centerY": 0,
    ...                                "sigmaX": fredtools.fitParam(3, min=1E-6),
    ...                                "sigmaY": fredtools.fitParam(3, min=1E-6)})
    >>> imgModel = result.bestFit
    >>> imgUsed = result.usedMask

    Fit a plane-like function a + b*x + c*y + d*z to a 3D array, with the positions
    given by the vectors of the x, y and z coordinates of the array axes.

    >>> X, Y, Z = numpy.meshgrid(xs, ys, zs, indexing="ij", sparse=True)
    >>> result = fredtools.fit(lambda x, y, z, a, b, c, d: a + b * x + c * y + d * z,
    ...                        arr, (X, Y, Z), params={"a": 0, "b": 1, "c": 1, "d": 1})
    """
    import numpy as np
    from scipy.optimize import least_squares
    import inspect

    model = _model(func)

    # ---------- data, positions, mask, uncertainties of the data and the data points used in the fit ----------
    if absoluteError and dataError is None:
        raiseLogged(ValueError("The parameter 'absoluteError' can be True only when the uncertainties of the data are given with 'dataError'."))
    dataPrepared = _getData(data, pos, mask, dataRange, dataError)
    img, dataArr, posArrs, errorArr, usedArr = dataPrepared["img"], dataPrepared["dataArr"], dataPrepared["posArrs"], dataPrepared["errorArr"], dataPrepared["usedArr"]
    dataGiven, posGiven, errorGiven = dataPrepared["dataGiven"], dataPrepared["posGiven"], dataPrepared["errorGiven"]
    dataNo = int(usedArr.sum())

    # ---------- parameters ----------
    posReason = f"the data is a {len(posArrs)}D image" if img is not None else f"{len(posArrs)} position array(s) were given"
    model.setPosNo(len(posArrs), posReason)
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raiseLogged(TypeError(f"The parameter 'params' must be a dictionary of the parameter names and their start values or fitParam objects but an object of type '{type(params)}' was given."))
    paramNamesUnknown = [name for name in params if name not in model.paramNames]
    if paramNamesUnknown:
        raiseLogged(ValueError(f"The parameter(s) {paramNamesUnknown} are not parameters of the model function. The first {model.posNo} argument(s) {model.posNames} of the model function "
                               f"are taken as the positions, because {posReason}, and its parameters are {model.paramNames}."))
    paramDefaults = model.getParamDefaults()
    fitParams: dict[str, fitParam] = {}
    for name in model.paramNames:
        if name not in params and name not in paramDefaults:
            raiseLogged(ValueError(f"The start value of the parameter '{name}' is missing. Give it in 'params' or as a default value of the argument of the model function. "
                                   f"The first {model.posNo} argument(s) {model.posNames} of the model function are taken as the positions, because {posReason}, and its parameters are {model.paramNames}."))
        param: Any = params[name] if name in params else paramDefaults[name]
        if not isinstance(param, fitParam):
            if isinstance(param, (bool, np.bool_)) or not isinstance(param, (int, float, np.integer, np.floating)):
                raiseLogged(TypeError(f"The parameter '{name}' must be given as a number or a fitParam object but '{param}' of type '{type(param)}' was given."))
            param = fitParam(param)
        fitParams[name] = param._copyValidated(name)
        fitParams[name].initValue = float(fitParams[name].value)
    varNames = tuple(name for name, param in fitParams.items() if param.vary)
    varNo = len(varNames)
    if varNo == 0:
        raiseLogged(ValueError("At least one parameter must be varied in the fit."))
    if dataNo <= varNo:
        raiseLogged(ValueError(f"The number of the data points used in the fit ({dataNo}) must be larger than the number of the varied parameters ({varNo})."))

    # ---------- residuals of the used data points ----------
    posUsed = [np.broadcast_to(posArr, dataArr.shape)[usedArr] for posArr in posArrs]
    dataUsed = dataArr[usedArr]
    errorUsed = None if errorArr is None else errorArr[usedArr]
    valuesFixed = {name: param.value for name, param in fitParams.items() if not param.vary}
    for posArr in posUsed:
        posArr.setflags(write=False)  # the same arrays are given to the model function at every call, so it must not change them
    dataNorm = float(np.linalg.norm(dataUsed if errorUsed is None else dataUsed / errorUsed))  # scale of the rounding errors of the residuals
    state: dict[str, Any] = {"fevNo": 0, "bestChiSquare": np.inf, "bestValues": None, "lastValues": None, "lastResidual": None, "fitting": False}

    def residual(valuesVaried: NDArray, track: bool = True) -> NDArray:
        # the residuals for the last values are reused, when the solver asks for the derivatives after the residuals
        # (copies are returned, because the solver can modify the residuals in place)
        if state["lastValues"] is not None and np.array_equal(valuesVaried, state["lastValues"]):
            return state["lastResidual"].copy()
        values = {**valuesFixed, **dict(zip(varNames, [float(value) for value in valuesVaried]))}
        state["fevNo"] += 1
        if state["fitting"]:
            # an error raised by the model during the fit ends the fit without raising the error (non-finite values of the model
            # are given to the solver, which does not accept such a step)
            try:
                modelUsed = model.evalPoints(posUsed, values)
            except Exception as error:
                raise _modelEvaluationError(f"The model function raised the error '{type(error).__name__}: {error}' for the parameter values {values}.")
        else:
            modelUsed = model.evalPoints(posUsed, values)
        with np.errstate(over="ignore", invalid="ignore"):
            residualValues = modelUsed - dataUsed
            if errorUsed is not None:
                residualValues = residualValues / errorUsed
            chiSquareValues = float(np.sum(residualValues**2))
        if track and np.isfinite(chiSquareValues) and chiSquareValues < state["bestChiSquare"]:
            state["bestChiSquare"], state["bestValues"] = chiSquareValues, np.array(valuesVaried, dtype=np.float64)
        state["lastValues"], state["lastResidual"] = np.array(valuesVaried, dtype=np.float64), residualValues
        return residualValues.copy()

    valuesStart = np.array([fitParams[name].value for name in varNames], dtype=np.float64)
    lower = np.array([fitParams[name].min for name in varNames], dtype=np.float64)
    upper = np.array([fitParams[name].max for name in varNames], dtype=np.float64)
    state["bestValues"] = valuesStart.copy()
    if not np.all(np.isfinite(residual(valuesStart))):
        raiseLogged(ValueError(f"The model function returns non-finite values for the start values of the parameters {dict(zip(model.paramNames, [param.value for param in fitParams.values()]))}."))

    # ---------- fit ----------
    if solverOptions is None:
        solverOptions = {}
    if not isinstance(solverOptions, dict):
        raiseLogged(TypeError(f"The parameter 'solverOptions' must be a dictionary but an object of type '{type(solverOptions)}' was given."))
    solverArguments = inspect.signature(least_squares).parameters
    for name in solverOptions:
        if name not in solverArguments or name in ["fun", "x0", "bounds", "args", "kwargs"]:
            raiseLogged(ValueError(f"The option '{name}' in 'solverOptions' is not recognised or not allowed. The limits of the parameters are given in 'params'."))
    options = dict(solverOptions)
    isLimited = bool(np.any(np.isfinite(lower)) or np.any(np.isfinite(upper)))
    method = options.pop("method", "trf" if isLimited else "lm")
    if options.get("jac", None) == "cs":
        raiseLogged(ValueError("The option 'jac' equal to 'cs' (complex step) is not supported. Use '2-point', '3-point' or a function."))
    if method not in ["lm", "trf", "dogbox"]:
        raiseLogged(ValueError(f"The method '{method}' is not recognised. Only 'lm', 'trf' and 'dogbox' are available."))
    if method == "lm" and isLimited:
        raiseLogged(ValueError("The method 'lm' cannot be used for parameters with limits. Use the method 'trf' or 'dogbox', or remove the limits."))
    # the same scaling of the parameters and the same calculation of the derivatives for every version of SciPy
    options.setdefault("x_scale", "jac")
    isJacobianOwn = ("jac" not in options) and ("diff_step" not in options)
    if isJacobianOwn:
        options["jac"] = lambda valuesVaried: _getJacobian(lambda valuesProbe: residual(valuesProbe, track=False), valuesVaried, lower, upper, noiseNorm=dataNorm)[0]
    if method != "lm":
        options["bounds"] = (lower, upper)
        # the default tolerance of the gradient is absolute, which stops the fit at the start values for data of small values (e.g. 1E-10)
        options.setdefault("gtol", None)

    solverResult = None
    state["fitting"] = True
    try:
        solverResult = least_squares(residual, valuesStart, method=method, **options)
        valuesBest = np.array(solverResult.x, dtype=np.float64)
        success = bool(solverResult.status > 0)
        message = str(solverResult.message)
        if not np.all(np.isfinite(residual(valuesBest, track=False))):
            valuesBest, success, message = state["bestValues"], False, "The fit ended at parameter values for which the model function returns non-finite values."
    except _modelEvaluationError as error:
        valuesBest = state["bestValues"]
        success = False
        message = str(error)
    finally:
        state["fitting"] = False
    fevNo = state["fevNo"]

    # ---------- statistics ----------
    state["lastValues"] = None
    residualBest = residual(valuesBest)
    chiSquare = float(np.sum(residualBest**2))
    freeNo = dataNo - varNo
    redChiSquare = chiSquare / freeNo
    for name, value in zip(varNames, valuesBest):
        fitParams[name].value = float(value)
    for param in fitParams.values():
        param.stderr = float("nan") if param.vary else 0.0

    # ---------- uncertainties ----------
    covar, correl = None, None
    if not success:
        _logger.warning(f"The fit did not converge: {message} The uncertainties of the parameters are not calculated.")
    else:
        # derivatives of the residuals over the parameters at the solution
        jacobianNoise = np.zeros(varNo)
        try:
            if isJacobianOwn:
                jacobian, steps = _getJacobian(lambda valuesProbe: residual(valuesProbe, track=False), valuesBest, lower, upper, central=True, noiseNorm=dataNorm)
                # level of the rounding errors of the numerical derivatives: derivatives not larger than that mean no dependence on the parameter
                modelScaled = residualBest + (dataUsed if errorUsed is None else dataUsed / errorUsed)
                jacobianNoise = 100 * np.finfo(np.float64).eps * np.linalg.norm(modelScaled) / steps
            else:
                jacobian: Any = getattr(solverResult, "jac")
                jacobian = np.asarray(jacobian.toarray() if hasattr(jacobian, "toarray") else jacobian, dtype=np.float64)
        except Exception:
            jacobian = np.full((dataNo, varNo), np.nan)
        covarScale = 1.0 if absoluteError else redChiSquare
        covarVaried = _getCovariance(jacobian, jacobianNoise)

        # parameters which ended on a limit: closer to the limit than a tenth of their uncertainty, while the best values without the limits
        # (one Gauss-Newton step from the solution) would be beyond the limit. The uncertainty is here the one for the other parameters
        # kept fixed, which is not enlarged by the correlations between the parameters.
        if covarVaried is not None:
            valuesFree = valuesBest - covarVaried @ (jacobian.T @ residualBest)
            stderrConditional = np.sqrt(covarScale) / np.linalg.norm(jacobian, axis=0)
            atLimit = (np.minimum(valuesBest - lower, upper - valuesBest) <= 0.1 * stderrConditional) & ((valuesFree < lower) | (valuesFree > upper))
        elif method != "lm" and solverResult is not None:
            atLimit = np.asarray(solverResult.active_mask) != 0
        else:
            atLimit = np.zeros(varNo, dtype=bool)
        for name, isAtLimit in zip(varNames, atLimit):
            fitParams[name].atLimit = bool(isAtLimit)
        if atLimit.any():
            _logger.warning(f"The parameter(s) {[name for name, isAtLimit in zip(varNames, atLimit) if isAtLimit]} ended on a limit and have no uncertainty. "
                            "The uncertainties of the other parameters are calculated as if they were fixed at the limit.")
            covarVaried = _getCovariance(jacobian[:, ~atLimit], jacobianNoise[~atLimit])

        # uncertainties of the parameters which did not end on a limit
        if covarVaried is None:
            if not atLimit.all():
                _logger.warning("The data do not determine all the varied parameters: the model does not depend on a parameter, some parameters have the same effect, "
                                "or the parameters are too strongly correlated (e.g. the coefficients of a polynomial of positions far from zero). "
                                "The uncertainties of the parameters are not calculated.")
        else:
            covarVaried = covarVaried * covarScale
            stderrVaried = np.sqrt(np.diag(covarVaried))
            covar = np.full((varNo, varNo), np.nan)
            correl = np.full((varNo, varNo), np.nan)
            covar[np.ix_(~atLimit, ~atLimit)] = covarVaried
            with np.errstate(invalid="ignore", divide="ignore"):
                correl[np.ix_(~atLimit, ~atLimit)] = covarVaried / np.outer(stderrVaried, stderrVaried)
            for name, stderr in zip([name for name, isAtLimit in zip(varNames, atLimit) if not isAtLimit], stderrVaried):
                fitParams[name].stderr = float(stderr)

    result = fitResult(func=func, data=dataGiven, pos=posGiven, dataError=errorGiven, params=fitParams, varNames=varNames, covar=covar, correl=correl,
                       chiSquare=chiSquare, redChiSquare=redChiSquare, nData=dataNo, nVarys=varNo, nFree=freeNo, nFev=fevNo, success=success, message=message, method=method,
                       model=model, dataArr=dataArr, posArrs=posArrs, usedArr=usedArr, img=img, stepRelative="diff_step" in solverOptions)

    if displayInfo:
        _logger.info(result.report())

    return result

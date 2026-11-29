"""Public type vocabulary of the FREDtools package.

The module gathers and defines the type aliases and typing helpers used
across the package (e.g. Numeric, PathLike, SITKImage, DicomDataset),
so that all the modules can import a consistent set of types from a single place.
"""
# https://docs.pydantic.dev/latest/concepts/types/

from typing import Any, Callable, Iterable, Sequence, Mapping, Literal, Union, Annotated, TypeVar, List, Tuple, SupportsFloat, NewType, Type, NamedTuple, TypeAlias, NoReturn
from typing import cast, overload, TYPE_CHECKING
from pydantic import Field, StringConstraints, NonNegativeInt, NonNegativeFloat, PositiveFloat, NegativeFloat, PositiveInt, NegativeInt
from dotted_dict import DottedDict

# Self (used in class definitions)
from typing import Self

# pandas
from pandas import DataFrame
from pandas import Series as PDSeries

# lmfit
from lmfit.model import ModelResult as LMFitModelResult

# matplotlib
from matplotlib.colors import LinearSegmentedColormap, Colormap

# ITK and SimpleITK
from itk import Image as ITKImage  # type: ignore
from SimpleITK import StatisticsImageFilter
from SimpleITK import Image as SITKImage
from SimpleITK import Transform as SITKTransform

# numpy and cupy
from numpy.typing import NDArray, ArrayLike, DTypeLike
from scipy.sparse import spmatrix, csr_matrix


try:  # cupy is optional, so we try to import it
    from cupyx.scipy.sparse import spmatrix as cp_spmatrix
    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
    SparseMatrix: TypeAlias = Union[spmatrix, cp_spmatrix]  # type: ignore
    SparseMatrixCSR: TypeAlias = Union[csr_matrix, cp_csr_matrix]  # type: ignore
except ImportError:  # cupy is not installed
    SparseMatrix: TypeAlias = spmatrix  # type: ignore
    SparseMatrixCSR: TypeAlias = csr_matrix  # type: ignore

# matplotlib
from matplotlib.axes import Axes  # noqa
from matplotlib.image import AxesImage  # noqa

import numpy as np  # noqa
Numeric: TypeAlias = Union[int, float, np.number]
PointLike: TypeAlias = Iterable[Numeric]

# path
import os  # noqa
PathLike: TypeAlias = Union[os.PathLike, str]

# datetime
from datetime import datetime as DateTime  # noqa


# dicom
from pydicom import Dataset, FileDataset, DataElement  # noqa
from pydicom.uid import UID as DicomUID  # noqa
DicomDataset: TypeAlias = Union[Dataset, FileDataset]
DicomDataElement: TypeAlias = DataElement

# shapely
from shapely.geometry import Polygon as ShapePolygon  # noqa
from shapely.geometry import MultiPolygon as ShapeMultiPolygon  # noqa

# fredtools classes, to be used in type hints only (the fredtools modules import this module, so the classes cannot be imported here
# at run time: the type checkers get the classes, and at run time the names are forward references to them)
if TYPE_CHECKING:
    from fredtools.Miscellaneous.fit import fitParam, fitResult  # noqa
else:
    fitParam, fitResult = "fitParam", "fitResult"

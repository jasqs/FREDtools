import unittest
import numpy as np
import SimpleITK as sitk
from scipy.optimize import curve_fit, least_squares
from scipy.spatial.transform import Rotation

import fredtools as ft

try:
    import lmfit
except ImportError:
    lmfit = None


def _gauss1D(x, amplitude, center, sigma):
    """One-dimensional Gaussian without an offset."""
    return amplitude * np.exp(-(x - center)**2 / (2 * sigma**2))


def _gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY, rotation):
    """Two-dimensional rotated Gaussian without an offset (rotation in degrees)."""
    rotationRad = np.deg2rad(rotation)
    u = (x - centerX) * np.cos(rotationRad) + (y - centerY) * np.sin(rotationRad)
    v = (x - centerX) * np.sin(rotationRad) - (y - centerY) * np.cos(rotationRad)
    return amplitude * np.exp(-u**2 / (2 * sigmaX**2) - v**2 / (2 * sigmaY**2))


def _gauss3D(x, y, z, amplitude, centerX, centerY, centerZ, sigmaX, sigmaY, sigmaZ):
    """Three-dimensional Gaussian with the axes along the X, Y and Z directions."""
    return amplitude * np.exp(-(x - centerX)**2 / (2 * sigmaX**2) - (y - centerY)**2 / (2 * sigmaY**2) - (z - centerZ)**2 / (2 * sigmaZ**2))


def _line(x, a, b):
    """Straight line with the slope a and the intercept b."""
    return a * x + b


def _createSpotImg(noise=0.0, seed=0, origin=(-25.0, -20.0), direction=None, dtype="float64"):
    """Create a 2D image (101x81 voxels of 0.5 mm) of a rotated Gaussian spot with the parameters `spotTrue`, optionally with Gaussian noise."""
    img = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=list(origin), dtype="float64")
    if direction is not None:
        img.SetDirection(direction)
    imgSpot = ft.createImgFromFunction(img, lambda x, y: _gauss2D(x, y, **spotTrue) + (np.random.default_rng(seed).normal(0, noise, x.shape) if noise else 0))
    return sitk.Cast(imgSpot, ft._helper.getSITKPixelID(dtype))


spotTrue = {"amplitude": 10.0, "centerX": 2.0, "centerY": -3.0, "sigmaX": 3.0, "sigmaY": 5.0, "rotation": 30.0}
spotStart = {"amplitude": 8.0, "centerX": 1.0, "centerY": -2.0, "sigmaX": 2.5, "sigmaY": 4.0, "rotation": 20.0}


class test_fitParam(unittest.TestCase):

    def test_fitParam_defaults(self):
        param = ft.fitParam(3)
        self.assertEqual((param.value, param.min, param.max, param.vary), (3, -np.inf, np.inf, True))
        self.assertTrue(np.isnan(param.stderr))
        self.assertTrue(np.isnan(param.initValue))
        self.assertFalse(param.atLimit)

    def test_fitParam_values(self):
        param = ft.fitParam(3, min=1, max=5, vary=False)
        self.assertEqual((param.value, param.min, param.max, param.vary), (3, 1, 5, False))

    def test_fitParam_repr(self):
        self.assertEqual(repr(ft.fitParam(3, min=0)), "fitParam(value=3.0, min=0.0, max=inf, vary=True)")
        self.assertEqual(repr(ft.fitParam(0, vary=False)), "fitParam(value=0.0, min=-inf, max=inf, vary=False)")

    def test_fitParam_repr_fitted(self):
        pos = np.linspace(-20, 20, 81)
        result = ft.fit(_line, 2 * pos + 1, pos, params={"a": 1, "b": ft.fitParam(0, vary=False)})
        self.assertIn("stderr=", repr(result.params["a"]))
        self.assertIn("initValue=1.0", repr(result.params["a"]))
        self.assertIn("vary=False", repr(result.params["b"]))


class test_fit_linear(unittest.TestCase):
    """Fits of models linear in the parameters, compared with the exact solution of the linear least squares problem."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.pos = np.linspace(-5, 12, 40)
        self.vec = 2.0 * self.pos - 1.0 + rng.normal(0, 0.3, self.pos.size)
        self.error = rng.uniform(0.2, 0.6, self.pos.size)

    @staticmethod
    def _linearLeastSquares(design, data, error=None, absoluteError=False):
        """Solve the linear least squares problem: values, covariance, chi-square and reduced chi-square."""
        weights = np.ones(data.size) if error is None else 1 / error
        designWeighted = design * weights[:, np.newaxis]
        values = np.linalg.lstsq(designWeighted, data * weights, rcond=None)[0]
        chiSquare = float(np.sum(((design @ values - data) * weights)**2))
        redChiSquare = chiSquare / (data.size - design.shape[1])
        covar = np.linalg.inv(designWeighted.T @ designWeighted)
        return values, covar if absoluteError else covar * redChiSquare, chiSquare, redChiSquare

    def _assertFitEqual(self, result, expected, names):
        values, covar, chiSquare, redChiSquare = expected
        self.assertTrue(result.success)
        self.assertEqual(result.varNames, tuple(names))
        np.testing.assert_allclose([result.bestValues[name] for name in names], values, rtol=1E-7, atol=1E-9)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-6, atol=1E-8 * np.diag(covar).max())
        np.testing.assert_allclose([result.params[name].stderr for name in names], np.sqrt(np.diag(covar)), rtol=1E-6)
        np.testing.assert_allclose(result.correl, covar / np.outer(np.sqrt(np.diag(covar)), np.sqrt(np.diag(covar))), rtol=1E-6, atol=1E-7)
        self.assertAlmostEqual(result.chiSquare / chiSquare, 1, places=7)
        self.assertAlmostEqual(result.redChiSquare / redChiSquare, 1, places=7)

    def test_fit_line(self):
        result = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0})
        design = np.stack([self.pos, np.ones(self.pos.size)], axis=1)
        self._assertFitEqual(result, self._linearLeastSquares(design, self.vec), ["a", "b"])
        self.assertEqual(result.method, "lm")
        self.assertEqual((result.nData, result.nVarys, result.nFree), (40, 2, 38))
        self.assertGreater(result.nFev, 0)
        self.assertIsInstance(result.message, str)

    def test_fit_line_dataError(self):
        design = np.stack([self.pos, np.ones(self.pos.size)], axis=1)
        for errorName, error in {"scalar": 0.3, "array": self.error}.items():
            for absoluteError in [False, True]:
                with self.subTest(dataError=errorName, absoluteError=absoluteError):
                    result = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=error, absoluteError=absoluteError)
                    errorArr = np.broadcast_to(error, self.pos.shape)
                    self._assertFitEqual(result, self._linearLeastSquares(design, self.vec, errorArr, absoluteError), ["a", "b"])

    def test_fit_line_dataError_scale(self):
        """The overall scale of the data uncertainties changes the uncertainties of the parameters only with absoluteError=True."""
        resultRelative = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=self.error)
        resultRelativeScaled = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=10 * self.error)
        resultAbsolute = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=self.error, absoluteError=True)
        resultAbsoluteScaled = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=10 * self.error, absoluteError=True)
        for name in ["a", "b"]:
            self.assertAlmostEqual(resultRelativeScaled.params[name].stderr / resultRelative.params[name].stderr, 1, places=6)
            self.assertAlmostEqual(resultAbsoluteScaled.params[name].stderr / resultAbsolute.params[name].stderr, 10, places=5)
            self.assertAlmostEqual(resultAbsoluteScaled.bestValues[name], resultAbsolute.bestValues[name], places=7)
        self.assertAlmostEqual(resultAbsoluteScaled.chiSquare / resultAbsolute.chiSquare, 0.01, places=8)

    def test_fit_line_limits(self):
        # limits which are not reached give the same result with the 'trf' method
        result = ft.fit(_line, self.vec, self.pos, params={"a": ft.fitParam(1, min=0, max=10), "b": ft.fitParam(0, min=-10)})
        design = np.stack([self.pos, np.ones(self.pos.size)], axis=1)
        self._assertFitEqual(result, self._linearLeastSquares(design, self.vec), ["a", "b"])
        self.assertEqual(result.method, "trf")
        self.assertFalse(result.params["a"].atLimit or result.params["b"].atLimit)

    def test_fit_plane(self):
        rng = np.random.default_rng(2)
        xs, ys = np.linspace(-3, 3, 13), np.linspace(10, 20, 9)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        arr = 0.5 + 2 * X - 0.7 * Y + rng.normal(0, 0.2, X.shape)
        design = np.stack([np.ones(X.size), X.ravel(), Y.ravel()], axis=1)
        expected = self._linearLeastSquares(design, arr.ravel())
        # positions as full arrays and as arrays which are broadcast to the shape of the data
        for posName, pos in {"full": (X, Y), "sparse": tuple(np.meshgrid(xs, ys, indexing="ij", sparse=True))}.items():
            with self.subTest(pos=posName):
                result = ft.fit(lambda x, y, a, b, c: a + b * x + c * y, arr, pos, params={"a": 0, "b": 1, "c": 1})
                self._assertFitEqual(result, expected, ["a", "b", "c"])
                self.assertEqual(result.nData, arr.size)

    def test_fit_polynomial3D(self):
        rng = np.random.default_rng(3)
        xs, ys, zs = np.linspace(-2, 2, 7), np.linspace(0, 3, 6), np.linspace(5, 8, 5)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        arr = 1.5 - 2 * X + 0.3 * Y + 0.8 * Z + 0.25 * X * Z + rng.normal(0, 0.1, X.shape)
        design = np.stack([np.ones(X.size), X.ravel(), Y.ravel(), Z.ravel(), (X * Z).ravel()], axis=1)
        result = ft.fit(lambda x, y, z, a, b, c, d, e: a + b * x + c * y + d * z + e * x * z, arr, (X, Y, Z), params={"a": 0, "b": 1, "c": 1, "d": 1, "e": 1})
        self._assertFitEqual(result, self._linearLeastSquares(design, arr.ravel()), ["a", "b", "c", "d", "e"])

    def test_fit_scattered_points(self):
        # data given as a list of points in 3D, i.e. the number of positions is not the dimension of the data array
        rng = np.random.default_rng(4)
        x, y, z = rng.uniform(-5, 5, (3, 60))
        vec = 1 + 2 * x - 3 * y + 0.5 * z + rng.normal(0, 0.1, 60)
        design = np.stack([np.ones(60), x, y, z], axis=1)
        result = ft.fit(lambda x, y, z, a, b, c, d: a + b * x + c * y + d * z, vec, (x, y, z), params={"a": 0, "b": 1, "c": 1, "d": 1})
        self._assertFitEqual(result, self._linearLeastSquares(design, vec), ["a", "b", "c", "d"])


class test_fit_curveFit(unittest.TestCase):
    """Fits of non-linear models compared with scipy.optimize.curve_fit on the same data points."""

    def setUp(self):
        self.pos = np.linspace(-20, 20, 161)
        self.vec = _gauss1D(self.pos, 10, 1.5, 3) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_curveFit_unbounded(self):
        result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 8, "center": 0.5, "sigma": 2})
        values, covar = curve_fit(_gauss1D, self.pos, self.vec, p0=[8, 0.5, 2])
        self.assertEqual(result.method, "lm")
        np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_bounded(self):
        result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(8, min=0), "center": 0.5, "sigma": ft.fitParam(2, min=1E-6, max=100)})
        values, covar = curve_fit(_gauss1D, self.pos, self.vec, p0=[8, 0.5, 2], bounds=([0, -np.inf, 1E-6], [np.inf, np.inf, 100]))
        self.assertEqual(result.method, "trf")
        np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_dataError(self):
        error = np.random.default_rng(5).uniform(0.05, 0.2, self.pos.size)
        for absoluteError in [False, True]:
            with self.subTest(absoluteError=absoluteError):
                result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 8, "center": 0.5, "sigma": 2}, dataError=error, absoluteError=absoluteError)
                values, covar = curve_fit(_gauss1D, self.pos, self.vec, p0=[8, 0.5, 2], sigma=error, absolute_sigma=absoluteError)
                np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
                np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_spot(self):
        # rotated 2D Gaussian with limits, fitted to the voxels above a cut
        imgSpot = _createSpotImg(noise=0.2)
        params = {name: ft.fitParam(value, min=0 if name == "amplitude" else (1E-6 if "sigma" in name else -np.inf)) for name, value in spotStart.items()}
        result = ft.fit(_gauss2D, imgSpot, params=params, dataRange=(5, None))
        arr = sitk.GetArrayFromImage(imgSpot)
        X, Y = ft.getVoxelCentresGrid(imgSpot)
        values, covar = curve_fit(lambda pos, *values: _gauss2D(pos[0], pos[1], *values), (X[arr >= 5], Y[arr >= 5]), arr[arr >= 5], p0=list(spotStart.values()),
                                  bounds=([0, -np.inf, -np.inf, 1E-6, 1E-6, -np.inf], np.inf))
        np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)


class test_fit_recovery(unittest.TestCase):
    """Fits of data with a seeded noise recover the known parameters within the uncertainties."""

    def _assertRecovered(self, result, valuesTrue, sigmaNo=5):
        self.assertTrue(result.success)
        for name, valueTrue in valuesTrue.items():
            self.assertTrue(np.isfinite(result.params[name].stderr) and result.params[name].stderr > 0, msg=name)
            self.assertLess(abs(result.bestValues[name] - valueTrue), sigmaNo * result.params[name].stderr, msg=name)
            # the uncertainty is small compared to the range of the tested values
            self.assertLess(result.params[name].stderr, 0.6, msg=name)

    def test_fit_gauss1D(self):
        pos = np.linspace(-20, 20, 81)
        valuesTrue = {"amplitude": 7.0, "center": 1.5, "sigma": 2.5}
        for seed in range(5):
            with self.subTest(seed=seed):
                vec = _gauss1D(pos, **valuesTrue) + np.random.default_rng(seed).normal(0, 0.1, pos.size)
                self._assertRecovered(ft.fit(_gauss1D, vec, pos, params={"amplitude": 5, "center": 0, "sigma": 4}), valuesTrue)
                self._assertRecovered(ft.fit(_gauss1D, list(vec), list(pos), params={"amplitude": 5, "center": 0, "sigma": 4}), valuesTrue)

    def test_fit_gauss2D_array(self):
        xs, ys = np.linspace(-25, 25, 101), np.linspace(-20, 20, 81)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for rotation in [0.0, 30.0, 70.0, 135.0]:
            with self.subTest(rotation=rotation):
                valuesTrue = {**spotTrue, "rotation": rotation}
                arr = _gauss2D(X, Y, **valuesTrue) + np.random.default_rng(0).normal(0, 0.2, X.shape)
                result = ft.fit(_gauss2D, arr, (X, Y), params={**spotStart, "rotation": rotation - 10})
                self._assertRecovered(result, valuesTrue)
                self.assertEqual(result.bestFit.shape, arr.shape)

    def test_fit_gauss2D_image(self):
        # images covering the same region around the spot with different directions of the axes: plain, with the X axis flipped and rotated by 25 degrees
        geometries = {"identity": ((-25.0, -20.0), None), "flipped": ((25.0, -20.0), [-1.0, 0.0, 0.0, 1.0]),
                      "oblique": ((-12.0, -30.0), [np.cos(np.deg2rad(25)), -np.sin(np.deg2rad(25)), np.sin(np.deg2rad(25)), np.cos(np.deg2rad(25))])}
        for geometryName, (origin, direction) in geometries.items():
            with self.subTest(geometry=geometryName):
                # the spot is defined in the physical coordinates, so the same parameters are expected for any direction of the image
                imgSpot = _createSpotImg(noise=0.2, origin=origin, direction=direction)
                self.assertGreater(ft.getStatistics(imgSpot).GetMaximum(), 9)
                result = ft.fit(_gauss2D, imgSpot, params=spotStart)
                self._assertRecovered(result, spotTrue)
                self.assertTrue(ft.compareImgFoR(result.bestFit, imgSpot))

    def test_fit_gauss3D_array(self):
        xs, ys, zs = np.linspace(-10, 10, 21), np.linspace(-8, 8, 17), np.linspace(-12, 12, 25)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij", sparse=True)
        valuesTrue = {"amplitude": 5.0, "centerX": 1.0, "centerY": -0.5, "centerZ": 2.0, "sigmaX": 3.0, "sigmaY": 2.0, "sigmaZ": 4.0}
        arr = _gauss3D(X, Y, Z, **valuesTrue) + np.random.default_rng(0).normal(0, 0.1, (21, 17, 25))
        result = ft.fit(_gauss3D, arr, (X, Y, Z), params={"amplitude": 4, "centerX": 0, "centerY": 0, "centerZ": 0, "sigmaX": 2, "sigmaY": 3, "sigmaZ": 3})
        self._assertRecovered(result, valuesTrue)
        self.assertEqual(result.bestFit.shape, (21, 17, 25))

    def test_fit_gauss3D_image(self):
        valuesTrue = {"amplitude": 5.0, "centerX": 1.0, "centerY": -0.5, "centerZ": 2.0, "sigmaX": 3.0, "sigmaY": 2.0, "sigmaZ": 4.0}
        img = ft.createImg([21, 17, 25], spacing=[1.0, 1.5, 0.8], origin=[-9.0, -12.5, -7.6], dtype="float64")
        directions = {"identity": None, "oblique": Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix().flatten()}
        for directionName, direction in directions.items():
            with self.subTest(direction=directionName):
                if direction is not None:
                    img.SetDirection(direction)
                imgSpot = ft.createImgFromFunction(img, lambda x, y, z: _gauss3D(x, y, z, **valuesTrue) + np.random.default_rng(0).normal(0, 0.1, x.shape))
                result = ft.fit(_gauss3D, imgSpot, params={"amplitude": 4, "centerX": 0, "centerY": 0, "centerZ": 0, "sigmaX": 2, "sigmaY": 3, "sigmaZ": 3})
                self._assertRecovered(result, valuesTrue)
                self.assertTrue(ft.compareImgFoR(result.bestFit, imgSpot))

    def test_fit_slice_image(self):
        """A 3D image describing a slice is fitted with a model of three positions (always the dimension of the image)."""
        img = ft.createImg([101, 81, 1], spacing=[0.5, 0.5, 2.0], origin=[-25.0, -20.0, 7.0], dtype="float64")
        imgSpot = ft.createImgFromFunction(img, lambda x, y, z: _gauss2D(x, y, **spotTrue) + 0 * z + np.random.default_rng(0).normal(0, 0.2, x.shape))
        result = ft.fit(lambda x, y, z, amplitude, centerX, centerY, sigmaX, sigmaY, rotation: _gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY, rotation), imgSpot, params=spotStart)
        self._assertRecovered(result, spotTrue)
        self.assertEqual(result.bestFit.GetSize(), (101, 81, 1))
        # a model of two positions cannot be fitted to a 3D image
        with self.assertRaises(ValueError):
            ft.fit(lambda x, y, amplitude: amplitude * x * y, imgSpot, params={"amplitude": 1})

    def test_fit_uncertainties_statistical(self):
        """The spread of the fitted values over many noise realisations agrees with the reported uncertainties."""
        pos = np.linspace(-20, 20, 81)
        results = [ft.fit(_gauss1D, _gauss1D(pos, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, pos.size), pos, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(200)]
        for name in ["amplitude", "center", "sigma"]:
            spread = np.std([result.bestValues[name] for result in results], ddof=1)
            stderrMean = np.mean([result.params[name].stderr for result in results])
            self.assertAlmostEqual(spread / stderrMean, 1, delta=0.15, msg=name)


class test_fit_exclusions(unittest.TestCase):

    def setUp(self):
        self.imgSpot = _createSpotImg(noise=0.2)
        self.arrSpot = sitk.GetArrayFromImage(self.imgSpot)
        self.X, self.Y = ft.getVoxelCentresGrid(self.imgSpot)
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.paramsGauss1D = {"amplitude": 5, "center": 0, "sigma": 4}

    def _assertResultsEqual(self, result, resultExpected, rtol=1E-9):
        self.assertEqual(result.nData, resultExpected.nData)
        self.assertEqual(result.nFree, resultExpected.nFree)
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=rtol)
        np.testing.assert_allclose([param.stderr for param in result.params.values()], [param.stderr for param in resultExpected.params.values()], rtol=1E-6)
        np.testing.assert_allclose(result.chiSquare, resultExpected.chiSquare, rtol=1E-9)

    def test_fit_image_above_cut(self):
        """The case for which the function was written: a spot image fitted only for the voxels above a cut."""
        used = self.arrSpot >= 5
        result = ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None))
        # only the used voxels are counted and the result is the same as for the fit of the extracted voxels
        self.assertEqual(result.nData, int(used.sum()))
        self.assertEqual(result.nFree, int(used.sum()) - 6)
        self.assertLess(result.nData, self.arrSpot.size / 10)
        self._assertResultsEqual(result, ft.fit(_gauss2D, self.arrSpot[used], (self.X[used], self.Y[used]), params=spotStart))
        # the true parameters are recovered (a fit of the image with the other voxels set to zero would give a sigma smaller by about 30%)
        for name, valueTrue in spotTrue.items():
            self.assertLess(abs(result.bestValues[name] - valueTrue), 5 * result.params[name].stderr, msg=name)
        # the fitted model is an image for all the voxels
        self.assertIsInstance(result.bestFit, sitk.Image)
        self.assertTrue(ft.compareImgFoR(result.bestFit, self.imgSpot))
        self.assertEqual(result.bestFit.GetPixelIDTypeAsString(), "64-bit float")
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.bestFit), _gauss2D(self.X, self.Y, **result.bestValues)))
        # the mask of the used voxels
        self.assertTrue(ft._imgTypeChecker.isSITK_maskBinary(result.usedMask))
        self.assertTrue(ft.compareImgFoR(result.usedMask, self.imgSpot))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask).astype(bool), used))

    def test_fit_mask_image(self):
        imgMask = sitk.BinaryThreshold(self.imgSpot, 5, 1E9)
        result = ft.fit(_gauss2D, self.imgSpot, params=spotStart, mask=imgMask)
        self._assertResultsEqual(result, ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask), sitk.GetArrayFromImage(imgMask)))

    def test_fit_mask_array(self):
        for maskName, mask in {"bool": self.arrSpot >= 5, "integer": (self.arrSpot >= 5).astype(int), "list": (self.arrSpot >= 5).tolist()}.items():
            with self.subTest(mask=maskName):
                result = ft.fit(_gauss2D, self.arrSpot, (self.X, self.Y), params=spotStart, mask=mask)
                self._assertResultsEqual(result, ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
                self.assertEqual(result.usedMask.dtype, bool)
                self.assertTrue(np.array_equal(result.usedMask, self.arrSpot >= 5))
                self.assertEqual(result.bestFit.shape, self.arrSpot.shape)

    def test_fit_dataRange(self):
        ranges = {"min": ((2, None), self.vec >= 2), "max": ((None, 5), self.vec <= 5), "both": ((1, 6), (self.vec >= 1) & (self.vec <= 6)), "none": ((None, None), np.ones(self.vec.size, dtype=bool)),
                  "list": ([1, 6], (self.vec >= 1) & (self.vec <= 6))}
        for rangeName, (dataRange, used) in ranges.items():
            with self.subTest(dataRange=rangeName):
                result = ft.fit(_gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataRange=dataRange)
                self.assertTrue(np.array_equal(result.usedMask, used))
                self._assertResultsEqual(result, ft.fit(_gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D))

    def test_fit_dataRange_inclusive(self):
        vec = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        result = ft.fit(_line, vec, np.arange(6.0), params={"a": 1, "b": 0}, dataRange=(1, 4))
        self.assertTrue(np.array_equal(result.usedMask, [False, True, True, True, True, False]))

    def test_fit_nonfinite_data(self):
        vec = self.vec.copy()
        vec[[3, 40, 41]] = np.nan
        vec[10] = np.inf
        vec[11] = -np.inf
        used = np.isfinite(vec)
        result = ft.fit(_gauss1D, vec, self.pos, params=self.paramsGauss1D)
        self.assertEqual(result.nData, self.vec.size - 5)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(_gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D))
        # the model is calculated for all the points and the residual is non-finite where the data is non-finite
        self.assertTrue(np.all(np.isfinite(result.bestFit)))
        self.assertTrue(np.array_equal(np.isfinite(result.residual), used))

    def test_fit_nonfinite_data_image(self):
        arr = self.arrSpot.copy()
        arr[arr < 5] = np.nan
        imgSpotNaN = sitk.GetImageFromArray(arr)
        imgSpotNaN.CopyInformation(self.imgSpot)
        result = ft.fit(_gauss2D, imgSpotNaN, params=spotStart)
        self._assertResultsEqual(result, ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
        self.assertTrue(np.all(np.isfinite(sitk.GetArrayFromImage(result.bestFit))))

    def test_fit_dataError_excluded(self):
        error = np.full(self.vec.size, 0.1)
        error[[5, 6]] = np.nan
        error[20] = np.inf
        used = np.isfinite(error)
        result = ft.fit(_gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataError=error, absoluteError=True)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(_gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1, absoluteError=True))
        # points with zero or negative uncertainty are excluded with a warning
        error[[30, 31]] = [0, -0.1]
        used[[30, 31]] = False
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
            result = ft.fit(_gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataError=error, absoluteError=True)
        self.assertIn("2 data point(s)", logs.output[0])
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(_gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1, absoluteError=True))

    def test_fit_dataError_image(self):
        imgError = sitk.Cast(self.imgSpot, sitk.sitkFloat32) * 0 + 0.2
        result = ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=imgError, absoluteError=True)
        resultExpected = ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=0.2, absoluteError=True)
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-6)
        np.testing.assert_allclose([param.stderr for param in result.params.values()], [param.stderr for param in resultExpected.params.values()], rtol=1E-6)
        # with the true uncertainties of the data the reduced chi-square is about one
        self.assertAlmostEqual(result.redChiSquare, 1, delta=0.1)

    def test_fit_exclusions_combined(self):
        vec = self.vec.copy()
        vec[40] = np.nan
        mask = self.pos > -10
        error = np.full(vec.size, 0.1)
        error[45] = np.nan
        used = np.isfinite(vec) & mask & (vec >= 0.5) & (vec <= 6.5) & np.isfinite(error)
        result = ft.fit(_gauss1D, vec, self.pos, params=self.paramsGauss1D, mask=mask, dataRange=(0.5, 6.5), dataError=error)
        self.assertTrue(0 < used.sum() < vec.size - 10)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(_gauss1D, vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1))


class test_fit_params(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_params_forms(self):
        # the start values as numbers of different types and as fitParam objects give the same result
        resultExpected = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5.0, "center": 0.0, "sigma": 4.0})
        paramsForms = {"int": {"amplitude": 5, "center": 0, "sigma": 4},
                       "numpy": {"amplitude": np.float32(5), "center": np.int64(0), "sigma": np.float64(4)},
                       "fitParam": {"amplitude": ft.fitParam(5), "center": ft.fitParam(0), "sigma": ft.fitParam(4)},
                       "mixed order": {"sigma": 4, "amplitude": ft.fitParam(5), "center": 0}}
        for paramsName, params in paramsForms.items():
            with self.subTest(params=paramsName):
                result = ft.fit(_gauss1D, self.vec, self.pos, params=params)
                self.assertEqual(result.bestValues, resultExpected.bestValues)
                # the parameters are in the order of the arguments of the model function
                self.assertEqual(list(result.params), ["amplitude", "center", "sigma"])
                self.assertEqual(result.varNames, ("amplitude", "center", "sigma"))
                self.assertEqual(result.initValues, {"amplitude": 5.0, "center": 0.0, "sigma": 4.0})

    def test_fit_params_fixed(self):
        vecCentred = _gauss1D(self.pos, 7.0, 0.0, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        result = ft.fit(_gauss1D, vecCentred, self.pos, params={"amplitude": 5, "center": ft.fitParam(0, vary=False), "sigma": 4})
        self.assertEqual(result.varNames, ("amplitude", "sigma"))
        self.assertEqual((result.nVarys, result.nFree), (2, self.pos.size - 2))
        self.assertEqual(result.bestValues["center"], 0)
        self.assertEqual(result.params["center"].stderr, 0)
        self.assertFalse(result.params["center"].vary)
        self.assertEqual(result.covar.shape, (2, 2))
        # the same as a fit of a model without this parameter
        resultExpected = ft.fit(lambda x, amplitude, sigma: _gauss1D(x, amplitude, 0, sigma), vecCentred, self.pos, params={"amplitude": 5, "sigma": 4})
        np.testing.assert_allclose([result.bestValues["amplitude"], result.bestValues["sigma"]], list(resultExpected.bestValues.values()), rtol=1E-12)
        np.testing.assert_allclose(result.covar, resultExpected.covar, rtol=1E-9)

    def test_fit_params_signature_defaults(self):
        def gaussDefaults(x, amplitude=5, center=0, sigma=4):
            return _gauss1D(x, amplitude, center, sigma)

        resultExpected = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.assertEqual(ft.fit(gaussDefaults, self.vec, self.pos).bestValues, resultExpected.bestValues)
        self.assertEqual(ft.fit(gaussDefaults, self.vec, self.pos, params={"sigma": 4}).bestValues, resultExpected.bestValues)
        # the parameters given in params take precedence over the defaults
        result = ft.fit(gaussDefaults, self.vec, self.pos, params={"center": ft.fitParam(1, vary=False)})
        self.assertEqual(result.bestValues["center"], 1)
        self.assertEqual(result.initValues, {"amplitude": 5.0, "center": 1.0, "sigma": 4.0})

    def test_fit_params_keyword_only(self):
        def gaussKeyword(x, amplitude, *, center, sigma):
            return _gauss1D(x, amplitude, center, sigma)

        result = ft.fit(gaussKeyword, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.assertEqual(result.bestValues, ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}).bestValues)

    def test_fit_params_not_modified(self):
        params = {"amplitude": 5, "center": ft.fitParam(0, min=-5, max=5), "sigma": ft.fitParam(4, min=1E-6)}
        result = ft.fit(_gauss1D, self.vec, self.pos, params=params)
        self.assertEqual(params["amplitude"], 5)
        self.assertEqual((params["center"].value, params["center"].min, params["center"].max, params["center"].vary), (0, -5, 5, True))
        self.assertTrue(np.isnan(params["center"].stderr) and np.isnan(params["center"].initValue))
        self.assertIsNot(result.params["center"], params["center"])
        self.assertEqual((result.params["center"].min, result.params["center"].max, result.params["sigma"].min), (-5, 5, 1E-6))
        # the same parameters can be used for another fit
        self.assertEqual(ft.fit(_gauss1D, self.vec, self.pos, params=params).bestValues, result.bestValues)

    def test_fit_params_at_limit(self):
        # the amplitude of the best fit (about 7) is above the upper limit
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
            result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        self.assertIn("['amplitude'] ended on a limit", logs.output[0])
        self.assertTrue(result.success)
        self.assertEqual(result.method, "trf")
        self.assertAlmostEqual(result.bestValues["amplitude"], 6.5, places=9)
        self.assertTrue(result.params["amplitude"].atLimit)
        self.assertTrue(np.isnan(result.params["amplitude"].stderr))
        self.assertFalse(result.params["center"].atLimit or result.params["sigma"].atLimit)
        # the other parameters as in the fit with the amplitude fixed at the limit, with the uncertainties scaled by the reduced chi-square of this fit
        resultFixed = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(6.5, vary=False), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        for name in ["center", "sigma"]:
            self.assertAlmostEqual(result.bestValues[name], resultFixed.bestValues[name], places=5)
            self.assertAlmostEqual(result.params[name].stderr / (resultFixed.params[name].stderr * np.sqrt(result.redChiSquare / resultFixed.redChiSquare)), 1, places=4)
        # covariance and correlation matrices with NaN for the parameter at the limit
        self.assertTrue(np.all(np.isnan(result.covar[0, :])) and np.all(np.isnan(result.covar[:, 0])))
        self.assertTrue(np.all(np.isfinite(result.covar[1:, 1:])))
        self.assertTrue(np.all(np.isnan(result.correl[0, :])) and np.allclose(np.diag(result.correl)[1:], 1))

    def test_fit_params_at_lower_limit_zero(self):
        vec = 2 * self.pos - 1 + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_line, vec, self.pos, params={"a": 1, "b": ft.fitParam(1, min=0)})
        self.assertTrue(result.params["b"].atLimit)
        self.assertAlmostEqual(result.bestValues["b"], 0, places=9)
        self.assertTrue(np.isfinite(result.params["a"].stderr))

    def test_fit_params_limit_not_reached_small_values(self):
        """A parameter of a small value with the limit at zero is not taken as being on the limit."""
        for scale in [1, 1E-10]:
            with self.subTest(scale=scale):
                result = ft.fit(_gauss1D, self.vec * scale, self.pos, params={"amplitude": ft.fitParam(5 * scale, min=0), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
                self.assertFalse(result.params["amplitude"].atLimit)
                self.assertTrue(np.isfinite(result.params["amplitude"].stderr))
                self.assertAlmostEqual(result.bestValues["amplitude"] / scale, 7, delta=0.2)

    def test_fit_params_undetermined(self):
        vec = 2 * self.pos + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        models = {"no dependence": lambda x, a, b: a * x + 0 * b, "same effect": lambda x, a, b: (a + b) * x}
        for modelName, model in models.items():
            with self.subTest(model=modelName):
                with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
                    result = ft.fit(model, vec, self.pos, params={"a": 1, "b": 1})
                self.assertIn("do not determine", logs.output[0])
                self.assertIsNone(result.covar)
                self.assertIsNone(result.correl)
                self.assertTrue(np.isnan(result.params["a"].stderr) and np.isnan(result.params["b"].stderr))
                # the fitted model is still correct
                self.assertLess(np.abs(result.residual).max(), 0.5)

    def test_fit_params_invalid(self):
        paramsInvalid = {"unknown": ({"amplitude": 5, "center": 0, "sigma": 4, "offset": 0}, ValueError),
                         "missing": ({"amplitude": 5, "center": 0}, ValueError),
                         "outside limits": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=5)}, ValueError),
                         "min equal max": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=4, max=4)}, ValueError),
                         "min larger max": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=5, max=3)}, ValueError),
                         "NaN value": ({"amplitude": 5, "center": 0, "sigma": np.nan}, ValueError),
                         "infinite value": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(np.inf)}, ValueError),
                         "NaN limit": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=np.nan)}, ValueError),
                         "all fixed": ({name: ft.fitParam(value, vary=False) for name, value in {"amplitude": 5, "center": 0, "sigma": 4}.items()}, ValueError),
                         "string": ({"amplitude": 5, "center": 0, "sigma": "4"}, TypeError),
                         "bool": ({"amplitude": 5, "center": 0, "sigma": True}, TypeError),
                         "None": ({"amplitude": 5, "center": 0, "sigma": None}, TypeError),
                         "string value": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam("4")}, TypeError),  # type: ignore
                         "vary not bool": ({"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, vary=1)}, TypeError),  # type: ignore
                         "list": ([5, 0, 4], TypeError)}
        for paramsName, (params, error) in paramsInvalid.items():
            with self.subTest(params=paramsName):
                with self.assertRaises(error):
                    ft.fit(_gauss1D, self.vec, self.pos, params=params)  # type: ignore


class test_fit_scaling(unittest.TestCase):
    """The results do not depend on the units of the data."""

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_scaling_data(self):
        for limited in [False, True]:
            sigmaMin = 1E-6 if limited else -np.inf
            resultExpected = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=sigmaMin)})
            for scale in [1E-10, 1E-3, 1E6]:
                with self.subTest(limited=limited, scale=scale):
                    result = ft.fit(_gauss1D, self.vec * scale, self.pos, params={"amplitude": 5 * scale, "center": 0, "sigma": ft.fitParam(4, min=sigmaMin)})
                    self.assertTrue(result.success)
                    self.assertEqual(result.method, "trf" if limited else "lm")
                    for name, scaleParam in {"amplitude": scale, "center": 1, "sigma": 1}.items():
                        self.assertAlmostEqual(result.bestValues[name] / scaleParam / resultExpected.bestValues[name], 1, places=6, msg=name)
                        self.assertAlmostEqual(result.params[name].stderr / scaleParam / resultExpected.params[name].stderr, 1, places=4, msg=name)
                    self.assertAlmostEqual(result.chiSquare / scale**2 / resultExpected.chiSquare, 1, places=6)

    def test_fit_scaling_spot_image(self):
        # a dose-like image with small values, with the limits of the amplitude and the sigmas as in the spot analysis
        imgSpot = _createSpotImg(noise=0.2)
        params = {name: ft.fitParam(value, min=0 if name == "amplitude" else (1E-6 if "sigma" in name else -np.inf)) for name, value in spotStart.items()}
        resultExpected = ft.fit(_gauss2D, imgSpot, params=params)
        params["amplitude"] = ft.fitParam(spotStart["amplitude"] * 1E-10, min=0)
        result = ft.fit(_gauss2D, imgSpot * 1E-10, params=params)
        self.assertTrue(result.success)
        for name in spotTrue:
            scaleParam = 1E-10 if name == "amplitude" else 1
            self.assertAlmostEqual(result.bestValues[name] / scaleParam / resultExpected.bestValues[name], 1, places=6, msg=name)
            self.assertAlmostEqual(result.params[name].stderr / scaleParam / resultExpected.params[name].stderr, 1, places=4, msg=name)
            self.assertFalse(result.params[name].atLimit)

    def test_fit_scaling_positions(self):
        """Parameters of very small values, on which the model depends non-linearly, need the relative step of the derivatives (see Notes of the function)."""
        resultExpected = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0.5, "sigma": 4})
        for limited in [False, True]:
            with self.subTest(limited=limited):
                result = ft.fit(_gauss1D, self.vec, self.pos * 1E-9, params={"amplitude": 5, "center": 0.5E-9, "sigma": ft.fitParam(4E-9, min=1E-15 if limited else -np.inf)}, solverOptions={"diff_step": 1E-8})
                self.assertTrue(result.success)
                for name, scaleParam in {"amplitude": 1, "center": 1E-9, "sigma": 1E-9}.items():
                    self.assertAlmostEqual(result.bestValues[name] / scaleParam / resultExpected.bestValues[name], 1, places=5, msg=name)
                    self.assertAlmostEqual(result.params[name].stderr / scaleParam / resultExpected.params[name].stderr, 1, places=3, msg=name)


class test_fit_result(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.imgSpot = _createSpotImg(noise=0.2)
        self.resultImg = ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None))

    def test_fit_result_types(self):
        self.assertIsInstance(self.result, ft.fitResult)
        self.assertIs(self.result.func, _gauss1D)
        for name in ["chiSquare", "redChiSquare"]:
            self.assertIsInstance(getattr(self.result, name), float, msg=name)
        for name in ["nData", "nVarys", "nFree", "nFev"]:
            self.assertIsInstance(getattr(self.result, name), int, msg=name)
        self.assertIsInstance(self.result.success, bool)
        self.assertIsInstance(self.result.message, str)
        self.assertIsInstance(self.result.varNames, tuple)
        for name, param in self.result.params.items():
            self.assertIsInstance(param, ft.fitParam)
            for attrName in ["value", "stderr", "initValue", "min", "max"]:
                self.assertIsInstance(getattr(param, attrName), float, msg=f"{name}.{attrName}")
            self.assertIsInstance(param.vary, bool)
            self.assertIsInstance(param.atLimit, bool)
        self.assertEqual(self.result.bestValues, {name: param.value for name, param in self.result.params.items()})
        self.assertIn("fitResult(success=True, method='lm', nData=81, nVarys=3", repr(self.result))

    def test_fit_result_statistics(self):
        self.assertEqual((self.result.nData, self.result.nVarys, self.result.nFree), (81, 3, 78))
        self.assertAlmostEqual(self.result.chiSquare, float(np.sum((self.vec - _gauss1D(self.pos, **self.result.bestValues))**2)), places=10)
        self.assertAlmostEqual(self.result.redChiSquare, self.result.chiSquare / 78, places=12)
        # the reduced chi-square is the estimate of the variance of the data (noise of 0.1)
        self.assertAlmostEqual(np.sqrt(self.result.redChiSquare), 0.1, delta=0.02)

    def test_fit_result_covar(self):
        covar, correl = self.result.covar, self.result.correl
        self.assertEqual(covar.shape, (3, 3))
        self.assertTrue(np.allclose(covar, covar.T, rtol=1E-10))
        np.testing.assert_allclose(np.sqrt(np.diag(covar)), [param.stderr for param in self.result.params.values()], rtol=1E-12)
        np.testing.assert_allclose(np.diag(correl), 1, rtol=1E-12)
        self.assertTrue(np.all(np.abs(correl) <= 1 + 1E-12))
        np.testing.assert_allclose(correl, covar / np.outer(np.sqrt(np.diag(covar)), np.sqrt(np.diag(covar))), rtol=1E-12)

    def test_fit_result_arrays(self):
        self.assertIsInstance(self.result.data, np.ndarray)
        self.assertTrue(np.array_equal(self.result.data, self.vec))
        self.assertTrue(np.array_equal(self.result.pos, self.pos))
        self.assertIsNone(self.result.dataError)
        bestFit = self.result.bestFit
        self.assertEqual((bestFit.shape, bestFit.dtype), (self.vec.shape, np.float64))
        self.assertTrue(np.array_equal(bestFit, _gauss1D(self.pos, **self.result.bestValues)))
        self.assertTrue(np.array_equal(self.result.residual, self.vec - bestFit))
        self.assertTrue(np.array_equal(self.result.usedMask, np.ones(self.vec.size, dtype=bool)))
        # the returned arrays are copies, which can be modified without changing the result
        bestFit[:] = 0
        self.assertTrue(np.array_equal(self.result.bestFit, _gauss1D(self.pos, **self.result.bestValues)))

    def test_fit_result_dataError(self):
        # a number is kept as a float, an array-like as a float64 array (a copy) and an image as the image
        result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}, dataError=1)
        self.assertIsInstance(result.dataError, float)
        self.assertEqual(result.dataError, 1.0)
        error = np.full(self.vec.size, 0.1, dtype="float32")
        for errorName, dataError in {"array": error, "list": error.tolist()}.items():
            with self.subTest(dataError=errorName):
                result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}, dataError=dataError)
                self.assertIsInstance(result.dataError, np.ndarray)
                self.assertEqual((result.dataError.dtype, result.dataError.shape), (np.float64, self.vec.shape))
                self.assertTrue(np.array_equal(result.dataError, error.astype("float64")))
                self.assertFalse(np.shares_memory(result.dataError, error))
        imgError = sitk.Cast(self.imgSpot, sitk.sitkFloat32) * 0 + 0.2
        self.assertIs(ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=imgError).dataError, imgError)
        self.assertEqual(ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=np.float32(0.5)).dataError, 0.5)

    def test_fit_result_pos_tuple(self):
        xs, ys = np.linspace(-3, 3, 13), np.linspace(10, 20, 9)
        X, Y = np.meshgrid(xs, ys, indexing="ij", sparse=True)
        arr = 0.5 + 2 * X - 0.7 * Y
        result = ft.fit(lambda x, y, a, b, c: a + b * x + c * y, arr.tolist(), (X, Y), params={"a": 0, "b": 1, "c": 1})
        self.assertIsInstance(result.pos, tuple)
        self.assertTrue(np.array_equal(result.pos[0], X) and np.array_equal(result.pos[1], Y))
        self.assertEqual(result.data.shape, (13, 9))
        self.assertEqual(result.bestFit.shape, (13, 9))
        # a single position array given as a tuple of one array
        result = ft.fit(_line, 2 * xs + 1, (xs,), params={"a": 1, "b": 0})
        self.assertIsInstance(result.pos, tuple)

    def test_fit_result_image(self):
        self.assertIs(self.resultImg.data, self.imgSpot)
        self.assertIsNone(self.resultImg.pos)
        X, Y = ft.getVoxelCentresGrid(self.imgSpot)
        for name in ["bestFit", "residual"]:
            img = getattr(self.resultImg, name)
            self.assertIsInstance(img, sitk.Image, msg=name)
            self.assertTrue(ft.compareImgFoR(img, self.imgSpot), msg=name)
            self.assertEqual(img.GetPixelIDTypeAsString(), "64-bit float", msg=name)
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.bestFit), _gauss2D(X, Y, **self.resultImg.bestValues)))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.residual), sitk.GetArrayFromImage(self.imgSpot) - sitk.GetArrayFromImage(self.resultImg.bestFit)))

    def test_fit_result_image_types(self):
        # images of different types are fitted in float64
        resultExpected = ft.fit(_gauss2D, sitk.Cast(sitk.Round(self.imgSpot * 100), sitk.sitkFloat64), params={**spotStart, "amplitude": 800})
        for dtype in ["int16", "int32", "int64", "float32"]:
            with self.subTest(dtype=dtype):
                imgSpot = sitk.Cast(sitk.Round(self.imgSpot * 100), ft._helper.getSITKPixelID(dtype))
                result = ft.fit(_gauss2D, imgSpot, params={**spotStart, "amplitude": 800})
                np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)
                self.assertEqual(result.bestFit.GetPixelIDTypeAsString(), "64-bit float")
                self.assertIs(result.data, imgSpot)

    def test_fit_result_eval(self):
        # at the positions of the data
        self.assertTrue(np.array_equal(self.result.eval(), self.result.bestFit))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.eval()), sitk.GetArrayFromImage(self.resultImg.bestFit)))
        # at new positions
        posFine = np.linspace(-30, 30, 600)
        self.assertTrue(np.array_equal(self.result.eval(posFine), _gauss1D(posFine, **self.result.bestValues)))
        self.assertTrue(np.array_equal(self.result.eval(posFine.reshape(3, 200)), _gauss1D(posFine, **self.result.bestValues).reshape(3, 200)))
        self.assertTrue(np.array_equal(self.result.eval(posFine.tolist()), _gauss1D(posFine, **self.result.bestValues)))
        self.assertEqual(self.result.eval(1.5), _gauss1D(1.5, **self.result.bestValues))
        # a result of an image fit at arrays of positions (which are broadcast)
        xs, ys = np.linspace(-5, 5, 11), np.linspace(-8, 2, 6)
        modelArr = self.resultImg.eval((xs[:, np.newaxis], ys[np.newaxis, :]))
        self.assertEqual(modelArr.shape, (11, 6))
        self.assertTrue(np.array_equal(modelArr, _gauss2D(xs[:, np.newaxis], ys[np.newaxis, :], **self.resultImg.bestValues)))

    def test_fit_result_eval_image(self):
        # on the grid of another image
        imgOther = ft.createImg([30, 20], spacing=[0.25, 1.0], origin=[-3.0, -10.0], dtype="int16")
        imgOther.SetDirection([0.0, -1.0, 1.0, 0.0])
        imgModel = self.resultImg.eval(imgOther)
        self.assertTrue(ft.compareImgFoR(imgModel, imgOther))
        self.assertEqual(imgModel.GetPixelIDTypeAsString(), "64-bit float")
        X, Y = ft.getVoxelCentresGrid(imgOther)
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(imgModel), _gauss2D(X, Y, **self.resultImg.bestValues)))
        self.assertEqual(imgModel[3, 5], float(_gauss2D(*imgOther.TransformIndexToPhysicalPoint([3, 5]), **self.resultImg.bestValues)))
        # a result of an array fit on the grid of an image
        resultArr = ft.fit(_gauss2D, sitk.GetArrayFromImage(self.imgSpot), ft.getVoxelCentresGrid(self.imgSpot), params=spotStart)
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(resultArr.eval(imgOther)), _gauss2D(X, Y, **resultArr.bestValues)))

    def test_fit_result_eval_invalid(self):
        with self.assertRaises(ValueError):
            self.result.eval((self.pos, self.pos))  # two position arrays for a model of one position
        with self.assertRaises(ValueError):
            self.resultImg.eval(self.pos)  # one position array for a model of two positions
        with self.assertRaises(ValueError):
            self.resultImg.eval((np.zeros(3), np.zeros(4)))  # positions of different shapes
        with self.assertRaises(ValueError):
            self.resultImg.eval(ft.createImg([5, 5, 5]))  # image of a wrong dimension
        with self.assertRaises(TypeError):
            self.result.eval("pos")


class test_fit_evalStd(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.pos = np.linspace(-5, 12, 40)
        self.vec = 2.0 * self.pos - 1.0 + rng.normal(0, 0.3, self.pos.size)
        self.result = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0})
        self.posGauss = np.linspace(-20, 20, 81)
        self.vecGauss = _gauss1D(self.posGauss, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.posGauss.size)
        self.resultGauss = ft.fit(_gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4})

    @staticmethod
    def _lineStd(result, pos):
        """Standard deviation of the line a*x + b from the covariance matrix: sqrt(x^2 * var(a) + 2 * x * cov(a, b) + var(b))."""
        pos = np.asarray(pos, dtype=float)
        return np.sqrt(pos**2 * result.covar[0, 0] + 2 * pos * result.covar[0, 1] + result.covar[1, 1])

    @staticmethod
    def _gaussStd(result, pos, names=("amplitude", "center", "sigma")):
        """Standard deviation of the Gaussian from the covariance matrix of the parameters `names` and the analytic derivatives."""
        amplitude, center, sigma = [result.bestValues[name] for name in ["amplitude", "center", "sigma"]]
        shape = np.exp(-(pos - center)**2 / (2 * sigma**2))
        derivatives = {"amplitude": shape, "center": amplitude * shape * (pos - center) / sigma**2, "sigma": amplitude * shape * (pos - center)**2 / sigma**3}
        jacobian = np.stack([derivatives[name] for name in names], axis=-1)
        idx = [result.varNames.index(name) for name in names]
        return np.sqrt(np.einsum("...j,jk,...k->...", jacobian, result.covar[np.ix_(idx, idx)], jacobian))

    def test_evalStd_line(self):
        # at the positions of the data
        std = self.result.evalStd()
        self.assertEqual((std.shape, std.dtype), (self.pos.shape, np.float64))
        np.testing.assert_allclose(std, self._lineStd(self.result, self.pos), rtol=1E-8)
        # at new positions, of any shape
        posNew = np.linspace(-30, 30, 24)
        np.testing.assert_allclose(self.result.evalStd(posNew), self._lineStd(self.result, posNew), rtol=1E-8)
        std = self.result.evalStd(posNew.reshape(2, 3, 4))
        self.assertEqual(std.shape, (2, 3, 4))
        np.testing.assert_allclose(std, self._lineStd(self.result, posNew).reshape(2, 3, 4), rtol=1E-8)
        np.testing.assert_allclose(self.result.evalStd(posNew.tolist()), self._lineStd(self.result, posNew), rtol=1E-8)
        self.assertAlmostEqual(float(self.result.evalStd(3.0)) / float(self._lineStd(self.result, 3.0)), 1, places=8)
        # at x=0 it is the uncertainty of the intercept, and it is the smallest close to the centre of the data
        self.assertAlmostEqual(float(self.result.evalStd(0.0)) / self.result.params["b"].stderr, 1, places=8)
        self.assertLess(float(self.result.evalStd(self.pos.mean())), self.result.evalStd().min() * 1.001)

    def test_evalStd_dataError(self):
        for absoluteError in [False, True]:
            with self.subTest(absoluteError=absoluteError):
                result = ft.fit(_line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=0.6, absoluteError=absoluteError)
                np.testing.assert_allclose(result.evalStd(), self._lineStd(result, self.pos), rtol=1E-8)
        # with the absolute uncertainties of the data twice as large as the scatter, the standard deviation of the model is twice as large
        np.testing.assert_allclose(result.evalStd() / self.result.evalStd(), 0.6 / np.sqrt(self.result.redChiSquare), rtol=1E-6)

    def test_evalStd_gauss(self):
        np.testing.assert_allclose(self.resultGauss.evalStd(), self._gaussStd(self.resultGauss, self.posGauss), rtol=1E-6, atol=1E-12)
        posFine = np.linspace(-10, 10, 201)
        np.testing.assert_allclose(self.resultGauss.evalStd(posFine), self._gaussStd(self.resultGauss, posFine), rtol=1E-6, atol=1E-12)
        # far from the spot the model and its standard deviation are zero
        self.assertLess(float(self.resultGauss.evalStd(100.0)), 1E-12)

    def test_evalStd_statistical(self):
        """The spread of the fitted model over many noise realisations agrees with the calculated standard deviation."""
        posCheck = np.array([-2.0, 0.5, 1.5, 3.0, 5.0])
        results = [ft.fit(_gauss1D, _gauss1D(self.posGauss, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, self.posGauss.size), self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(300)]
        spread = np.std([result.eval(posCheck) for result in results], axis=0, ddof=1)
        stdMean = np.mean([result.evalStd(posCheck) for result in results], axis=0)
        np.testing.assert_allclose(spread / stdMean, 1, atol=0.15)

    def test_evalStd_fixed(self):
        # a parameter which was not varied does not contribute
        result = ft.fit(_gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": ft.fitParam(1.5, vary=False), "sigma": 4})
        np.testing.assert_allclose(result.evalStd(), self._gaussStd(result, self.posGauss, names=("amplitude", "sigma")), rtol=1E-6, atol=1E-12)
        self.assertLess(result.evalStd(1.5 + 2.5), self.resultGauss.evalStd(1.5 + 2.5))

    def test_evalStd_at_limit(self):
        # a parameter which ended on a limit does not contribute
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vecGauss, self.posGauss, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        self.assertTrue(result.params["amplitude"].atLimit)
        std = result.evalStd()
        self.assertTrue(np.all(np.isfinite(std)))
        np.testing.assert_allclose(std, self._gaussStd(result, self.posGauss, names=("center", "sigma")), rtol=1E-6, atol=1E-12)

    def test_evalStd_not_available(self):
        # undetermined parameters
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(lambda x, a, b: (a + b) * x, self.vec, self.pos, params={"a": 1, "b": 1})
        self.assertIsNone(result.covar)
        for pos, shape in [(None, self.pos.shape), (np.zeros((2, 3)), (2, 3))]:
            std = result.evalStd(pos)
            self.assertEqual(std.shape, shape)
            self.assertTrue(np.all(np.isnan(std)))
        # a fit which did not converge
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4}, solverOptions={"max_nfev": 1})
        self.assertTrue(np.all(np.isnan(result.evalStd())))

    def test_evalStd_image(self):
        imgSpot = _createSpotImg(noise=0.2)
        result = ft.fit(_gauss2D, imgSpot, params=spotStart, dataRange=(5, None))
        resultArr = ft.fit(_gauss2D, sitk.GetArrayFromImage(imgSpot), ft.getVoxelCentresGrid(imgSpot), params=spotStart, dataRange=(5, None))
        # at the voxels of the data image, also for the voxels excluded from the fit
        imgStd = result.evalStd()
        self.assertIsInstance(imgStd, sitk.Image)
        self.assertTrue(ft.compareImgFoR(imgStd, imgSpot))
        self.assertEqual(imgStd.GetPixelIDTypeAsString(), "64-bit float")
        arrStd = sitk.GetArrayFromImage(imgStd)
        self.assertTrue(np.all(np.isfinite(arrStd)) and np.all(arrStd >= 0))
        self.assertTrue(np.array_equal(arrStd, resultArr.evalStd()))
        self.assertGreater(arrStd.max(), 0.01)
        # the same as from the model with the parameters changed by the derivatives: compare with arrays of positions
        X, Y = ft.getVoxelCentresGrid(imgSpot)
        np.testing.assert_allclose(arrStd[40:45, 50:55], result.evalStd((X[40:45, 50:55], Y[40:45, 50:55])), rtol=1E-12)
        # on the grid of another image
        imgOther = ft.createImg([30, 20], spacing=[0.25, 1.0], origin=[-3.0, -10.0], dtype="int16")
        imgOther.SetDirection([0.0, -1.0, 1.0, 0.0])
        imgStdOther = result.evalStd(imgOther)
        self.assertTrue(ft.compareImgFoR(imgStdOther, imgOther))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(imgStdOther), result.evalStd(ft.getVoxelCentresGrid(imgOther))))

    def test_evalStd_invalid(self):
        with self.assertRaises(ValueError):
            self.result.evalStd((self.pos, self.pos))
        with self.assertRaises(ValueError):
            self.result.evalStd(ft.createImg([5, 5, 5]))
        with self.assertRaises(TypeError):
            self.result.evalStd("pos")


class test_fit_derive(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.values = self.result.bestValues
        self.covar = {(name1, name2): self.result.covar[idx1, idx2] for idx1, name1 in enumerate(self.result.varNames) for idx2, name2 in enumerate(self.result.varNames)}

    def test_derive_single_parameter(self):
        # the parameter itself
        value, uncertainty = self.result.derive(lambda sigma: sigma)
        self.assertIsInstance(value, float)
        self.assertIsInstance(uncertainty, float)
        self.assertEqual(value, self.values["sigma"])
        self.assertAlmostEqual(uncertainty / self.result.params["sigma"].stderr, 1, places=7)
        # the full width at half maximum
        value, uncertainty = self.result.derive(lambda sigma: 2.355 * sigma)
        self.assertEqual(value, 2.355 * self.values["sigma"])
        self.assertAlmostEqual(uncertainty / (2.355 * self.result.params["sigma"].stderr), 1, places=7)
        # a non-linear function: d(sigma^2) = 2 * sigma * d(sigma)
        value, uncertainty = self.result.derive(lambda sigma: sigma**2)
        self.assertEqual(value, self.values["sigma"]**2)
        self.assertAlmostEqual(uncertainty / (2 * self.values["sigma"] * self.result.params["sigma"].stderr), 1, places=7)

    def test_derive_two_parameters(self):
        amplitude, sigma = self.values["amplitude"], self.values["sigma"]
        varAmplitude, varSigma, covarAmplitudeSigma = self.covar["amplitude", "amplitude"], self.covar["sigma", "sigma"], self.covar["amplitude", "sigma"]
        self.assertLess(self.result.correl[0, 2], -0.5)  # the amplitude and the sigma are correlated
        cases = {"sum": (lambda amplitude, sigma: amplitude + sigma, amplitude + sigma, varAmplitude + varSigma + 2 * covarAmplitudeSigma),
                 "difference": (lambda amplitude, sigma: amplitude - sigma, amplitude - sigma, varAmplitude + varSigma - 2 * covarAmplitudeSigma),
                 "product": (lambda amplitude, sigma: amplitude * sigma, amplitude * sigma, sigma**2 * varAmplitude + amplitude**2 * varSigma + 2 * amplitude * sigma * covarAmplitudeSigma),
                 "ratio": (lambda amplitude, sigma: amplitude / sigma, amplitude / sigma, varAmplitude / sigma**2 + amplitude**2 / sigma**4 * varSigma - 2 * amplitude / sigma**3 * covarAmplitudeSigma),
                 "arguments in other order": (lambda sigma, amplitude: amplitude * sigma, amplitude * sigma, sigma**2 * varAmplitude + amplitude**2 * varSigma + 2 * amplitude * sigma * covarAmplitudeSigma)}
        for caseName, (func, valueExpected, varianceExpected) in cases.items():
            with self.subTest(case=caseName):
                value, uncertainty = self.result.derive(func)
                self.assertAlmostEqual(value, valueExpected, places=12)
                self.assertAlmostEqual(uncertainty / np.sqrt(varianceExpected), 1, places=7)
        # the integral of the Gaussian, amplitude * sigma * sqrt(2 * pi): the correlation makes its uncertainty smaller than without the correlation
        _, uncertainty = self.result.derive(lambda amplitude, sigma: amplitude * sigma * np.sqrt(2 * np.pi))
        self.assertLess(uncertainty, np.sqrt(2 * np.pi) * np.sqrt(sigma**2 * varAmplitude + amplitude**2 * varSigma))

    def test_derive_all_parameters(self):
        value, uncertainty = self.result.derive(lambda amplitude, center, sigma: amplitude + 2 * center - 3 * sigma)
        weights = np.array([1, 2, -3])
        self.assertAlmostEqual(value, self.values["amplitude"] + 2 * self.values["center"] - 3 * self.values["sigma"], places=12)
        self.assertAlmostEqual(uncertainty / np.sqrt(weights @ self.result.covar @ weights), 1, places=7)

    def test_derive_statistical(self):
        """The spread of a derived quantity over many noise realisations agrees with the calculated uncertainty."""
        results = [ft.fit(_gauss1D, _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, self.pos.size), self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(300)]
        derived = [result.derive(lambda amplitude, sigma: amplitude * sigma * np.sqrt(2 * np.pi)) for result in results]
        self.assertAlmostEqual(np.std([value for value, _ in derived], ddof=1) / np.mean([uncertainty for _, uncertainty in derived]), 1, delta=0.15)

    def test_derive_fixed(self):
        result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": ft.fitParam(1.5, vary=False), "sigma": 4})
        # a quantity depending only on a parameter which was not varied has no uncertainty
        self.assertEqual(result.derive(lambda center: 2 * center), (3.0, 0.0))
        # the fixed parameter does not contribute to the uncertainty
        value, uncertainty = result.derive(lambda center, sigma: center + 2 * sigma)
        self.assertAlmostEqual(value, 1.5 + 2 * result.bestValues["sigma"], places=12)
        self.assertAlmostEqual(uncertainty / (2 * result.params["sigma"].stderr), 1, places=8)

    def test_derive_at_limit(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        # the parameter on the limit is taken as fixed
        value, uncertainty = result.derive(lambda amplitude: 2 * amplitude)
        self.assertAlmostEqual(value, 13, places=8)
        self.assertEqual(uncertainty, 0)
        value, uncertainty = result.derive(lambda amplitude, sigma: amplitude + sigma)
        self.assertAlmostEqual(uncertainty / result.params["sigma"].stderr, 1, places=7)

    def test_derive_constant(self):
        self.assertEqual(self.result.derive(lambda: 5), (5.0, 0.0))

    def test_derive_array(self):
        # a function returning an array gives arrays of the values and of the uncertainties
        value, uncertainty = self.result.derive(lambda amplitude, sigma: np.array([[amplitude, sigma, 2.355 * sigma], [amplitude + sigma, 1.0, sigma**2]]))
        self.assertEqual((value.shape, uncertainty.shape, value.dtype, uncertainty.dtype), ((2, 3), (2, 3), np.float64, np.float64))
        amplitude, sigma = self.values["amplitude"], self.values["sigma"]
        stderrAmplitude, stderrSigma = self.result.params["amplitude"].stderr, self.result.params["sigma"].stderr
        np.testing.assert_allclose(value, [[amplitude, sigma, 2.355 * sigma], [amplitude + sigma, 1.0, sigma**2]], rtol=1E-12)
        uncertaintySum = np.sqrt(self.covar["amplitude", "amplitude"] + self.covar["sigma", "sigma"] + 2 * self.covar["amplitude", "sigma"])
        np.testing.assert_allclose(uncertainty, [[stderrAmplitude, stderrSigma, 2.355 * stderrSigma], [uncertaintySum, 0, 2 * sigma * stderrSigma]], rtol=1E-7, atol=1E-12)
        # the model at given positions as a derived quantity has the same uncertainty as from evalStd
        posCheck = np.array([0.0, 1.5, 4.0])
        value, uncertainty = self.result.derive(lambda amplitude, center, sigma: _gauss1D(posCheck, amplitude, center, sigma))
        np.testing.assert_allclose(value, self.result.eval(posCheck), rtol=1E-12)
        np.testing.assert_allclose(uncertainty, self.result.evalStd(posCheck), rtol=1E-12)

    def test_derive_not_available(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}, solverOptions={"max_nfev": 1})
        value, uncertainty = result.derive(lambda sigma: 2.355 * sigma)
        self.assertEqual(value, 2.355 * result.bestValues["sigma"])
        self.assertTrue(np.isnan(uncertainty))
        value, uncertainty = result.derive(lambda amplitude, sigma: np.array([amplitude, sigma]))
        self.assertTrue(np.all(np.isfinite(value)) and np.all(np.isnan(uncertainty)) and uncertainty.shape == (2,))

    def test_derive_invalid(self):
        with self.assertRaises(TypeError):
            self.result.derive("2.355 * sigma")  # type: ignore
        with self.assertRaises(ValueError):
            self.result.derive(lambda sigmaX: 2.355 * sigmaX)  # not a parameter of the model
        with self.assertRaises(ValueError):
            self.result.derive(lambda x, sigma: x * sigma)  # the position is not a parameter
        with self.assertRaises(TypeError):
            self.result.derive(lambda *values: sum(values))
        with self.assertRaises(TypeError):
            self.result.derive(lambda **values: values["sigma"])
        with self.assertRaises(TypeError):
            self.result.derive(lambda sigma: "wide")
        with self.assertRaises(TypeError):
            self.result.derive(lambda sigma: None)


class test_fit_report(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.params = {"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=1E-6)}
        self.result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params)

    def test_report(self):
        report = self.result.report()
        self.assertIsInstance(report, str)
        lines = report.split("\n")
        self.assertEqual(lines[0], "Fit of the model function '_gauss1D' with the method 'trf': converged")
        self.assertEqual(lines[1].split(), ["message:"] + self.result.message.split())
        self.assertEqual(lines[2].split(), ["data", "points", "used/all:", "81/81"])
        self.assertEqual(lines[3].split(), ["varied", "parameters:", "3"])
        self.assertEqual(lines[4].split(), ["model", "evaluations:", str(self.result.nFev)])
        self.assertEqual(lines[5].split(), ["chi-square:", f"{self.result.chiSquare:.4g}"])
        self.assertEqual(lines[6].split(), ["reduced", "chi-square:", f"{self.result.redChiSquare:.4g}"])
        self.assertEqual(lines[7].strip(), "parameters:")
        for line, (name, param) in zip(lines[8:11], self.result.params.items()):
            self.assertEqual(line.split()[:5], [name, "=", f"{param.value:.6g}", "+/-", f"{param.stderr:.3g}"])
            self.assertIn(f"start value {param.initValue:.6g}", line)
        self.assertNotIn("limits", lines[8])
        self.assertTrue(lines[10].endswith("limits [1e-06, inf]"))
        self.assertEqual(lines[11].strip(), "correlations:")
        self.assertEqual(lines[12].split(), ["amplitude,", "sigma", "=", f"{self.result.correl[0, 2]:.3f}"])
        self.assertEqual(len(lines), 13)  # the correlations of the centre with the other parameters are below 0.1 and are not listed
        # all the lines after the first one are indented with a tabulator, and the lines of the parameters and of the correlations with two
        self.assertTrue(all(line.startswith("\t") for line in lines[1:]))
        self.assertEqual([line.startswith("\t\t") for line in lines[1:]], [False] * 7 + [True] * 3 + [False] + [True])
        self.assertNotIn("    ", "".join(line[:4] for line in lines))

    def test_report_used_points(self):
        result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataRange=(1, None))
        self.assertIn(f"data points used/all: {int((self.vec >= 1).sum())}/81", result.report())

    def test_report_fixed_and_limits(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": ft.fitParam(1.5, vary=False), "sigma": ft.fitParam(4, min=1E-6, max=100)})
        lines = [line.strip() for line in result.report().split("\n")]
        self.assertIn("amplitude = 6.5 (at the upper limit), start value 5, limits [-inf, 6.5]", lines)
        self.assertIn("center    = 1.5 (fixed)", lines)
        self.assertTrue(any(line.startswith("sigma     = ") and line.endswith("limits [1e-06, 100]") for line in lines))
        self.assertNotIn("correlations:", lines)  # a single parameter with an uncertainty
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_line, 2 * self.pos - 1 + np.random.default_rng(0).normal(0, 0.1, self.pos.size), self.pos, params={"a": 1, "b": ft.fitParam(1, min=0)})
        self.assertIn("(at the lower limit), start value 1, limits [0, inf]", result.report())

    def test_report_correlations(self):
        # only the correlations of at least 0.1 are listed
        result = ft.fit(_gauss2D, _createSpotImg(noise=0.2), params=spotStart, dataRange=(5, None))
        lines = [line.strip() for line in result.report().split("\n")]
        correlations = [float(line.split("=")[1]) for line in lines[lines.index("correlations:") + 1:]]
        correlationsAll = result.correl[np.triu_indices(6, k=1)]
        self.assertTrue(0 < len(correlations) < len(correlationsAll))
        self.assertTrue(all(abs(correlation) >= 0.1 for correlation in correlations))
        self.assertEqual(len(correlations), int((np.abs(correlationsAll) >= 0.1).sum()))
        # the correlations are sorted by the absolute value: a polynomial with strongly correlated coefficients
        pos = np.linspace(1, 10, 40)
        vec = 1 + 2 * pos + 0.5 * pos**2 + 0.1 * pos**3 + np.random.default_rng(0).normal(0, 0.5, pos.size)
        result = ft.fit(lambda x, a, b, c, d: a + b * x + c * x**2 + d * x**3, vec, pos, params={"a": 0, "b": 1, "c": 1, "d": 1})
        lines = [line.strip() for line in result.report().split("\n")]
        pairs = [line.split("=")[0].strip() for line in lines[lines.index("correlations:") + 1:]]
        correlations = [float(line.split("=")[1]) for line in lines[lines.index("correlations:") + 1:]]
        self.assertEqual(len(correlations), 6)
        self.assertEqual(correlations, sorted(correlations, key=lambda correlation: -abs(correlation)))
        self.assertNotEqual(pairs, sorted(pairs))
        self.assertEqual(pairs[0], "c, d")
        self.assertEqual(correlations[0], round(result.correl[2, 3], 3))

    def test_report_not_converged(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, solverOptions={"max_nfev": 1})
        report = result.report()
        self.assertIn("NOT converged", report.split("\n")[0])
        self.assertEqual(report.count("(uncertainty not calculated)"), 3)
        self.assertNotIn("correlations:", report)

    def test_report_lambda(self):
        result = ft.fit(lambda x, a, b: a * x + b, 2 * self.pos + 1, self.pos, params={"a": 1, "b": 0})
        self.assertIn("model function '<lambda>'", result.report())

    def test_fit_displayInfo(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="INFO") as logs:
            result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, displayInfo=True)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "INFO")
        self.assertEqual(logs.records[0].getMessage(), result.report())
        with self.assertNoLogs(ft.Miscellaneous.fit._logger, level="INFO"):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params)
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, displayInfo=False)


class test_fit_noConvergence(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def _assertNotConverged(self, result):
        self.assertFalse(result.success)
        self.assertIsNone(result.covar)
        self.assertIsNone(result.correl)
        for param in result.params.values():
            self.assertTrue(np.isnan(param.stderr))
            self.assertTrue(np.isfinite(param.value))
        self.assertTrue(np.isfinite(result.chiSquare))
        self.assertEqual(result.bestFit.shape, self.vec.shape)

    def test_fit_max_evaluations(self):
        for limited in [False, True]:
            with self.subTest(limited=limited):
                with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
                    result = ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=1E-6 if limited else -np.inf)}, solverOptions={"max_nfev": 1})
                self.assertIn("did not converge", logs.output[0])
                self._assertNotConverged(result)
                self.assertIn("maximum number of function evaluations", result.message)

    def test_fit_model_error_during_fit(self):
        def modelFailing(x, a, b):
            if b > 1.2:
                raise ZeroDivisionError("division by zero in the model")
            return a * x + b

        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(modelFailing, 2 * self.pos + 5, self.pos, params={"a": 1, "b": 1})
        self._assertNotConverged(result)
        self.assertIn("ZeroDivisionError: division by zero in the model", result.message)

    def test_fit_model_nonfinite_everywhere(self):
        # a model which is finite only for the start values: no step and no derivative can be calculated
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(lambda x, a, b: a * x + (0.0 if b == 1 else np.nan), 2 * self.pos - 5, self.pos, params={"a": 1, "b": 1})
        self._assertNotConverged(result)
        self.assertIn("non-finite values", result.message)
        self.assertEqual(result.bestValues, {"a": 1.0, "b": 1.0})

    def test_fit_start_overflow(self):
        # start values so far from the data that the sum of the squared residuals overflows
        pos = np.linspace(0, 100, 60)
        with np.errstate(over="ignore", invalid="ignore"), self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(lambda x, a, k: a * np.exp(k * x), 3 * np.exp(0.05 * pos), pos, params={"a": 1, "k": 5}, solverOptions={"method": "trf"})
        self.assertFalse(result.success)
        self.assertIsNone(result.covar)
        self.assertTrue(all(np.isfinite(value) for value in result.bestValues.values()))

        # the same with a model raising an error for all other parameter values: the start values are returned
        def modelHuge(x, a, b):
            if (a, b) != (1.0, 1.0):
                raise ArithmeticError("the model works only for the start values")
            return np.full(x.size, 1E200)

        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(modelHuge, 2 * pos, pos, params={"a": 1, "b": 1})
        self.assertFalse(result.success)
        self.assertEqual(result.bestValues, {"a": 1.0, "b": 1.0})
        self.assertIn("ArithmeticError", result.message)


class test_fit_robustness(unittest.TestCase):
    """Cases found in the review of the fitting code, in which the fit gave wrong or no results."""

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.valuesTrue = {"amplitude": 7.0, "center": 1.5, "sigma": 2.5, "offset": 0.3}
        self.vec = ft.modelGauss1D(self.pos, **self.valuesTrue) + np.random.default_rng(1).normal(0, 0.1, self.pos.size)
        self.params = {"amplitude": 5, "center": 0, "sigma": 4, "offset": 0}
        self.result = ft.fit(ft.modelGauss1D, self.vec, self.pos, params=self.params)

    def test_fit_nonfinite_trial_steps(self):
        """A trial step, for which the model is non-finite, is rejected by the solver and the fit goes on."""
        pos = np.linspace(0.1, 10, 50)
        vec = 2 * np.sqrt(pos - 0.05)
        cases = {"no limits": {"a": 1, "b": -1}, "limits": {"a": ft.fitParam(1, min=0), "b": ft.fitParam(-1, max=0.09)}}
        for caseName, params in cases.items():
            with self.subTest(case=caseName):
                with np.errstate(invalid="ignore"):
                    result = ft.fit(lambda x, a, b: a * np.sqrt(x - b), vec, pos, params=params)
                self.assertTrue(result.success)
                np.testing.assert_allclose(list(result.bestValues.values()), [2, 0.05], rtol=1E-6)
        # a logarithm with the optimum close to the edge of its domain
        with np.errstate(invalid="ignore", divide="ignore"):
            result = ft.fit(lambda x, a, b: a * x + np.log(1.2 - b), 2 * self.pos - 5, self.pos, params={"a": 1, "b": 1})
        self.assertTrue(result.success)
        np.testing.assert_allclose(list(result.bestValues.values()), [2, 1.2 - np.exp(-5)], rtol=1E-6)

    def test_fit_uncertainties_small_parameters(self):
        """The uncertainties do not depend on the units of the positions, down to parameters of the order of 1E-6."""
        for scale in [1E-3, 1E-5, 1E-6]:
            with self.subTest(scale=scale):
                result = ft.fit(ft.modelGauss1D, self.vec, self.pos * scale, params={**self.params, "sigma": 4 * scale})
                self.assertTrue(result.success)
                for name, scaleParam in {"amplitude": 1, "center": scale, "sigma": scale, "offset": 1}.items():
                    self.assertAlmostEqual(result.bestValues[name] / scaleParam / self.result.bestValues[name], 1, delta=1E-4, msg=name)
                    self.assertAlmostEqual(result.params[name].stderr / scaleParam / self.result.params[name].stderr, 1, delta=2E-3, msg=name)

    def test_fit_uncertainties_large_parameters(self):
        # a centre far from zero
        result = ft.fit(ft.modelGauss1D, self.vec, self.pos + 1E6, params={**self.params, "center": 1E6})
        self.assertTrue(result.success)
        for name in self.params:
            self.assertAlmostEqual(result.params[name].stderr / self.result.params[name].stderr, 1, delta=1E-3, msg=name)

    def test_fit_uncertainties_diff_step(self):
        """The model uncertainty and the derived quantities of a fit made with the relative step of the derivatives (diff_step)."""
        result = ft.fit(ft.modelGauss1D, self.vec, self.pos * 1E-9, params={**self.params, "sigma": 4E-9}, solverOptions={"diff_step": 1E-8})
        self.assertTrue(result.success)
        posCheck = np.array([0.0, 1.5, 5.0])
        np.testing.assert_allclose(result.evalStd(posCheck * 1E-9), self.result.evalStd(posCheck), rtol=1E-4)
        value, uncertainty = result.derive(lambda sigma: 1 / sigma)
        valueExpected, uncertaintyExpected = self.result.derive(lambda sigma: 1 / sigma)
        self.assertAlmostEqual(value / (valueExpected * 1E9), 1, delta=1E-4)
        self.assertAlmostEqual(uncertainty / (uncertaintyExpected * 1E9), 1, delta=1E-4)

    def test_fit_scaling_data_start_zero(self):
        """Data of very small or very large values fitted with a parameter starting from zero (the offset)."""
        for scale in [1E-15, 1E-10, 1E8, 1E12, 1E15]:
            with self.subTest(scale=scale):
                result = ft.fit(ft.modelGauss1D, self.vec * scale, self.pos, params={"amplitude": 5 * scale, "center": 0, "sigma": 4})
                self.assertTrue(result.success)
                self.assertEqual(result.initValues["offset"], 0)
                for name, scaleParam in {"amplitude": scale, "center": 1, "sigma": 1, "offset": scale}.items():
                    self.assertAlmostEqual(result.bestValues[name] / scaleParam / self.result.bestValues[name], 1, delta=1E-5, msg=name)
                    self.assertAlmostEqual(result.params[name].stderr / scaleParam / self.result.params[name].stderr, 1, delta=1E-3, msg=name)

    def test_fit_at_limit_large_image(self):
        """A parameter ending on its limit is recognised also for many data points, when the limit is only weakly active."""
        img = ft.createImg([300, 300], spacing=[1 / 3, 0.8 / 3], origin=[-50.0, -40.0], dtype="float64")
        # noise for which the offset fitted without the limit is negative by a tenth of its uncertainty (seed 0) and positive (seed 3)
        for seed, atLimitExpected in {0: True, 3: False}.items():
            with self.subTest(seed=seed):
                imgSpot = ft.createImgFromFunction(img, lambda x, y: ft.modelGauss2D(x, y, 10, 2, -3, 3, 5, 30, 0) + np.random.default_rng(seed).normal(0, 0.2, x.shape))
                params = ft.guessGauss2D(imgSpot)
                resultFree = ft.fit(ft.modelGauss2D, imgSpot, params=params)
                self.assertEqual(resultFree.bestValues["offset"] < 0, atLimitExpected)
                self.assertLess(abs(resultFree.bestValues["offset"]), 2 * resultFree.params["offset"].stderr)
                params["offset"] = ft.fitParam(1, min=0)
                if atLimitExpected:
                    with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
                        result = ft.fit(ft.modelGauss2D, imgSpot, params=params)
                else:
                    result = ft.fit(ft.modelGauss2D, imgSpot, params=params)
                self.assertEqual(result.params["offset"].atLimit, atLimitExpected)
                self.assertEqual(bool(np.isnan(result.params["offset"].stderr)), atLimitExpected)
                self.assertTrue(np.isfinite(result.params["sigmaX"].stderr))

    def test_fit_close_to_limit(self):
        # an optimum inside the limits but closer to a limit than its uncertainty is not on the limit
        resultFree = ft.fit(_line, 2 * self.pos - 1 + np.random.default_rng(0).normal(0, 0.1, self.pos.size), self.pos, params={"a": 1, "b": 0})
        limit = resultFree.bestValues["b"] - 0.01 * resultFree.params["b"].stderr
        result = ft.fit(_line, 2 * self.pos - 1 + np.random.default_rng(0).normal(0, 0.1, self.pos.size), self.pos, params={"a": 1, "b": ft.fitParam(0, min=limit)})
        self.assertFalse(result.params["b"].atLimit)
        self.assertAlmostEqual(result.bestValues["b"], resultFree.bestValues["b"], delta=1E-3 * resultFree.params["b"].stderr)
        self.assertAlmostEqual(result.params["b"].stderr / resultFree.params["b"].stderr, 1, delta=1E-3)

    def test_fit_at_limit_correlated(self):
        """A parameter strongly correlated with a parameter on its limit is not taken as being on its own limit."""
        pos = np.linspace(1000, 1010, 41)  # positions far from zero: the slope and the intercept of a line are strongly correlated
        vec = 2 * pos - 1 + np.random.default_rng(0).normal(0, 0.1, pos.size)
        resultFree = ft.fit(_line, vec, pos, params={"a": 1, "b": 0})
        self.assertLess(resultFree.correl[0, 1], -0.9999)
        # the intercept limited below its best value by half of its uncertainty
        limitB = resultFree.bestValues["b"] - 0.5 * resultFree.params["b"].stderr
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            resultLimited = ft.fit(_line, vec, pos, params={"a": 1, "b": ft.fitParam(limitB - 10, max=limitB)})
        self.assertTrue(resultLimited.params["b"].atLimit)
        self.assertFalse(resultLimited.params["a"].atLimit)
        # additionally a limit of the slope, which is not reached: it is closer to the fitted slope than a tenth of the uncertainty
        # of the slope fitted without limits, but far in the units of its uncertainty for the intercept kept on the limit
        limitA = resultLimited.bestValues["a"] - 0.05 * resultFree.params["a"].stderr
        self.assertGreater(limitA, resultFree.bestValues["a"])
        self.assertGreater(resultLimited.bestValues["a"] - limitA, 5 * resultLimited.params["a"].stderr)
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
            result = ft.fit(_line, vec, pos, params={"a": ft.fitParam(limitA + 1, min=limitA), "b": ft.fitParam(limitB - 10, max=limitB)})
        self.assertIn("['b'] ended on a limit", logs.output[0])
        self.assertTrue(result.params["b"].atLimit)
        self.assertFalse(result.params["a"].atLimit)
        self.assertAlmostEqual(result.bestValues["a"] / resultLimited.bestValues["a"], 1, delta=1E-9)
        self.assertAlmostEqual(result.params["a"].stderr / resultLimited.params["a"].stderr, 1, delta=1E-3)

    def test_fit_masked_arrays(self):
        """The masked elements of numpy masked arrays are not used."""
        isMasked = np.abs(self.pos + 10) < 1
        vecMasked = np.ma.masked_array(self.vec.copy(), mask=isMasked)
        vecMasked.data[isMasked] = 1000
        resultExpected = ft.fit(ft.modelGauss1D, self.vec[~isMasked], self.pos[~isMasked], params=self.params)
        result = ft.fit(ft.modelGauss1D, vecMasked, self.pos, params=self.params)
        self.assertEqual(result.nData, int((~isMasked).sum()))
        self.assertTrue(np.array_equal(result.usedMask, ~isMasked))
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)
        # masked uncertainties of the data
        errorMasked = np.ma.masked_array(np.full(self.vec.size, 0.1), mask=isMasked)
        result = ft.fit(ft.modelGauss1D, self.vec, self.pos, params=self.params, dataError=errorMasked)
        self.assertTrue(np.array_equal(result.usedMask, ~isMasked))
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)

    def test_fit_nonfinite_positions(self):
        # points with non-finite positions are not used
        pos = self.pos.copy()
        pos[[3, 50]] = np.nan
        pos[60] = np.inf
        isUsed = np.isfinite(pos)
        result = ft.fit(ft.modelGauss1D, self.vec, pos, params=self.params)
        self.assertTrue(np.array_equal(result.usedMask, isUsed))
        resultExpected = ft.fit(ft.modelGauss1D, self.vec[isUsed], self.pos[isUsed], params=self.params)
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)
        # masked positions
        result = ft.fit(ft.modelGauss1D, self.vec, np.ma.masked_array(self.pos, mask=~isUsed), params=self.params)
        self.assertTrue(np.array_equal(result.usedMask, isUsed))

    def test_fit_model_reusing_array(self):
        """A model function returning the same array at every call."""
        work = np.empty(self.pos.size)

        def modelReusingArray(x, amplitude, center, sigma, offset):
            out = work[:x.size] if x.size <= work.size else np.empty(x.size)
            out[:] = ft.modelGauss1D(x, amplitude, center, sigma, offset)
            return out

        result = ft.fit(modelReusingArray, self.vec, self.pos, params=self.params)
        np.testing.assert_allclose(list(result.bestValues.values()), list(self.result.bestValues.values()), rtol=1E-9)
        np.testing.assert_allclose(result.covar, self.result.covar, rtol=1E-6, atol=1E-12)
        self.assertGreater(result.evalStd().max(), 0.01)
        np.testing.assert_allclose(result.evalStd(), self.result.evalStd(), rtol=1E-6)
        np.testing.assert_allclose(result.bestFit, self.result.bestFit, rtol=1E-9)

    def test_fit_input_not_shared(self):
        """The result does not change when the arrays given to the fit are changed afterwards."""
        vec, pos, error = self.vec.copy(), self.pos.copy(), np.full(self.vec.size, 0.1)
        result = ft.fit(ft.modelGauss1D, vec, pos, params=self.params, dataError=error)
        self.assertFalse(np.shares_memory(result.data, vec) or np.shares_memory(result.pos, pos))
        vec[:] = 0
        pos[:] = 0
        error[:] = 0
        self.assertTrue(np.array_equal(result.data, self.vec))
        self.assertTrue(np.array_equal(result.pos, self.pos))
        np.testing.assert_allclose(result.bestFit, self.result.bestFit, rtol=1E-9)
        np.testing.assert_allclose(result.residual, self.result.residual, rtol=1E-6, atol=1E-9)
        np.testing.assert_allclose(result.evalStd(), self.result.evalStd(), rtol=1E-5)

    def test_fit_model_modifying_positions(self):
        # the positions given to the model function are read-only
        def modelInPlace(x, amplitude, center, sigma, offset):
            x -= center
            return amplitude * np.exp(-x**2 / (2 * sigma**2)) + offset

        with self.assertRaises(ValueError):
            ft.fit(modelInPlace, self.vec, self.pos.copy(), params=self.params)

    def test_fit_image4D_mask(self):
        rng = np.random.default_rng(0)
        shape = (3, 4, 5, 6)
        T, Z, Y, X = np.meshgrid(*[np.arange(size, dtype=float) for size in shape], indexing="ij")
        arr = 1 + 2 * X - 0.5 * T + rng.normal(0, 0.1, shape)
        img = sitk.GetImageFromArray(arr, isVector=False)
        mask = (X + Y + Z + T) % 3 < 2
        imgMask = sitk.GetImageFromArray(mask.astype("uint8"), isVector=False)
        result = ft.fit(lambda x, y, z, t, a, b, c: a + b * x + c * t, img, params={"a": 0, "b": 1, "c": 1}, mask=imgMask)
        self.assertEqual(result.nData, int(mask.sum()))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask).astype(bool), mask))
        resultExpected = ft.fit(lambda x, y, z, t, a, b, c: a + b * x + c * t, arr[mask], (X[mask], Y[mask], Z[mask], T[mask]), params={"a": 0, "b": 1, "c": 1})
        np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)
        self.assertEqual(result.bestFit.GetSize(), img.GetSize())
        # a mask together with a range of the data values
        result = ft.fit(lambda x, y, z, t, a, b, c: a + b * x + c * t, img, params={"a": 0, "b": 1, "c": 1}, mask=imgMask, dataRange=(2, None))
        self.assertEqual(result.nData, int((mask & (arr >= 2)).sum()))
        # a mask which is not binary
        with self.assertRaises(TypeError):
            ft.fit(lambda x, y, z, t, a, b, c: a + b * x + c * t, img, params={"a": 0, "b": 1, "c": 1}, mask=sitk.GetImageFromArray((2 * mask).astype("uint8"), isVector=False))
        with self.assertRaises(TypeError):
            ft.fit(lambda x, y, z, t, a, b, c: a + b * x + c * t, img, params={"a": 0, "b": 1, "c": 1}, mask=sitk.GetImageFromArray(mask.astype("float32"), isVector=False))


class test_fit_solverOptions(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.params = {"amplitude": 5, "center": 0, "sigma": 4}
        self.result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params)

    def test_fit_method(self):
        for method in ["lm", "trf", "dogbox"]:
            with self.subTest(method=method):
                result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, solverOptions={"method": method})
                self.assertEqual(result.method, method)
                np.testing.assert_allclose(list(result.bestValues.values()), list(self.result.bestValues.values()), rtol=1E-6)
                np.testing.assert_allclose(result.covar, self.result.covar, rtol=1E-4, atol=1E-10)

    def test_fit_tolerance(self):
        result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, solverOptions={"ftol": 1E-3, "xtol": 1E-3})
        self.assertTrue(result.success)
        self.assertLess(result.nFev, self.result.nFev)

    def test_fit_jacobian_options(self):
        def jacobian(values):
            amplitude, center, sigma = values
            shape = np.exp(-(self.pos - center)**2 / (2 * sigma**2))
            return np.stack([shape, amplitude * shape * (self.pos - center) / sigma**2, amplitude * shape * (self.pos - center)**2 / sigma**3], axis=1)

        for optionsName, options in {"3-point": {"jac": "3-point"}, "2-point": {"jac": "2-point"}, "diff_step": {"diff_step": 1E-6}, "analytic": {"jac": jacobian}}.items():
            with self.subTest(solverOptions=optionsName):
                result = ft.fit(_gauss1D, self.vec, self.pos, params=self.params, solverOptions=options)
                np.testing.assert_allclose(list(result.bestValues.values()), list(self.result.bestValues.values()), rtol=1E-6)
                np.testing.assert_allclose(result.covar, self.result.covar, rtol=1E-3, atol=1E-8)

    def test_fit_robust_loss(self):
        # a fit with a robust loss function is less sensitive to outliers
        vec = self.vec.copy()
        vec[[10, 30, 60]] += 5
        resultLeastSquares = ft.fit(_gauss1D, vec, self.pos, params=self.params)
        resultRobust = ft.fit(_gauss1D, vec, self.pos, params=self.params, solverOptions={"loss": "soft_l1", "f_scale": 0.1, "method": "trf"})
        self.assertTrue(resultRobust.success)
        for name in self.params:
            self.assertLess(abs(resultRobust.bestValues[name] - self.result.bestValues[name]), abs(resultLeastSquares.bestValues[name] - self.result.bestValues[name]), msg=name)
        # the same values as from the solver used directly
        solverResult = least_squares(lambda values: _gauss1D(self.pos, *values) - vec, [5, 0, 4], loss="soft_l1", f_scale=0.1, method="trf", x_scale="jac", gtol=None)
        np.testing.assert_allclose(list(resultRobust.bestValues.values()), solverResult.x, rtol=1E-5)

    def test_fit_solverOptions_invalid(self):
        optionsInvalid = {"unknown option": ({"maxIterations": 10}, ValueError), "bounds": ({"bounds": (0, 1)}, ValueError), "x0": ({"x0": [1, 2, 3]}, ValueError),
                          "unknown method": ({"method": "leastsq"}, ValueError), "not dict": ([("max_nfev", 10)], TypeError), "complex step": ({"jac": "cs"}, ValueError)}
        for optionsName, (options, error) in optionsInvalid.items():
            with self.subTest(solverOptions=optionsName):
                with self.assertRaises(error):
                    ft.fit(_gauss1D, self.vec, self.pos, params=self.params, solverOptions=options)  # type: ignore
        # the Levenberg-Marquardt method cannot be used with limits
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=0)}, solverOptions={"method": "lm"})


class test_fit_invalid(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = _gauss1D(self.pos, 7.0, 1.5, 2.5)
        self.params = {"amplitude": 5, "center": 0, "sigma": 4}
        self.imgSpot = _createSpotImg()
        self.arrSpot = sitk.GetArrayFromImage(self.imgSpot)
        self.posSpot = ft.getVoxelCentresGrid(self.imgSpot)

    def test_fit_invalid_func(self):
        with self.assertRaises(TypeError):
            ft.fit("_gauss1D", self.vec, self.pos, params=self.params)  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(lambda x, *values: _gauss1D(x, *values), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(lambda x, **values: _gauss1D(x, **values), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(np.vectorize(_gauss1D), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(lambda *, x, a: a * x, self.vec, self.pos, params={"a": 1})  # keyword-only position
        with self.assertRaises(ValueError):
            ft.fit(lambda x: x, self.vec, self.pos)  # no parameters
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a: a * x, self.arrSpot, self.posSpot, params={"a": 1})  # two positions given for a model of one position and one parameter

    def test_fit_invalid_data(self):
        for data in ["data", "5.0", [1 + 2j] * 81, [None] * 81, self.vec > 1]:
            with self.assertRaises(TypeError):
                ft.fit(_gauss1D, data, self.pos, params=self.params)  # type: ignore
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, 5.0, 1.0, params=self.params)
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, [], [], params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, sitk.Compose([self.imgSpot] * 3), params=spotStart)
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, sitk.Cast(sitk.Cast(self.imgSpot, sitk.sitkUInt8), sitk.sitkLabelUInt8), params=spotStart)

    def test_fit_invalid_pos(self):
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, params=self.params)  # missing for an array
        with self.assertRaises(ValueError):
            ft.fit(_gauss2D, self.imgSpot, self.posSpot, params=spotStart)  # given for an image
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos[:-1], params=self.params)  # wrong shape
        with self.assertRaises(ValueError):
            ft.fit(_gauss2D, self.arrSpot, list(self.posSpot), params=spotStart)  # a list and not a tuple of two position arrays
        with self.assertRaises(ValueError):
            ft.fit(_gauss2D, self.arrSpot, self.posSpot[0], params=spotStart)  # one position array for a model of two positions
        for pos in ["pos", "1.5", [None] * 81]:
            with self.assertRaises(TypeError):
                ft.fit(_gauss1D, self.vec, pos, params=self.params)  # type: ignore

    def test_fit_invalid_mask(self):
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, mask=np.ones(80, dtype=bool))  # wrong shape
        with self.assertRaises(TypeError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, mask=self.vec)  # not boolean
        with self.assertRaises(TypeError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, mask=sitk.Cast(self.imgSpot, sitk.sitkUInt8))  # image for an array
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, mask=self.arrSpot > 5)  # array for an image
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, mask=self.imgSpot)  # not a binary mask
        imgMaskOther = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=[-25.0, -20.5], dtype="uint8") + 1
        with self.assertRaises(ValueError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, mask=imgMaskOther)  # another frame of reference

    def test_fit_invalid_dataRange(self):
        for dataRange in [5, (1,), (1, 2, 3), (2, 1), ("a", 2), (np.nan, 2)]:
            with self.subTest(dataRange=dataRange):
                with self.assertRaises(ValueError):
                    ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataRange=dataRange)  # type: ignore

    def test_fit_invalid_dataError(self):
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataError=np.ones(80))  # wrong shape
        with self.assertRaises(TypeError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataError="0.1")  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataError=[None] * 81)  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataError=self.imgSpot)  # image for an array
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=np.ones(self.arrSpot.shape))  # array for an image
        with self.assertRaises(TypeError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=sitk.Compose([self.imgSpot] * 2))  # vector image
        with self.assertRaises(ValueError):
            ft.fit(_gauss2D, self.imgSpot, params=spotStart, dataError=ft.createImg([101, 80], spacing=[0.5, 0.5], origin=[-25.0, -20.0]) + 1)  # another frame of reference
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, absoluteError=True)  # no data uncertainties

    def test_fit_invalid_points_number(self):
        # the number of the used data points must be larger than the number of the varied parameters
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec[:3], self.pos[:3], params=self.params)
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, self.vec, self.pos, params=self.params, dataRange=(6.9, None))
        with self.assertRaises(ValueError):
            ft.fit(_gauss1D, np.full(81, np.nan), self.pos, params=self.params)
        result = ft.fit(_gauss1D, self.vec[38:42], self.pos[38:42], params=self.params)
        self.assertEqual((result.nData, result.nFree), (4, 1))

    def test_fit_invalid_model_values(self):
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: np.full(x.size, np.nan), self.vec, self.pos, params={"a": 1, "b": 1})  # non-finite for the start values
        with np.errstate(divide="ignore", invalid="ignore"):
            with self.assertRaises(ValueError):
                ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 0})  # division by zero for the start values
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: np.zeros(5), self.vec, self.pos, params={"a": 1, "b": 1})  # wrong shape
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: "values", self.vec, self.pos, params={"a": 1, "b": 1})  # not numbers
        # an error raised by the model for the start values is not hidden
        with self.assertRaises(ZeroDivisionError):
            ft.fit(lambda x, a, b: a * x + 1 / 0, self.vec, self.pos, params={"a": 1, "b": 1})

    def test_fit_invalid_logged(self):
        """The errors are logged as coming from the function in which they are detected (or which uses a private function detecting them)."""
        cases = {"fit": lambda: ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0}),  # raised in the function itself
                 "fit (data)": lambda: ft.fit(_gauss1D, "data", self.pos, params=self.params),  # raised in a private function
                 "fit (param)": lambda: ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=5)}),  # raised in a private method
                 "eval": lambda: ft.fit(_gauss1D, self.vec + 0.1, self.pos, params=self.params).eval((self.pos, self.pos)),
                 "evalStd": lambda: ft.fit(_gauss1D, self.vec + 0.1, self.pos, params=self.params).evalStd("pos"),
                 "derive": lambda: ft.fit(_gauss1D, self.vec + 0.1, self.pos, params=self.params).derive(lambda sigma: "wide")}
        for caseName, function in cases.items():
            with self.subTest(case=caseName):
                with self.assertLogs("fredtools.Miscellaneous.fit", level="ERROR") as logs, self.assertRaises((TypeError, ValueError)):
                    function()
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(logs.records[0].name, "fredtools.Miscellaneous.fit")
                self.assertEqual(logs.records[0].funcName, caseName.split()[0])

    def test_fit_invalid_params_message(self):
        """The errors about the parameters tell which arguments of the model function are taken as the positions."""
        with self.assertRaises(ValueError) as error:
            ft.fit(_gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "width": 4})
        self.assertIn("The parameter(s) ['width'] are not parameters of the model function.", str(error.exception))
        self.assertIn("The first 1 argument(s) ['x'] of the model function are taken as the positions, because 1 position array(s) were given", str(error.exception))
        self.assertIn("its parameters are ['amplitude', 'center', 'sigma']", str(error.exception))
        # a one-dimensional model fitted to a profile stored as a 3D image: the image dimension sets the number of the positions
        imgProfile = ft.createImgFromFunction(ft.createImg([81, 1, 1], spacing=[0.5, 1.0, 1.0], origin=[-20.0, 0.0, 0.0], dtype="float64"), lambda x, y, z: _gauss1D(x, 7.0, 1.5, 2.5))
        with self.assertRaises(ValueError) as error:
            ft.fit(_gauss1D, imgProfile, params=self.params)
        self.assertIn("The first 3 argument(s) ['x', 'amplitude', 'center'] of the model function are taken as the positions, because the data is a 3D image", str(error.exception))
        self.assertIn("its parameters are ['sigma']", str(error.exception))
        with self.assertRaises(ValueError) as error:
            ft.fit(_gauss1D, imgProfile)
        self.assertIn("The start value of the parameter 'sigma' is missing.", str(error.exception))
        self.assertIn("because the data is a 3D image", str(error.exception))
        with self.assertRaises(ValueError) as error:
            ft.fit(lambda x, a: a * x, imgProfile, params={"a": 1})
        self.assertIn("must have 3 position argument(s), because the data is a 3D image, followed by at least one parameter but it has only 2 argument(s): ['x', 'a']", str(error.exception))

    def test_fit_model_constant(self):
        # a model can return a single number for all the points
        result = ft.fit(lambda x, a: a, self.vec, self.pos, params={"a": 1})
        self.assertAlmostEqual(result.bestValues["a"], self.vec.mean(), places=8)
        self.assertEqual(result.bestFit.shape, self.vec.shape)

    def test_fit_model_called_with_points(self):
        """The model function is always called with one-dimensional float64 arrays of the positions."""
        calls = []

        def model(x, y, a, b):
            calls.append((x.ndim, y.ndim, x.shape == y.shape, x.dtype, isinstance(a, float)))
            return a * x + b * y

        img = ft.createImgFromFunction(ft.createImg([6, 5], spacing=[1.0, 2.0], origin=[0.0, 0.0], dtype="float64"), lambda x, y: 2 * x - y)
        result = ft.fit(model, img, params={"a": 1, "b": 1})
        result.bestFit
        result.eval(ft.createImg([3, 4], spacing=[1.0, 1.0], origin=[0.0, 0.0]))
        result.eval((np.zeros((2, 3)), np.zeros((2, 1))))
        self.assertEqual(set(calls), {(1, 1, True, np.dtype("float64"), True)})


@unittest.skipUnless(lmfit is not None, "lmfit is not installed")
class test_fit_lmfit(unittest.TestCase):
    """Temporary comparison with the lmfit package, used by FREDtools before. To be removed together with the lmfit dependency."""

    def _assertEqualLmfit(self, result, resultLmfit, rtolValues, rtolStderr):
        self.assertTrue(result.success)
        self.assertEqual(result.nData, resultLmfit.ndata)
        self.assertEqual(result.nFree, resultLmfit.nfree)
        for name in result.varNames:
            self.assertAlmostEqual(result.bestValues[name] / resultLmfit.best_values[name], 1, delta=rtolValues, msg=name)
            self.assertAlmostEqual(result.params[name].stderr / resultLmfit.params[name].stderr, 1, delta=rtolStderr, msg=name)
        self.assertAlmostEqual(result.chiSquare / resultLmfit.chisqr, 1, delta=1E-8)
        self.assertAlmostEqual(result.redChiSquare / resultLmfit.redchi, 1, delta=1E-8)

    def test_fit_lmfit_gauss1D(self):
        pos = np.linspace(-20, 20, 81)
        vec = _gauss1D(pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, pos.size)
        result = ft.fit(_gauss1D, vec, pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        resultLmfit = lmfit.Model(_gauss1D).fit(data=vec, x=pos, amplitude=5, center=0, sigma=4)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-6, rtolStderr=1E-4)

    def test_fit_lmfit_gauss1D_fixed_weights(self):
        pos = np.linspace(-20, 20, 81)
        vec = _gauss1D(pos, 7.0, 0.0, 2.5) + np.random.default_rng(0).normal(0, 0.1, pos.size)
        error = np.random.default_rng(1).uniform(0.05, 0.2, pos.size)
        result = ft.fit(_gauss1D, vec, pos, params={"amplitude": 5, "center": ft.fitParam(0, vary=False), "sigma": 4}, dataError=error)
        modelLmfit = lmfit.Model(_gauss1D)
        modelLmfit.set_param_hint("center", vary=False)
        resultLmfit = modelLmfit.fit(data=vec, x=pos, amplitude=5, center=0, sigma=4, weights=1 / error)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-6, rtolStderr=1E-4)

    def test_fit_lmfit_spot(self):
        # rotated 2D Gaussian with limits, as in fitSpotImg, fitted to the voxels above a cut
        imgSpot = _createSpotImg(noise=0.2)
        params = {name: ft.fitParam(value, min=0 if name == "amplitude" else (1E-6 if "sigma" in name else -np.inf)) for name, value in spotStart.items()}
        result = ft.fit(_gauss2D, imgSpot, params=params, dataRange=(5, None))
        arr = sitk.GetArrayFromImage(imgSpot)
        X, Y = ft.getVoxelCentresGrid(imgSpot)
        modelLmfit = lmfit.Model(_gauss2D, independent_vars=["x", "y"])
        paramsLmfit = modelLmfit.make_params(**spotStart)
        paramsLmfit["amplitude"].set(min=0)
        paramsLmfit["sigmaX"].set(min=1E-6)
        paramsLmfit["sigmaY"].set(min=1E-6)
        resultLmfit = modelLmfit.fit(data=arr[arr >= 5], x=X[arr >= 5], y=Y[arr >= 5], params=paramsLmfit)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-5, rtolStderr=1E-3)

    def test_fit_lmfit_sigmaSquared(self):
        # quadratic model with a non-negative parameter, as in fitSigmaSquaredModel
        pos = np.linspace(-200, 200, 9)
        beamSize = np.sqrt(9.0 + 0.004 * pos + 0.0002 * pos**2) * (1 + np.random.default_rng(0).normal(0, 0.01, pos.size))
        result = ft.fitSigmaSquaredModel(pos, beamSize)

        def sigmaSquared(pos, a, b, c):
            return a + b * pos + c * pos**2

        modelLmfit = lmfit.Model(sigmaSquared, independent_vars=["pos"])
        paramsLmfit = modelLmfit.make_params(a=1.0, b=1.0, c=1.0)
        paramsLmfit["c"].set(min=0)
        resultLmfit = modelLmfit.fit(data=beamSize**2, pos=pos, params=paramsLmfit)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-5, rtolStderr=1E-3)


if __name__ == '__main__':
    unittest.main()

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


def gauss1D(x, amplitude, center, sigma):
    return amplitude * np.exp(-(x - center)**2 / (2 * sigma**2))


def gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY, rotation):
    rotationRad = np.deg2rad(rotation)
    u = (x - centerX) * np.cos(rotationRad) + (y - centerY) * np.sin(rotationRad)
    v = (x - centerX) * np.sin(rotationRad) - (y - centerY) * np.cos(rotationRad)
    return amplitude * np.exp(-u**2 / (2 * sigmaX**2) - v**2 / (2 * sigmaY**2))


def gauss3D(x, y, z, amplitude, centerX, centerY, centerZ, sigmaX, sigmaY, sigmaZ):
    return amplitude * np.exp(-(x - centerX)**2 / (2 * sigmaX**2) - (y - centerY)**2 / (2 * sigmaY**2) - (z - centerZ)**2 / (2 * sigmaZ**2))


def line(x, a, b):
    return a * x + b


def _createSpotImg(noise=0.0, seed=0, origin=(-25.0, -20.0), direction=None, dtype="float64"):
    """Create a 2D image (101x81 voxels of 0.5 mm) of a rotated Gaussian spot with the parameters `spotTrue`, optionally with Gaussian noise."""
    img = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=list(origin), dtype="float64")
    if direction is not None:
        img.SetDirection(direction)
    imgSpot = ft.createImgFromFunction(img, lambda x, y: gauss2D(x, y, **spotTrue) + (np.random.default_rng(seed).normal(0, noise, x.shape) if noise else 0))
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
        result = ft.fit(line, 2 * pos + 1, pos, params={"a": 1, "b": ft.fitParam(0, vary=False)})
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
        np.testing.assert_allclose(result.covar, covar, rtol=1E-6, atol=1E-9 * np.diag(covar).max())
        np.testing.assert_allclose([result.params[name].stderr for name in names], np.sqrt(np.diag(covar)), rtol=1E-6)
        np.testing.assert_allclose(result.correl, covar / np.outer(np.sqrt(np.diag(covar)), np.sqrt(np.diag(covar))), rtol=1E-6, atol=1E-9)
        self.assertAlmostEqual(result.chiSquare / chiSquare, 1, places=7)
        self.assertAlmostEqual(result.redChiSquare / redChiSquare, 1, places=7)

    def test_fit_line(self):
        result = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0})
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
                    result = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=error, absoluteError=absoluteError)
                    errorArr = np.broadcast_to(error, self.pos.shape)
                    self._assertFitEqual(result, self._linearLeastSquares(design, self.vec, errorArr, absoluteError), ["a", "b"])

    def test_fit_line_dataError_scale(self):
        """The overall scale of the data uncertainties changes the uncertainties of the parameters only with absoluteError=True."""
        resultRelative = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=self.error)
        resultRelativeScaled = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=10 * self.error)
        resultAbsolute = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=self.error, absoluteError=True)
        resultAbsoluteScaled = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=10 * self.error, absoluteError=True)
        for name in ["a", "b"]:
            self.assertAlmostEqual(resultRelativeScaled.params[name].stderr / resultRelative.params[name].stderr, 1, places=6)
            self.assertAlmostEqual(resultAbsoluteScaled.params[name].stderr / resultAbsolute.params[name].stderr, 10, places=5)
            self.assertAlmostEqual(resultAbsoluteScaled.bestValues[name], resultAbsolute.bestValues[name], places=7)
        self.assertAlmostEqual(resultAbsoluteScaled.chiSquare / resultAbsolute.chiSquare, 0.01, places=8)

    def test_fit_line_limits(self):
        # limits which are not reached give the same result with the 'trf' method
        result = ft.fit(line, self.vec, self.pos, params={"a": ft.fitParam(1, min=0, max=10), "b": ft.fitParam(0, min=-10)})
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
        self.vec = gauss1D(self.pos, 10, 1.5, 3) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_curveFit_unbounded(self):
        result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 8, "center": 0.5, "sigma": 2})
        values, covar = curve_fit(gauss1D, self.pos, self.vec, p0=[8, 0.5, 2])
        self.assertEqual(result.method, "lm")
        np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_bounded(self):
        result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(8, min=0), "center": 0.5, "sigma": ft.fitParam(2, min=1E-6, max=100)})
        values, covar = curve_fit(gauss1D, self.pos, self.vec, p0=[8, 0.5, 2], bounds=([0, -np.inf, 1E-6], [np.inf, np.inf, 100]))
        self.assertEqual(result.method, "trf")
        np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
        np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_dataError(self):
        error = np.random.default_rng(5).uniform(0.05, 0.2, self.pos.size)
        for absoluteError in [False, True]:
            with self.subTest(absoluteError=absoluteError):
                result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 8, "center": 0.5, "sigma": 2}, dataError=error, absoluteError=absoluteError)
                values, covar = curve_fit(gauss1D, self.pos, self.vec, p0=[8, 0.5, 2], sigma=error, absolute_sigma=absoluteError)
                np.testing.assert_allclose(list(result.bestValues.values()), values, rtol=1E-6)
                np.testing.assert_allclose(result.covar, covar, rtol=1E-4, atol=1E-9)

    def test_fit_curveFit_spot(self):
        # rotated 2D Gaussian with limits, fitted to the voxels above a cut
        imgSpot = _createSpotImg(noise=0.2)
        params = {name: ft.fitParam(value, min=0 if name == "amplitude" else (1E-6 if "sigma" in name else -np.inf)) for name, value in spotStart.items()}
        result = ft.fit(gauss2D, imgSpot, params=params, dataRange=(5, None))
        arr = sitk.GetArrayFromImage(imgSpot)
        X, Y = ft.getVoxelCentresGrid(imgSpot)
        values, covar = curve_fit(lambda pos, *values: gauss2D(pos[0], pos[1], *values), (X[arr >= 5], Y[arr >= 5]), arr[arr >= 5], p0=list(spotStart.values()),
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
                vec = gauss1D(pos, **valuesTrue) + np.random.default_rng(seed).normal(0, 0.1, pos.size)
                self._assertRecovered(ft.fit(gauss1D, vec, pos, params={"amplitude": 5, "center": 0, "sigma": 4}), valuesTrue)
                self._assertRecovered(ft.fit(gauss1D, list(vec), list(pos), params={"amplitude": 5, "center": 0, "sigma": 4}), valuesTrue)

    def test_fit_gauss2D_array(self):
        xs, ys = np.linspace(-25, 25, 101), np.linspace(-20, 20, 81)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for rotation in [0.0, 30.0, 70.0, 135.0]:
            with self.subTest(rotation=rotation):
                valuesTrue = {**spotTrue, "rotation": rotation}
                arr = gauss2D(X, Y, **valuesTrue) + np.random.default_rng(0).normal(0, 0.2, X.shape)
                result = ft.fit(gauss2D, arr, (X, Y), params={**spotStart, "rotation": rotation - 10})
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
                result = ft.fit(gauss2D, imgSpot, params=spotStart)
                self._assertRecovered(result, spotTrue)
                self.assertTrue(ft.compareImgFoR(result.bestFit, imgSpot))

    def test_fit_gauss3D_array(self):
        xs, ys, zs = np.linspace(-10, 10, 21), np.linspace(-8, 8, 17), np.linspace(-12, 12, 25)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij", sparse=True)
        valuesTrue = {"amplitude": 5.0, "centerX": 1.0, "centerY": -0.5, "centerZ": 2.0, "sigmaX": 3.0, "sigmaY": 2.0, "sigmaZ": 4.0}
        arr = gauss3D(X, Y, Z, **valuesTrue) + np.random.default_rng(0).normal(0, 0.1, (21, 17, 25))
        result = ft.fit(gauss3D, arr, (X, Y, Z), params={"amplitude": 4, "centerX": 0, "centerY": 0, "centerZ": 0, "sigmaX": 2, "sigmaY": 3, "sigmaZ": 3})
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
                imgSpot = ft.createImgFromFunction(img, lambda x, y, z: gauss3D(x, y, z, **valuesTrue) + np.random.default_rng(0).normal(0, 0.1, x.shape))
                result = ft.fit(gauss3D, imgSpot, params={"amplitude": 4, "centerX": 0, "centerY": 0, "centerZ": 0, "sigmaX": 2, "sigmaY": 3, "sigmaZ": 3})
                self._assertRecovered(result, valuesTrue)
                self.assertTrue(ft.compareImgFoR(result.bestFit, imgSpot))

    def test_fit_slice_image(self):
        """A 3D image describing a slice is fitted with a model of three positions (always the dimension of the image)."""
        img = ft.createImg([101, 81, 1], spacing=[0.5, 0.5, 2.0], origin=[-25.0, -20.0, 7.0], dtype="float64")
        imgSpot = ft.createImgFromFunction(img, lambda x, y, z: gauss2D(x, y, **spotTrue) + 0 * z + np.random.default_rng(0).normal(0, 0.2, x.shape))
        result = ft.fit(lambda x, y, z, amplitude, centerX, centerY, sigmaX, sigmaY, rotation: gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY, rotation), imgSpot, params=spotStart)
        self._assertRecovered(result, spotTrue)
        self.assertEqual(result.bestFit.GetSize(), (101, 81, 1))
        # a model of two positions cannot be fitted to a 3D image
        with self.assertRaises(ValueError):
            ft.fit(lambda x, y, amplitude: amplitude * x * y, imgSpot, params={"amplitude": 1})

    def test_fit_uncertainties_statistical(self):
        """The spread of the fitted values over many noise realisations agrees with the reported uncertainties."""
        pos = np.linspace(-20, 20, 81)
        results = [ft.fit(gauss1D, gauss1D(pos, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, pos.size), pos, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(200)]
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
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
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
        result = ft.fit(gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None))
        # only the used voxels are counted and the result is the same as for the fit of the extracted voxels
        self.assertEqual(result.nData, int(used.sum()))
        self.assertEqual(result.nFree, int(used.sum()) - 6)
        self.assertLess(result.nData, self.arrSpot.size / 10)
        self._assertResultsEqual(result, ft.fit(gauss2D, self.arrSpot[used], (self.X[used], self.Y[used]), params=spotStart))
        # the true parameters are recovered (a fit of the image with the other voxels set to zero would give a sigma smaller by about 30%)
        for name, valueTrue in spotTrue.items():
            self.assertLess(abs(result.bestValues[name] - valueTrue), 5 * result.params[name].stderr, msg=name)
        # the fitted model is an image for all the voxels
        self.assertIsInstance(result.bestFit, sitk.Image)
        self.assertTrue(ft.compareImgFoR(result.bestFit, self.imgSpot))
        self.assertEqual(result.bestFit.GetPixelIDTypeAsString(), "64-bit float")
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.bestFit), gauss2D(self.X, self.Y, **result.bestValues)))
        # the mask of the used voxels
        self.assertTrue(ft._imgTypeChecker.isSITK_maskBinary(result.usedMask))
        self.assertTrue(ft.compareImgFoR(result.usedMask, self.imgSpot))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask).astype(bool), used))

    def test_fit_mask_image(self):
        imgMask = sitk.BinaryThreshold(self.imgSpot, 5, 1E9)
        result = ft.fit(gauss2D, self.imgSpot, params=spotStart, mask=imgMask)
        self._assertResultsEqual(result, ft.fit(gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask), sitk.GetArrayFromImage(imgMask)))

    def test_fit_mask_array(self):
        for maskName, mask in {"bool": self.arrSpot >= 5, "integer": (self.arrSpot >= 5).astype(int), "list": (self.arrSpot >= 5).tolist()}.items():
            with self.subTest(mask=maskName):
                result = ft.fit(gauss2D, self.arrSpot, (self.X, self.Y), params=spotStart, mask=mask)
                self._assertResultsEqual(result, ft.fit(gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
                self.assertEqual(result.usedMask.dtype, bool)
                self.assertTrue(np.array_equal(result.usedMask, self.arrSpot >= 5))
                self.assertEqual(result.bestFit.shape, self.arrSpot.shape)

    def test_fit_dataRange(self):
        ranges = {"min": ((2, None), self.vec >= 2), "max": ((None, 5), self.vec <= 5), "both": ((1, 6), (self.vec >= 1) & (self.vec <= 6)), "none": ((None, None), np.ones(self.vec.size, dtype=bool)),
                  "list": ([1, 6], (self.vec >= 1) & (self.vec <= 6))}
        for rangeName, (dataRange, used) in ranges.items():
            with self.subTest(dataRange=rangeName):
                result = ft.fit(gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataRange=dataRange)
                self.assertTrue(np.array_equal(result.usedMask, used))
                self._assertResultsEqual(result, ft.fit(gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D))

    def test_fit_dataRange_inclusive(self):
        vec = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        result = ft.fit(line, vec, np.arange(6.0), params={"a": 1, "b": 0}, dataRange=(1, 4))
        self.assertTrue(np.array_equal(result.usedMask, [False, True, True, True, True, False]))

    def test_fit_nonfinite_data(self):
        vec = self.vec.copy()
        vec[[3, 40, 41]] = np.nan
        vec[10] = np.inf
        vec[11] = -np.inf
        used = np.isfinite(vec)
        result = ft.fit(gauss1D, vec, self.pos, params=self.paramsGauss1D)
        self.assertEqual(result.nData, self.vec.size - 5)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D))
        # the model is calculated for all the points and the residual is non-finite where the data is non-finite
        self.assertTrue(np.all(np.isfinite(result.bestFit)))
        self.assertTrue(np.array_equal(np.isfinite(result.residual), used))

    def test_fit_nonfinite_data_image(self):
        arr = self.arrSpot.copy()
        arr[arr < 5] = np.nan
        imgSpotNaN = sitk.GetImageFromArray(arr)
        imgSpotNaN.CopyInformation(self.imgSpot)
        result = ft.fit(gauss2D, imgSpotNaN, params=spotStart)
        self._assertResultsEqual(result, ft.fit(gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None)))
        self.assertTrue(np.all(np.isfinite(sitk.GetArrayFromImage(result.bestFit))))

    def test_fit_dataError_excluded(self):
        error = np.full(self.vec.size, 0.1)
        error[[5, 6]] = np.nan
        error[20] = np.inf
        used = np.isfinite(error)
        result = ft.fit(gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataError=error, absoluteError=True)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1, absoluteError=True))
        # points with zero or negative uncertainty are excluded with a warning
        error[[30, 31]] = [0, -0.1]
        used[[30, 31]] = False
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
            result = ft.fit(gauss1D, self.vec, self.pos, params=self.paramsGauss1D, dataError=error, absoluteError=True)
        self.assertIn("2 data point(s)", logs.output[0])
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(gauss1D, self.vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1, absoluteError=True))

    def test_fit_dataError_image(self):
        imgError = sitk.Cast(self.imgSpot, sitk.sitkFloat32) * 0 + 0.2
        result = ft.fit(gauss2D, self.imgSpot, params=spotStart, dataError=imgError, absoluteError=True)
        resultExpected = ft.fit(gauss2D, self.imgSpot, params=spotStart, dataError=0.2, absoluteError=True)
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
        result = ft.fit(gauss1D, vec, self.pos, params=self.paramsGauss1D, mask=mask, dataRange=(0.5, 6.5), dataError=error)
        self.assertTrue(0 < used.sum() < vec.size - 10)
        self.assertTrue(np.array_equal(result.usedMask, used))
        self._assertResultsEqual(result, ft.fit(gauss1D, vec[used], self.pos[used], params=self.paramsGauss1D, dataError=0.1))


class test_fit_params(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_params_forms(self):
        # the start values as numbers of different types and as fitParam objects give the same result
        resultExpected = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5.0, "center": 0.0, "sigma": 4.0})
        paramsForms = {"int": {"amplitude": 5, "center": 0, "sigma": 4},
                       "numpy": {"amplitude": np.float32(5), "center": np.int64(0), "sigma": np.float64(4)},
                       "fitParam": {"amplitude": ft.fitParam(5), "center": ft.fitParam(0), "sigma": ft.fitParam(4)},
                       "mixed order": {"sigma": 4, "amplitude": ft.fitParam(5), "center": 0}}
        for paramsName, params in paramsForms.items():
            with self.subTest(params=paramsName):
                result = ft.fit(gauss1D, self.vec, self.pos, params=params)
                self.assertEqual(result.bestValues, resultExpected.bestValues)
                # the parameters are in the order of the arguments of the model function
                self.assertEqual(list(result.params), ["amplitude", "center", "sigma"])
                self.assertEqual(result.varNames, ("amplitude", "center", "sigma"))
                self.assertEqual(result.initValues, {"amplitude": 5.0, "center": 0.0, "sigma": 4.0})

    def test_fit_params_fixed(self):
        vecCentred = gauss1D(self.pos, 7.0, 0.0, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        result = ft.fit(gauss1D, vecCentred, self.pos, params={"amplitude": 5, "center": ft.fitParam(0, vary=False), "sigma": 4})
        self.assertEqual(result.varNames, ("amplitude", "sigma"))
        self.assertEqual((result.nVarys, result.nFree), (2, self.pos.size - 2))
        self.assertEqual(result.bestValues["center"], 0)
        self.assertEqual(result.params["center"].stderr, 0)
        self.assertFalse(result.params["center"].vary)
        self.assertEqual(result.covar.shape, (2, 2))
        # the same as a fit of a model without this parameter
        resultExpected = ft.fit(lambda x, amplitude, sigma: gauss1D(x, amplitude, 0, sigma), vecCentred, self.pos, params={"amplitude": 5, "sigma": 4})
        np.testing.assert_allclose([result.bestValues["amplitude"], result.bestValues["sigma"]], list(resultExpected.bestValues.values()), rtol=1E-12)
        np.testing.assert_allclose(result.covar, resultExpected.covar, rtol=1E-9)

    def test_fit_params_signature_defaults(self):
        def gaussDefaults(x, amplitude=5, center=0, sigma=4):
            return gauss1D(x, amplitude, center, sigma)

        resultExpected = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.assertEqual(ft.fit(gaussDefaults, self.vec, self.pos).bestValues, resultExpected.bestValues)
        self.assertEqual(ft.fit(gaussDefaults, self.vec, self.pos, params={"sigma": 4}).bestValues, resultExpected.bestValues)
        # the parameters given in params take precedence over the defaults
        result = ft.fit(gaussDefaults, self.vec, self.pos, params={"center": ft.fitParam(1, vary=False)})
        self.assertEqual(result.bestValues["center"], 1)
        self.assertEqual(result.initValues, {"amplitude": 5.0, "center": 1.0, "sigma": 4.0})

    def test_fit_params_keyword_only(self):
        def gaussKeyword(x, amplitude, *, center, sigma):
            return gauss1D(x, amplitude, center, sigma)

        result = ft.fit(gaussKeyword, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.assertEqual(result.bestValues, ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}).bestValues)

    def test_fit_params_not_modified(self):
        params = {"amplitude": 5, "center": ft.fitParam(0, min=-5, max=5), "sigma": ft.fitParam(4, min=1E-6)}
        result = ft.fit(gauss1D, self.vec, self.pos, params=params)
        self.assertEqual(params["amplitude"], 5)
        self.assertEqual((params["center"].value, params["center"].min, params["center"].max, params["center"].vary), (0, -5, 5, True))
        self.assertTrue(np.isnan(params["center"].stderr) and np.isnan(params["center"].initValue))
        self.assertIsNot(result.params["center"], params["center"])
        self.assertEqual((result.params["center"].min, result.params["center"].max, result.params["sigma"].min), (-5, 5, 1E-6))
        # the same parameters can be used for another fit
        self.assertEqual(ft.fit(gauss1D, self.vec, self.pos, params=params).bestValues, result.bestValues)

    def test_fit_params_at_limit(self):
        # the amplitude of the best fit (about 7) is above the upper limit
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING") as logs:
            result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        self.assertIn("['amplitude'] ended on a limit", logs.output[0])
        self.assertTrue(result.success)
        self.assertEqual(result.method, "trf")
        self.assertAlmostEqual(result.bestValues["amplitude"], 6.5, places=9)
        self.assertTrue(result.params["amplitude"].atLimit)
        self.assertTrue(np.isnan(result.params["amplitude"].stderr))
        self.assertFalse(result.params["center"].atLimit or result.params["sigma"].atLimit)
        # the other parameters as in the fit with the amplitude fixed at the limit, with the uncertainties scaled by the reduced chi-square of this fit
        resultFixed = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(6.5, vary=False), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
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
            result = ft.fit(line, vec, self.pos, params={"a": 1, "b": ft.fitParam(1, min=0)})
        self.assertTrue(result.params["b"].atLimit)
        self.assertAlmostEqual(result.bestValues["b"], 0, places=9)
        self.assertTrue(np.isfinite(result.params["a"].stderr))

    def test_fit_params_limit_not_reached_small_values(self):
        """A parameter of a small value with the limit at zero is not taken as being on the limit."""
        for scale in [1, 1E-10]:
            with self.subTest(scale=scale):
                result = ft.fit(gauss1D, self.vec * scale, self.pos, params={"amplitude": ft.fitParam(5 * scale, min=0), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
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
                    ft.fit(gauss1D, self.vec, self.pos, params=params)  # type: ignore


class test_fit_scaling(unittest.TestCase):
    """The results do not depend on the units of the data."""

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def test_fit_scaling_data(self):
        for limited in [False, True]:
            sigmaMin = 1E-6 if limited else -np.inf
            resultExpected = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=sigmaMin)})
            for scale in [1E-10, 1E-3, 1E6]:
                with self.subTest(limited=limited, scale=scale):
                    result = ft.fit(gauss1D, self.vec * scale, self.pos, params={"amplitude": 5 * scale, "center": 0, "sigma": ft.fitParam(4, min=sigmaMin)})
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
        resultExpected = ft.fit(gauss2D, imgSpot, params=params)
        params["amplitude"] = ft.fitParam(spotStart["amplitude"] * 1E-10, min=0)
        result = ft.fit(gauss2D, imgSpot * 1E-10, params=params)
        self.assertTrue(result.success)
        for name in spotTrue:
            scaleParam = 1E-10 if name == "amplitude" else 1
            self.assertAlmostEqual(result.bestValues[name] / scaleParam / resultExpected.bestValues[name], 1, places=6, msg=name)
            self.assertAlmostEqual(result.params[name].stderr / scaleParam / resultExpected.params[name].stderr, 1, places=4, msg=name)
            self.assertFalse(result.params[name].atLimit)

    def test_fit_scaling_positions(self):
        """Parameters of very small values, on which the model depends non-linearly, need the relative step of the derivatives (see Notes of the function)."""
        resultExpected = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0.5, "sigma": 4})
        for limited in [False, True]:
            with self.subTest(limited=limited):
                result = ft.fit(gauss1D, self.vec, self.pos * 1E-9, params={"amplitude": 5, "center": 0.5E-9, "sigma": ft.fitParam(4E-9, min=1E-15 if limited else -np.inf)}, solverOptions={"diff_step": 1E-8})
                self.assertTrue(result.success)
                for name, scaleParam in {"amplitude": 1, "center": 1E-9, "sigma": 1E-9}.items():
                    self.assertAlmostEqual(result.bestValues[name] / scaleParam / resultExpected.bestValues[name], 1, places=5, msg=name)
                    self.assertAlmostEqual(result.params[name].stderr / scaleParam / resultExpected.params[name].stderr, 1, places=3, msg=name)


class test_fit_result(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.imgSpot = _createSpotImg(noise=0.2)
        self.resultImg = ft.fit(gauss2D, self.imgSpot, params=spotStart, dataRange=(5, None))

    def test_fit_result_types(self):
        self.assertIsInstance(self.result, ft.fitResult)
        self.assertIs(self.result.func, gauss1D)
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
        self.assertAlmostEqual(self.result.chiSquare, float(np.sum((self.vec - gauss1D(self.pos, **self.result.bestValues))**2)), places=10)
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
        self.assertTrue(np.array_equal(bestFit, gauss1D(self.pos, **self.result.bestValues)))
        self.assertTrue(np.array_equal(self.result.residual, self.vec - bestFit))
        self.assertTrue(np.array_equal(self.result.usedMask, np.ones(self.vec.size, dtype=bool)))
        # the returned arrays are copies, which can be modified without changing the result
        bestFit[:] = 0
        self.assertTrue(np.array_equal(self.result.bestFit, gauss1D(self.pos, **self.result.bestValues)))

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
        result = ft.fit(line, 2 * xs + 1, (xs,), params={"a": 1, "b": 0})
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
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.bestFit), gauss2D(X, Y, **self.resultImg.bestValues)))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.residual), sitk.GetArrayFromImage(self.imgSpot) - sitk.GetArrayFromImage(self.resultImg.bestFit)))

    def test_fit_result_image_types(self):
        # images of different types are fitted in float64
        resultExpected = ft.fit(gauss2D, sitk.Cast(sitk.Round(self.imgSpot * 100), sitk.sitkFloat64), params={**spotStart, "amplitude": 800})
        for dtype in ["int16", "int32", "int64", "float32"]:
            with self.subTest(dtype=dtype):
                imgSpot = sitk.Cast(sitk.Round(self.imgSpot * 100), ft._helper.getSITKPixelID(dtype))
                result = ft.fit(gauss2D, imgSpot, params={**spotStart, "amplitude": 800})
                np.testing.assert_allclose(list(result.bestValues.values()), list(resultExpected.bestValues.values()), rtol=1E-9)
                self.assertEqual(result.bestFit.GetPixelIDTypeAsString(), "64-bit float")
                self.assertIs(result.data, imgSpot)

    def test_fit_result_eval(self):
        # at the positions of the data
        self.assertTrue(np.array_equal(self.result.eval(), self.result.bestFit))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(self.resultImg.eval()), sitk.GetArrayFromImage(self.resultImg.bestFit)))
        # at new positions
        posFine = np.linspace(-30, 30, 600)
        self.assertTrue(np.array_equal(self.result.eval(posFine), gauss1D(posFine, **self.result.bestValues)))
        self.assertTrue(np.array_equal(self.result.eval(posFine.reshape(3, 200)), gauss1D(posFine, **self.result.bestValues).reshape(3, 200)))
        self.assertTrue(np.array_equal(self.result.eval(posFine.tolist()), gauss1D(posFine, **self.result.bestValues)))
        self.assertEqual(self.result.eval(1.5), gauss1D(1.5, **self.result.bestValues))
        # a result of an image fit at arrays of positions (which are broadcast)
        xs, ys = np.linspace(-5, 5, 11), np.linspace(-8, 2, 6)
        modelArr = self.resultImg.eval((xs[:, np.newaxis], ys[np.newaxis, :]))
        self.assertEqual(modelArr.shape, (11, 6))
        self.assertTrue(np.array_equal(modelArr, gauss2D(xs[:, np.newaxis], ys[np.newaxis, :], **self.resultImg.bestValues)))

    def test_fit_result_eval_image(self):
        # on the grid of another image
        imgOther = ft.createImg([30, 20], spacing=[0.25, 1.0], origin=[-3.0, -10.0], dtype="int16")
        imgOther.SetDirection([0.0, -1.0, 1.0, 0.0])
        imgModel = self.resultImg.eval(imgOther)
        self.assertTrue(ft.compareImgFoR(imgModel, imgOther))
        self.assertEqual(imgModel.GetPixelIDTypeAsString(), "64-bit float")
        X, Y = ft.getVoxelCentresGrid(imgOther)
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(imgModel), gauss2D(X, Y, **self.resultImg.bestValues)))
        self.assertEqual(imgModel[3, 5], float(gauss2D(*imgOther.TransformIndexToPhysicalPoint([3, 5]), **self.resultImg.bestValues)))
        # a result of an array fit on the grid of an image
        resultArr = ft.fit(gauss2D, sitk.GetArrayFromImage(self.imgSpot), ft.getVoxelCentresGrid(self.imgSpot), params=spotStart)
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(resultArr.eval(imgOther)), gauss2D(X, Y, **resultArr.bestValues)))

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
        self.result = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0})
        self.posGauss = np.linspace(-20, 20, 81)
        self.vecGauss = gauss1D(self.posGauss, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.posGauss.size)
        self.resultGauss = ft.fit(gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4})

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
                result = ft.fit(line, self.vec, self.pos, params={"a": 1, "b": 0}, dataError=0.6, absoluteError=absoluteError)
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
        results = [ft.fit(gauss1D, gauss1D(self.posGauss, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, self.posGauss.size), self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(300)]
        spread = np.std([result.eval(posCheck) for result in results], axis=0, ddof=1)
        stdMean = np.mean([result.evalStd(posCheck) for result in results], axis=0)
        np.testing.assert_allclose(spread / stdMean, 1, atol=0.15)

    def test_evalStd_fixed(self):
        # a parameter which was not varied does not contribute
        result = ft.fit(gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": ft.fitParam(1.5, vary=False), "sigma": 4})
        np.testing.assert_allclose(result.evalStd(), self._gaussStd(result, self.posGauss, names=("amplitude", "sigma")), rtol=1E-6, atol=1E-12)
        self.assertLess(result.evalStd(1.5 + 2.5), self.resultGauss.evalStd(1.5 + 2.5))

    def test_evalStd_at_limit(self):
        # a parameter which ended on a limit does not contribute
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(gauss1D, self.vecGauss, self.posGauss, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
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
            result = ft.fit(gauss1D, self.vecGauss, self.posGauss, params={"amplitude": 5, "center": 0, "sigma": 4}, solverOptions={"max_nfev": 1})
        self.assertTrue(np.all(np.isnan(result.evalStd())))

    def test_evalStd_image(self):
        imgSpot = _createSpotImg(noise=0.2)
        result = ft.fit(gauss2D, imgSpot, params=spotStart, dataRange=(5, None))
        resultArr = ft.fit(gauss2D, sitk.GetArrayFromImage(imgSpot), ft.getVoxelCentresGrid(imgSpot), params=spotStart, dataRange=(5, None))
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
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.values = self.result.bestValues
        self.covar = {(name1, name2): self.result.covar[idx1, idx2] for idx1, name1 in enumerate(self.result.varNames) for idx2, name2 in enumerate(self.result.varNames)}

    def test_derive_single_parameter(self):
        # the parameter itself
        value, uncertainty = self.result.derive(lambda sigma: sigma)
        self.assertIsInstance(value, float)
        self.assertIsInstance(uncertainty, float)
        self.assertEqual(value, self.values["sigma"])
        self.assertAlmostEqual(uncertainty / self.result.params["sigma"].stderr, 1, places=9)
        # the full width at half maximum
        value, uncertainty = self.result.derive(lambda sigma: 2.355 * sigma)
        self.assertEqual(value, 2.355 * self.values["sigma"])
        self.assertAlmostEqual(uncertainty / (2.355 * self.result.params["sigma"].stderr), 1, places=9)
        # a non-linear function: d(sigma^2) = 2 * sigma * d(sigma)
        value, uncertainty = self.result.derive(lambda sigma: sigma**2)
        self.assertEqual(value, self.values["sigma"]**2)
        self.assertAlmostEqual(uncertainty / (2 * self.values["sigma"] * self.result.params["sigma"].stderr), 1, places=8)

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
        results = [ft.fit(gauss1D, gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(seed).normal(0, 0.1, self.pos.size), self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}) for seed in range(300)]
        derived = [result.derive(lambda amplitude, sigma: amplitude * sigma * np.sqrt(2 * np.pi)) for result in results]
        self.assertAlmostEqual(np.std([value for value, _ in derived], ddof=1) / np.mean([uncertainty for _, uncertainty in derived]), 1, delta=0.15)

    def test_derive_fixed(self):
        result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": ft.fitParam(1.5, vary=False), "sigma": 4})
        # a quantity depending only on a parameter which was not varied has no uncertainty
        self.assertEqual(result.derive(lambda center: 2 * center), (3.0, 0.0))
        # the fixed parameter does not contribute to the uncertainty
        value, uncertainty = result.derive(lambda center, sigma: center + 2 * sigma)
        self.assertAlmostEqual(value, 1.5 + 2 * result.bestValues["sigma"], places=12)
        self.assertAlmostEqual(uncertainty / (2 * result.params["sigma"].stderr), 1, places=8)

    def test_derive_at_limit(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": 0, "sigma": ft.fitParam(4, min=1E-6)})
        # the parameter on the limit is taken as fixed
        value, uncertainty = result.derive(lambda amplitude: 2 * amplitude)
        self.assertAlmostEqual(value, 13, places=8)
        self.assertEqual(uncertainty, 0)
        value, uncertainty = result.derive(lambda amplitude, sigma: amplitude + sigma)
        self.assertAlmostEqual(uncertainty / result.params["sigma"].stderr, 1, places=8)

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
        value, uncertainty = self.result.derive(lambda amplitude, center, sigma: gauss1D(posCheck, amplitude, center, sigma))
        np.testing.assert_allclose(value, self.result.eval(posCheck), rtol=1E-12)
        np.testing.assert_allclose(uncertainty, self.result.evalStd(posCheck), rtol=1E-12)

    def test_derive_not_available(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 4}, solverOptions={"max_nfev": 1})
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
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.params = {"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=1E-6)}
        self.result = ft.fit(gauss1D, self.vec, self.pos, params=self.params)

    def test_report(self):
        report = self.result.report()
        self.assertIsInstance(report, str)
        lines = report.split("\n")
        self.assertEqual(lines[0], "Fit of the model function 'gauss1D' with the method 'trf': converged")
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
        # all the lines after the first one are indented
        self.assertTrue(all(line.startswith("    ") for line in lines[1:]))

    def test_report_used_points(self):
        result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataRange=(1, None))
        self.assertIn(f"data points used/all: {int((self.vec >= 1).sum())}/81", result.report())

    def test_report_fixed_and_limits(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": ft.fitParam(5, max=6.5), "center": ft.fitParam(1.5, vary=False), "sigma": ft.fitParam(4, min=1E-6, max=100)})
        lines = [line.strip() for line in result.report().split("\n")]
        self.assertIn("amplitude = 6.5 (at the upper limit), start value 5, limits [-inf, 6.5]", lines)
        self.assertIn("center    = 1.5 (fixed)", lines)
        self.assertTrue(any(line.startswith("sigma     = ") and line.endswith("limits [1e-06, 100]") for line in lines))
        self.assertNotIn("correlations:", lines)  # a single parameter with an uncertainty
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(line, 2 * self.pos - 1 + np.random.default_rng(0).normal(0, 0.1, self.pos.size), self.pos, params={"a": 1, "b": ft.fitParam(1, min=0)})
        self.assertIn("(at the lower limit), start value 1, limits [0, inf]", result.report())

    def test_report_correlations(self):
        # only the correlations of at least 0.1 are listed
        result = ft.fit(gauss2D, _createSpotImg(noise=0.2), params=spotStart, dataRange=(5, None))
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
            result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, solverOptions={"max_nfev": 1})
        report = result.report()
        self.assertIn("NOT converged", report.split("\n")[0])
        self.assertEqual(report.count("(uncertainty not calculated)"), 3)
        self.assertNotIn("correlations:", report)

    def test_report_lambda(self):
        result = ft.fit(lambda x, a, b: a * x + b, 2 * self.pos + 1, self.pos, params={"a": 1, "b": 0})
        self.assertIn("model function '<lambda>'", result.report())

    def test_fit_displayInfo(self):
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="INFO") as logs:
            result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, displayInfo=True)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "INFO")
        self.assertEqual(logs.records[0].getMessage(), result.report())
        with self.assertNoLogs(ft.Miscellaneous.fit._logger, level="INFO"):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params)
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, displayInfo=False)


class test_fit_noConvergence(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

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
                    result = ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=1E-6 if limited else -np.inf)}, solverOptions={"max_nfev": 1})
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

    def test_fit_model_nonfinite_during_fit(self):
        with np.errstate(invalid="ignore"), self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fit(lambda x, a, b: a * x + np.log(1.2 - b), 2 * self.pos - 5, self.pos, params={"a": 1, "b": 1})
        self._assertNotConverged(result)
        self.assertIn("non-finite values", result.message)
        # the best values found before the failure
        self.assertLessEqual(result.chiSquare, float(np.sum((1 * self.pos + np.log(0.2) - (2 * self.pos - 5))**2)))


class test_fit_solverOptions(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, self.pos.size)
        self.params = {"amplitude": 5, "center": 0, "sigma": 4}
        self.result = ft.fit(gauss1D, self.vec, self.pos, params=self.params)

    def test_fit_method(self):
        for method in ["lm", "trf", "dogbox"]:
            with self.subTest(method=method):
                result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, solverOptions={"method": method})
                self.assertEqual(result.method, method)
                np.testing.assert_allclose(list(result.bestValues.values()), list(self.result.bestValues.values()), rtol=1E-6)
                np.testing.assert_allclose(result.covar, self.result.covar, rtol=1E-4, atol=1E-10)

    def test_fit_tolerance(self):
        result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, solverOptions={"ftol": 1E-3, "xtol": 1E-3})
        self.assertTrue(result.success)
        self.assertLess(result.nFev, self.result.nFev)

    def test_fit_jacobian_options(self):
        def jacobian(values):
            amplitude, center, sigma = values
            shape = np.exp(-(self.pos - center)**2 / (2 * sigma**2))
            return np.stack([shape, amplitude * shape * (self.pos - center) / sigma**2, amplitude * shape * (self.pos - center)**2 / sigma**3], axis=1)

        for optionsName, options in {"3-point": {"jac": "3-point"}, "2-point": {"jac": "2-point"}, "diff_step": {"diff_step": 1E-6}, "analytic": {"jac": jacobian}}.items():
            with self.subTest(solverOptions=optionsName):
                result = ft.fit(gauss1D, self.vec, self.pos, params=self.params, solverOptions=options)
                np.testing.assert_allclose(list(result.bestValues.values()), list(self.result.bestValues.values()), rtol=1E-6)
                np.testing.assert_allclose(result.covar, self.result.covar, rtol=1E-3, atol=1E-8)

    def test_fit_robust_loss(self):
        # a fit with a robust loss function is less sensitive to outliers
        vec = self.vec.copy()
        vec[[10, 30, 60]] += 5
        resultLeastSquares = ft.fit(gauss1D, vec, self.pos, params=self.params)
        resultRobust = ft.fit(gauss1D, vec, self.pos, params=self.params, solverOptions={"loss": "soft_l1", "f_scale": 0.1, "method": "trf"})
        self.assertTrue(resultRobust.success)
        for name in self.params:
            self.assertLess(abs(resultRobust.bestValues[name] - self.result.bestValues[name]), abs(resultLeastSquares.bestValues[name] - self.result.bestValues[name]), msg=name)
        # the same values as from the solver used directly
        solverResult = least_squares(lambda values: gauss1D(self.pos, *values) - vec, [5, 0, 4], loss="soft_l1", f_scale=0.1, method="trf", x_scale="jac", gtol=None)
        np.testing.assert_allclose(list(resultRobust.bestValues.values()), solverResult.x, rtol=1E-5)

    def test_fit_solverOptions_invalid(self):
        optionsInvalid = {"unknown option": ({"maxIterations": 10}, ValueError), "bounds": ({"bounds": (0, 1)}, ValueError), "x0": ({"x0": [1, 2, 3]}, ValueError),
                          "unknown method": ({"method": "leastsq"}, ValueError), "not dict": ([("max_nfev", 10)], TypeError)}
        for optionsName, (options, error) in optionsInvalid.items():
            with self.subTest(solverOptions=optionsName):
                with self.assertRaises(error):
                    ft.fit(gauss1D, self.vec, self.pos, params=self.params, solverOptions=options)  # type: ignore
        # the Levenberg-Marquardt method cannot be used with limits
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": ft.fitParam(4, min=0)}, solverOptions={"method": "lm"})


class test_fit_invalid(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.vec = gauss1D(self.pos, 7.0, 1.5, 2.5)
        self.params = {"amplitude": 5, "center": 0, "sigma": 4}
        self.imgSpot = _createSpotImg()
        self.arrSpot = sitk.GetArrayFromImage(self.imgSpot)
        self.posSpot = ft.getVoxelCentresGrid(self.imgSpot)

    def test_fit_invalid_func(self):
        with self.assertRaises(TypeError):
            ft.fit("gauss1D", self.vec, self.pos, params=self.params)  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(lambda x, *values: gauss1D(x, *values), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(lambda x, **values: gauss1D(x, **values), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(np.vectorize(gauss1D), self.vec, self.pos, params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(lambda *, x, a: a * x, self.vec, self.pos, params={"a": 1})  # keyword-only position
        with self.assertRaises(ValueError):
            ft.fit(lambda x: x, self.vec, self.pos)  # no parameters
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a: a * x, self.arrSpot, self.posSpot, params={"a": 1})  # two positions given for a model of one position and one parameter

    def test_fit_invalid_data(self):
        for data in ["data", "5.0", [1 + 2j] * 81, [None] * 81, self.vec > 1]:
            with self.assertRaises(TypeError):
                ft.fit(gauss1D, data, self.pos, params=self.params)  # type: ignore
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, 5.0, 1.0, params=self.params)
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, [], [], params=self.params)
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, sitk.Compose([self.imgSpot] * 3), params=spotStart)
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, sitk.Cast(sitk.Cast(self.imgSpot, sitk.sitkUInt8), sitk.sitkLabelUInt8), params=spotStart)

    def test_fit_invalid_pos(self):
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, params=self.params)  # missing for an array
        with self.assertRaises(ValueError):
            ft.fit(gauss2D, self.imgSpot, self.posSpot, params=spotStart)  # given for an image
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos[:-1], params=self.params)  # wrong shape
        with self.assertRaises(ValueError):
            ft.fit(gauss2D, self.arrSpot, list(self.posSpot), params=spotStart)  # a list and not a tuple of two position arrays
        with self.assertRaises(ValueError):
            ft.fit(gauss2D, self.arrSpot, self.posSpot[0], params=spotStart)  # one position array for a model of two positions
        for pos in ["pos", "1.5", [None] * 81]:
            with self.assertRaises(TypeError):
                ft.fit(gauss1D, self.vec, pos, params=self.params)  # type: ignore

    def test_fit_invalid_mask(self):
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, mask=np.ones(80, dtype=bool))  # wrong shape
        with self.assertRaises(TypeError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, mask=self.vec)  # not boolean
        with self.assertRaises(TypeError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, mask=sitk.Cast(self.imgSpot, sitk.sitkUInt8))  # image for an array
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, mask=self.arrSpot > 5)  # array for an image
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, mask=self.imgSpot)  # not a binary mask
        imgMaskOther = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=[-25.0, -20.5], dtype="uint8") + 1
        with self.assertRaises(ValueError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, mask=imgMaskOther)  # another frame of reference

    def test_fit_invalid_dataRange(self):
        for dataRange in [5, (1,), (1, 2, 3), (2, 1), ("a", 2), (np.nan, 2)]:
            with self.subTest(dataRange=dataRange):
                with self.assertRaises(ValueError):
                    ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataRange=dataRange)  # type: ignore

    def test_fit_invalid_dataError(self):
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataError=np.ones(80))  # wrong shape
        with self.assertRaises(TypeError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataError="0.1")  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataError=[None] * 81)  # type: ignore
        with self.assertRaises(TypeError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataError=self.imgSpot)  # image for an array
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, dataError=np.ones(self.arrSpot.shape))  # array for an image
        with self.assertRaises(TypeError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, dataError=sitk.Compose([self.imgSpot] * 2))  # vector image
        with self.assertRaises(ValueError):
            ft.fit(gauss2D, self.imgSpot, params=spotStart, dataError=ft.createImg([101, 80], spacing=[0.5, 0.5], origin=[-25.0, -20.0]) + 1)  # another frame of reference
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, absoluteError=True)  # no data uncertainties

    def test_fit_invalid_points_number(self):
        # the number of the used data points must be larger than the number of the varied parameters
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec[:3], self.pos[:3], params=self.params)
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, self.vec, self.pos, params=self.params, dataRange=(6.9, None))
        with self.assertRaises(ValueError):
            ft.fit(gauss1D, np.full(81, np.nan), self.pos, params=self.params)
        result = ft.fit(gauss1D, self.vec[38:42], self.pos[38:42], params=self.params)
        self.assertEqual((result.nData, result.nFree), (4, 1))

    def test_fit_invalid_model_values(self):
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: np.full(x.size, np.nan), self.vec, self.pos, params={"a": 1, "b": 1})  # non-finite for the start values
        with np.errstate(divide="ignore", invalid="ignore"):
            with self.assertRaises(ValueError):
                ft.fit(gauss1D, self.vec, self.pos, params={"amplitude": 5, "center": 0, "sigma": 0})  # division by zero for the start values
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: np.zeros(5), self.vec, self.pos, params={"a": 1, "b": 1})  # wrong shape
        with self.assertRaises(ValueError):
            ft.fit(lambda x, a, b: "values", self.vec, self.pos, params={"a": 1, "b": 1})  # not numbers
        # an error raised by the model for the start values is not hidden
        with self.assertRaises(ZeroDivisionError):
            ft.fit(lambda x, a, b: a * x + 1 / 0, self.vec, self.pos, params={"a": 1, "b": 1})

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


class test_modelGauss1D(unittest.TestCase):

    def test_modelGauss1D(self):
        x = np.linspace(-10, 10, 41)
        self.assertTrue(np.array_equal(ft.modelGauss1D(x, 7, 1.5, 2.5, 0.3), 7 * np.exp(-(x - 1.5)**2 / (2 * 2.5**2)) + 0.3))
        # the offset is zero by default
        self.assertTrue(np.array_equal(ft.modelGauss1D(x, 7, 1.5, 2.5), gauss1D(x, 7, 1.5, 2.5)))
        # the maximum at the centre, half of the amplitude at half of the FWHM from the centre
        self.assertEqual(ft.modelGauss1D(1.5, 7, 1.5, 2.5, 0.3), 7.3)
        self.assertAlmostEqual(ft.modelGauss1D(1.5 + 2.5 * np.sqrt(2 * np.log(2)), 7, 1.5, 2.5, 0.3), 3.5 + 0.3, places=12)
        self.assertAlmostEqual(ft.modelGauss1D(1000, 7, 1.5, 2.5, 0.3), 0.3, places=12)

    def test_modelGauss1D_input_forms(self):
        self.assertIsInstance(ft.modelGauss1D(1.5, 7, 1.5, 2.5), float)
        values = ft.modelGauss1D([0, 1, 2], 7, 1.5, 2.5)
        self.assertEqual((values.shape, values.dtype), ((3,), np.float64))
        self.assertEqual(ft.modelGauss1D(np.zeros((2, 3, 4), dtype=int), 7, 1.5, 2.5).shape, (2, 3, 4))
        self.assertTrue(np.array_equal(ft.modelGauss1D([0, 1, 2], amplitude=7, center=1.5, sigma=2.5, offset=1), gauss1D(np.arange(3.0), 7, 1.5, 2.5) + 1))

    def test_modelGauss1D_fit(self):
        pos = np.linspace(-20, 20, 81)
        vec = ft.modelGauss1D(pos, 7.0, 1.5, 2.5, 0.8) + np.random.default_rng(0).normal(0, 0.1, pos.size)
        # the offset not given in the parameters starts from its default value of zero and is varied
        result = ft.fit(ft.modelGauss1D, vec, pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        self.assertEqual(list(result.params), ["amplitude", "center", "sigma", "offset"])
        self.assertEqual(result.initValues["offset"], 0)
        self.assertTrue(result.params["offset"].vary)
        for name, valueTrue in {"amplitude": 7.0, "center": 1.5, "sigma": 2.5, "offset": 0.8}.items():
            self.assertLess(abs(result.bestValues[name] - valueTrue), 5 * result.params[name].stderr, msg=name)


class test_modelGauss2D(unittest.TestCase):

    def setUp(self):
        xs, ys = np.linspace(-25, 25, 51), np.linspace(-20, 20, 41)
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")

    def test_modelGauss2D(self):
        for rotation in [0.0, 30.0, 70.0, 135.0, -20.0]:
            with self.subTest(rotation=rotation):
                values = ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5, rotation, 0.4)
                self.assertTrue(np.array_equal(values, gauss2D(self.X, self.Y, 10, 2, -3, 3, 5, rotation) + 0.4))
                # the same formula as the model of the spot image fit
                self.assertTrue(np.array_equal(values, ft.ImgAnalyse.spotAnalyse._single2DGaussModel(self.X, self.Y, 10, 2, -3, 3, 5, rotation) + 0.4))
        # the rotation and the offset are zero by default
        self.assertTrue(np.array_equal(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5), gauss2D(self.X, self.Y, 10, 2, -3, 3, 5, 0)))
        self.assertEqual(ft.modelGauss2D(2, -3, 10, 2, -3, 3, 5, 30, 0.4), 10.4)

    def test_modelGauss2D_axes(self):
        # sigmaX is the width along the X axis rotated by the rotation angle, counted from the X axis towards the Y axis
        for rotation in [0.0, 30.0, 90.0]:
            with self.subTest(rotation=rotation):
                axisFirst = np.array([np.cos(np.deg2rad(rotation)), np.sin(np.deg2rad(rotation))])
                axisSecond = np.array([-np.sin(np.deg2rad(rotation)), np.cos(np.deg2rad(rotation))])
                self.assertAlmostEqual(ft.modelGauss2D(2 + 3 * axisFirst[0], -3 + 3 * axisFirst[1], 10, 2, -3, 3, 5, rotation), 10 * np.exp(-0.5), places=12)
                self.assertAlmostEqual(ft.modelGauss2D(2 + 5 * axisSecond[0], -3 + 5 * axisSecond[1], 10, 2, -3, 3, 5, rotation), 10 * np.exp(-0.5), places=12)

    def test_modelGauss2D_equivalent_parameters(self):
        values = ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5, 30, 0.4)
        np.testing.assert_allclose(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5, 210, 0.4), values, rtol=1E-12, atol=1E-14)
        np.testing.assert_allclose(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 5, 3, 120, 0.4), values, rtol=1E-12, atol=1E-14)
        np.testing.assert_allclose(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 5, 3, -60, 0.4), values, rtol=1E-12, atol=1E-14)
        # a round Gaussian does not depend on the rotation
        np.testing.assert_allclose(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 4, 4, 0), ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 4, 4, 37), rtol=1E-12, atol=1E-14)

    def test_modelGauss2D_input_forms(self):
        self.assertIsInstance(ft.modelGauss2D(2, -3, 10, 2, -3, 3, 5), float)
        values = ft.modelGauss2D(self.X[:, :1], self.Y[:1, :], 10, 2, -3, 3, 5, 30)  # positions which are broadcast
        self.assertEqual(values.shape, self.X.shape)
        self.assertTrue(np.array_equal(values, ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5, 30)))
        self.assertEqual(ft.modelGauss2D([0, 1], [0, 1], 10, 2, -3, 3, 5).shape, (2,))


class test_modelPolynomial(unittest.TestCase):

    def test_modelPolynomial(self):
        import inspect
        x = np.linspace(-3, 4, 15)
        coefficients = [1.5, -2.0, 0.5, 0.25, -0.1, 0.02]
        for degree in range(6):
            with self.subTest(degree=degree):
                polynomial = ft.modelPolynomial(degree)
                self.assertTrue(callable(polynomial))
                self.assertEqual(list(inspect.signature(polynomial).parameters), ["x"] + [f"c{idx}" for idx in range(degree + 1)])
                self.assertEqual(polynomial.__name__, f"polynomial{degree}")
                values = polynomial(x, *coefficients[:degree + 1])
                self.assertEqual((values.shape, values.dtype), (x.shape, np.float64))
                np.testing.assert_allclose(values, np.polynomial.polynomial.polyval(x, coefficients[:degree + 1]), rtol=1E-13, atol=1E-13)

    def test_modelPolynomial_values(self):
        parabola = ft.modelPolynomial(2)
        self.assertTrue(np.array_equal(parabola([0, 1, 2], 1, 0, 2), [1, 3, 9]))
        self.assertTrue(np.array_equal(parabola(np.array([[0, 1], [2, 3]]), 1, 0, 2), [[1, 3], [9, 19]]))
        self.assertEqual(parabola(2.0, 1, 0, 2), 9)
        # arguments given by names
        self.assertEqual(parabola(2.0, c2=2, c0=1, c1=0), 9)
        self.assertEqual(parabola(x=2.0, c0=1, c1=0, c2=2), 9)
        # a constant for all the positions
        self.assertTrue(np.array_equal(ft.modelPolynomial(0)(np.zeros(4), 2.5), np.full(4, 2.5)))
        self.assertTrue(np.array_equal(ft.modelPolynomial(np.int64(1))([1, 2], 1, 2), [3, 5]))

    def test_modelPolynomial_invalid(self):
        for degree in [1.5, 2.0, "2", None, True]:
            with self.subTest(degree=degree):
                with self.assertRaises(TypeError):
                    ft.modelPolynomial(degree)  # type: ignore
        with self.assertRaises(ValueError):
            ft.modelPolynomial(-1)
        # a wrong number of coefficients
        with self.assertRaises(TypeError):
            ft.modelPolynomial(2)([0, 1], 1, 2)
        with self.assertRaises(TypeError):
            ft.modelPolynomial(2)([0, 1], 1, 2, 3, 4)
        with self.assertRaises(TypeError):
            ft.modelPolynomial(2)([0, 1], 1, 2, c3=3)

    def test_modelPolynomial_fit(self):
        pos = np.linspace(-5, 12, 40)
        vec = 1.5 - 2.0 * pos + 0.5 * pos**2 + np.random.default_rng(1).normal(0, 0.3, pos.size)
        result = ft.fit(ft.modelPolynomial(2), vec, pos, params={"c0": 0, "c1": 0, "c2": 1})
        self.assertEqual(list(result.params), ["c0", "c1", "c2"])
        np.testing.assert_allclose(list(result.bestValues.values()), np.polynomial.polynomial.polyfit(pos, vec, 2), rtol=1E-7)
        self.assertIn("model function 'polynomial2'", result.report())
        with self.assertRaises(ValueError):
            ft.fit(ft.modelPolynomial(2), vec, pos, params={"c0": 0, "c1": 0, "c2": 1, "c3": 1})


class test_guessGauss1D(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-20, 20, 81)
        self.valuesTrue = {"amplitude": 7.0, "center": 1.5, "sigma": 2.5, "offset": 0.0}
        self.vecExact = ft.modelGauss1D(self.pos, **self.valuesTrue)
        self.vec = self.vecExact + np.random.default_rng(0).normal(0, 0.1, self.pos.size)

    def _assertRecovered(self, result, valuesTrue, sigmaNo=5):
        self.assertTrue(result.success)
        for name, valueTrue in valuesTrue.items():
            if result.params[name].vary:
                self.assertLess(abs(result.bestValues[name] - valueTrue), sigmaNo * result.params[name].stderr, msg=name)
            else:
                self.assertEqual(result.bestValues[name], valueTrue, msg=name)

    def test_guessGauss1D(self):
        params = ft.guessGauss1D(self.vecExact, self.pos)
        self.assertIsInstance(params, dict)
        self.assertEqual(list(params), ["amplitude", "center", "sigma", "offset"])
        self.assertTrue(all(isinstance(param, ft.fitParam) for param in params.values()))
        # start values close to the true ones
        self.assertAlmostEqual(params["amplitude"].value, 7.0, delta=0.05)
        self.assertAlmostEqual(params["center"].value, 1.5, delta=0.05)
        self.assertAlmostEqual(params["sigma"].value, 2.5, delta=0.25)
        self.assertAlmostEqual(params["offset"].value, 0.0, delta=0.01)
        # limits and varied parameters
        self.assertEqual((params["amplitude"].min, params["amplitude"].max), (0, np.inf))
        self.assertTrue(0 < params["sigma"].min < 1E-3 * params["sigma"].value)
        self.assertEqual(params["sigma"].max, np.inf)
        for name in ["center", "offset"]:
            self.assertEqual((params[name].min, params[name].max), (-np.inf, np.inf))
        self.assertTrue(all(param.vary for param in params.values()))

    def test_guessGauss1D_fit(self):
        cases = {"exact": (7.0, 1.5, 2.5, 0.0, 0.0), "noise": (7.0, 1.5, 2.5, 0.0, 0.1), "offset": (7.0, 1.5, 2.5, 3.0, 0.1), "negative offset": (7.0, -6.0, 1.2, -2.0, 0.1),
                 "wide": (0.5, 4.0, 6.0, 0.1, 0.02), "large noise": (7.0, 1.5, 2.5, 0.5, 0.7), "small values": (7E-10, 1.5, 2.5, 1E-10, 1E-11)}
        for caseName, (amplitude, center, sigma, offset, noise) in cases.items():
            with self.subTest(case=caseName):
                valuesTrue = {"amplitude": amplitude, "center": center, "sigma": sigma, "offset": offset}
                vec = ft.modelGauss1D(self.pos, **valuesTrue) + np.random.default_rng(0).normal(0, noise, self.pos.size)
                params = ft.guessGauss1D(vec, self.pos)
                # the start values are within 30% of the amplitude and of the sigma from the true values
                self.assertAlmostEqual(params["amplitude"].value / amplitude, 1, delta=0.3)
                self.assertAlmostEqual(params["sigma"].value / sigma, 1, delta=0.3)
                self.assertAlmostEqual(params["center"].value, center, delta=0.5 * sigma)
                result = ft.fit(ft.modelGauss1D, vec, self.pos, params=params)
                if noise:
                    self._assertRecovered(result, valuesTrue)
                else:
                    np.testing.assert_allclose(list(result.bestValues.values()), list(valuesTrue.values()), rtol=1E-6, atol=1E-8)

    def test_guessGauss1D_offset_known(self):
        params = ft.guessGauss1D(self.vec, self.pos, offset=0)
        self.assertEqual(list(params), ["amplitude", "center", "sigma", "offset"])
        self.assertEqual(params["offset"].value, 0)
        self.assertFalse(params["offset"].vary)
        self.assertTrue(all(params[name].vary for name in ["amplitude", "center", "sigma"]))
        result = ft.fit(ft.modelGauss1D, self.vec, self.pos, params=params)
        self._assertRecovered(result, self.valuesTrue)
        self.assertEqual(result.varNames, ("amplitude", "center", "sigma"))
        # the same as the fit of a Gaussian without the offset
        resultExpected = ft.fit(gauss1D, self.vec, self.pos, params={name: params[name] for name in ["amplitude", "center", "sigma"]})
        for name in ["amplitude", "center", "sigma"]:
            self.assertAlmostEqual(result.bestValues[name] / resultExpected.bestValues[name], 1, places=9)
            self.assertAlmostEqual(result.params[name].stderr / resultExpected.params[name].stderr, 1, places=7)
        # a known offset different from zero
        vec = self.vec + 3
        params = ft.guessGauss1D(vec, self.pos, offset=3.0)
        self.assertEqual((params["offset"].value, params["offset"].vary), (3.0, False))
        self._assertRecovered(ft.fit(ft.modelGauss1D, vec, self.pos, params=params), {**self.valuesTrue, "offset": 3.0})

    def test_guessGauss1D_exclusions(self):
        # only the top of the peak is used, so the offset must be known
        for cut in [2.0, 3.5, 5.0]:
            with self.subTest(cut=cut):
                params = ft.guessGauss1D(self.vec, self.pos, dataRange=(cut, None), offset=0)
                self.assertAlmostEqual(params["sigma"].value / 2.5, 1, delta=0.2)
                self.assertAlmostEqual(params["amplitude"].value / 7.0, 1, delta=0.1)
                result = ft.fit(ft.modelGauss1D, self.vec, self.pos, params=params, dataRange=(cut, None))
                self.assertEqual(result.nData, int((self.vec >= cut).sum()))
                self._assertRecovered(result, self.valuesTrue)
        # a mask and non-finite values
        vec = self.vec.copy()
        vec[[5, 44]] = np.nan
        mask = self.pos > -8
        params = ft.guessGauss1D(vec, self.pos, mask=mask)
        self.assertTrue(all(np.isfinite(param.value) for param in params.values()))
        self._assertRecovered(ft.fit(ft.modelGauss1D, vec, self.pos, params=params, mask=mask), self.valuesTrue)
        # the same guess as for the data points selected by hand
        used = mask & np.isfinite(vec)
        paramsExpected = ft.guessGauss1D(vec[used], self.pos[used])
        self.assertEqual([param.value for param in params.values()], [param.value for param in paramsExpected.values()])

    def test_guessGauss1D_input_forms(self):
        paramsExpected = ft.guessGauss1D(self.vec, self.pos)
        params = ft.guessGauss1D(list(self.vec), list(self.pos))
        self.assertEqual([param.value for param in params.values()], [param.value for param in paramsExpected.values()])
        # positions in any order
        order = np.random.default_rng(3).permutation(self.pos.size)
        params = ft.guessGauss1D(self.vec[order], self.pos[order])
        np.testing.assert_allclose([param.value for param in params.values()], [param.value for param in paramsExpected.values()], rtol=1E-12)
        # the returned parameters can be changed before the fit
        params["center"] = ft.fitParam(1.5, vary=False)
        params["sigma"].max = 10
        result = ft.fit(ft.modelGauss1D, self.vec, self.pos, params=params)
        self.assertEqual(result.bestValues["center"], 1.5)
        self.assertEqual(result.params["sigma"].max, 10)

    def test_guessGauss1D_shift_scale(self):
        """A constant added to the data changes only the guessed offset, and a factor scales the amplitude and the offset."""
        params = ft.guessGauss1D(self.vec, self.pos)
        paramsShifted = ft.guessGauss1D(self.vec + 100, self.pos)
        paramsScaled = ft.guessGauss1D(self.vec * 1E-10, self.pos)
        for name in ["amplitude", "center", "sigma"]:
            self.assertAlmostEqual(paramsShifted[name].value / params[name].value, 1, places=9, msg=name)
        self.assertAlmostEqual(paramsShifted["offset"].value - params["offset"].value, 100, places=9)
        for name, scale in {"amplitude": 1E-10, "center": 1, "sigma": 1, "offset": 1E-10}.items():
            self.assertAlmostEqual(paramsScaled[name].value / scale / params[name].value, 1, places=9, msg=name)

    def test_guessGauss1D_coarse_sampling(self):
        # a peak covered by two or three points only
        pos = np.arange(-20, 21, 3.0)
        vec = ft.modelGauss1D(pos, 7.0, 1.5, 1.2, 0.0)
        params = ft.guessGauss1D(vec, pos)
        self.assertTrue(0.5 < params["sigma"].value < 4)
        self.assertAlmostEqual(params["center"].value, 1.5, delta=1.5)
        result = ft.fit(ft.modelGauss1D, vec, pos, params=params)
        np.testing.assert_allclose(list(result.bestValues.values()), [7.0, 1.5, 1.2, 0.0], rtol=1E-5, atol=1E-6)

    def test_guessGauss1D_invalid(self):
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec)  # no positions
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, (self.pos, self.pos))  # two position arrays
        with self.assertRaises(ValueError):
            ft.guessGauss1D(_createSpotImg())  # an image has at least two positions
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec[:2], self.pos[:2])  # too few points
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, self.pos, dataRange=(6.99, None))  # too few points
        with self.assertRaises(ValueError):
            ft.guessGauss1D(np.full(81, 2.0), self.pos)  # no peak
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, self.pos, offset=100)  # no peak above the offset
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, self.pos[:-1])  # wrong shape
        for offset in ["0", True, [0], np.nan, np.inf]:
            with self.subTest(offset=offset):
                with self.assertRaises(TypeError):
                    ft.guessGauss1D(self.vec, self.pos, offset=offset)  # type: ignore
        with self.assertRaises(TypeError):
            ft.guessGauss1D("data", self.pos)  # type: ignore


class test_guessGauss2D(unittest.TestCase):

    def setUp(self):
        self.imgSpot = _createSpotImg(noise=0.2)
        self.valuesTrue = {**spotTrue, "offset": 0.0}

    def _assertSpotRecovered(self, result, valuesTrue, sigmaNo=5):
        """Check the fitted parameters, accounting for the equivalence of swapping the sigmas with a rotation by 90 degrees and of a rotation by 180 degrees."""
        self.assertTrue(result.success)
        values, stderr = result.bestValues, {name: param.stderr for name, param in result.params.items()}
        for name in ["amplitude", "centerX", "centerY", "offset"]:
            if result.params[name].vary:
                self.assertLess(abs(values[name] - valuesTrue[name]), sigmaNo * stderr[name], msg=name)
            else:
                self.assertEqual(values[name], valuesTrue[name], msg=name)
        if abs(values["sigmaX"] - valuesTrue["sigmaX"]) < abs(values["sigmaX"] - valuesTrue["sigmaY"]):
            sigmaXTrue, sigmaYTrue, rotationTrue = valuesTrue["sigmaX"], valuesTrue["sigmaY"], valuesTrue["rotation"]
        else:
            sigmaXTrue, sigmaYTrue, rotationTrue = valuesTrue["sigmaY"], valuesTrue["sigmaX"], valuesTrue["rotation"] + 90
        self.assertLess(abs(values["sigmaX"] - sigmaXTrue), sigmaNo * stderr["sigmaX"])
        self.assertLess(abs(values["sigmaY"] - sigmaYTrue), sigmaNo * stderr["sigmaY"])
        if result.params["rotation"].vary:
            rotationDifference = (values["rotation"] - rotationTrue) % 180
            self.assertLess(min(rotationDifference, 180 - rotationDifference), sigmaNo * stderr["rotation"])

    @staticmethod
    def _spotImg(valuesTrue, noise=0.0, seed=1, img=None):
        img = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=[-25.0, -20.0], dtype="float64") if img is None else img
        return ft.createImgFromFunction(img, lambda x, y: ft.modelGauss2D(x, y, **valuesTrue) + (np.random.default_rng(seed).normal(0, noise, x.shape) if noise else 0))

    def test_guessGauss2D(self):
        params = ft.guessGauss2D(self._spotImg(self.valuesTrue))
        self.assertIsInstance(params, dict)
        self.assertEqual(list(params), ["amplitude", "centerX", "centerY", "sigmaX", "sigmaY", "rotation", "offset"])
        self.assertTrue(all(isinstance(param, ft.fitParam) for param in params.values()))
        # start values close to the true ones
        for name, delta in {"amplitude": 0.05, "centerX": 0.05, "centerY": 0.05, "sigmaX": 0.3, "sigmaY": 0.5, "rotation": 3, "offset": 0.01}.items():
            self.assertAlmostEqual(params[name].value, self.valuesTrue[name], delta=delta, msg=name)
        # limits and varied parameters
        self.assertEqual((params["amplitude"].min, params["amplitude"].max), (0, np.inf))
        for name in ["sigmaX", "sigmaY"]:
            self.assertTrue(0 < params[name].min < 1E-3 * params[name].value, msg=name)
            self.assertEqual(params[name].max, np.inf, msg=name)
        for name in ["centerX", "centerY", "rotation", "offset"]:
            self.assertEqual((params[name].min, params[name].max), (-np.inf, np.inf), msg=name)
        self.assertTrue(all(param.vary for param in params.values()))

    def test_guessGauss2D_rotation(self):
        # the start value of the rotation is from -45 to 45 degrees, with sigmaX along the axis of the Gaussian closer to the X axis
        cases = {0: (3, 5, 0), 30: (3, 5, 30), 44: (3, 5, 44), 70: (5, 3, -20), 90: (5, 3, 0), 135: None, 150: (3, 5, -30), -30: (3, 5, -30), 200: (3, 5, 20)}
        for rotation, expected in cases.items():
            with self.subTest(rotation=rotation):
                params = ft.guessGauss2D(self._spotImg({**self.valuesTrue, "rotation": rotation}))
                self.assertTrue(-45 <= params["rotation"].value <= 45)
                if expected is not None:
                    self.assertAlmostEqual(params["sigmaX"].value, expected[0], delta=0.5)
                    self.assertAlmostEqual(params["sigmaY"].value, expected[1], delta=0.5)
                    self.assertAlmostEqual(params["rotation"].value, expected[2], delta=3)
                else:
                    self.assertAlmostEqual(abs(params["rotation"].value), 45, delta=3)

    def test_guessGauss2D_fit(self):
        for rotation in [0.0, 30.0, 70.0, 135.0]:
            for caseName, (offset, noise) in {"exact": (0.0, 0.0), "noise": (0.0, 0.2), "offset": (2.0, 0.2), "negative offset": (-1.5, 0.2), "large noise": (0.5, 1.0)}.items():
                with self.subTest(rotation=rotation, case=caseName):
                    valuesTrue = {**spotTrue, "rotation": rotation, "offset": offset}
                    imgSpot = self._spotImg(valuesTrue, noise=noise)
                    result = ft.fit(ft.modelGauss2D, imgSpot, params=ft.guessGauss2D(imgSpot))
                    if noise:
                        self._assertSpotRecovered(result, valuesTrue)
                    else:
                        np.testing.assert_allclose(sitk.GetArrayFromImage(result.bestFit), sitk.GetArrayFromImage(imgSpot), rtol=0, atol=1E-7)

    def test_guessGauss2D_shift_scale(self):
        """A constant added to the data changes only the guessed offset, and a factor scales the amplitude and the offset."""
        params = ft.guessGauss2D(self.imgSpot)
        paramsShifted = ft.guessGauss2D(self.imgSpot + 100)
        paramsScaled = ft.guessGauss2D(self.imgSpot * 1E-10)
        for name in ["amplitude", "centerX", "centerY", "sigmaX", "sigmaY", "rotation"]:
            self.assertAlmostEqual(paramsShifted[name].value / params[name].value, 1, places=9, msg=name)
        self.assertAlmostEqual(paramsShifted["offset"].value - params["offset"].value, 100, places=9)
        for name in params:
            scale = 1E-10 if name in ["amplitude", "offset"] else 1
            self.assertAlmostEqual(paramsScaled[name].value / scale / params[name].value, 1, places=9, msg=name)

    def test_guessGauss2D_small_values(self):
        valuesTrue = {**self.valuesTrue, "amplitude": 10E-10, "offset": 1E-10}
        imgSpot = self._spotImg(valuesTrue, noise=0.2E-10)
        params = ft.guessGauss2D(imgSpot)
        self.assertAlmostEqual(params["amplitude"].value / 10E-10, 1, delta=0.1)
        self._assertSpotRecovered(ft.fit(ft.modelGauss2D, imgSpot, params=params), valuesTrue)

    def test_guessGauss2D_arrays(self):
        arr = sitk.GetArrayFromImage(self.imgSpot)
        X, Y = ft.getVoxelCentresGrid(self.imgSpot)
        paramsExpected = ft.guessGauss2D(self.imgSpot)
        for posName, pos in {"full": (X, Y), "broadcast": (X[:1, :], Y[:, :1])}.items():
            with self.subTest(pos=posName):
                params = ft.guessGauss2D(arr, pos)
                self.assertEqual([param.value for param in params.values()], [param.value for param in paramsExpected.values()])
        self._assertSpotRecovered(ft.fit(ft.modelGauss2D, arr, (X, Y), params=ft.guessGauss2D(arr, (X, Y))), self.valuesTrue)
        # points given as lists, i.e. one-dimensional arrays
        params = ft.guessGauss2D(arr.ravel(), (X.ravel(), Y.ravel()))
        np.testing.assert_allclose([param.value for param in params.values()], [param.value for param in paramsExpected.values()], rtol=1E-10)

    def test_guessGauss2D_image_geometry(self):
        # the spot is defined in the physical coordinates, so the same parameters are expected for any geometry of the image
        geometries = {"anisotropic spacing": ((-25.0, -20.0), (0.25, 1.0), None, (201, 41)), "flipped": ((25.0, -20.0), (0.5, 0.5), [-1.0, 0.0, 0.0, 1.0], (101, 81)),
                      "oblique": ((-12.0, -30.0), (0.5, 0.5), [np.cos(np.deg2rad(25)), -np.sin(np.deg2rad(25)), np.sin(np.deg2rad(25)), np.cos(np.deg2rad(25))], (101, 81))}
        for geometryName, (origin, spacing, direction, size) in geometries.items():
            with self.subTest(geometry=geometryName):
                img = ft.createImg(list(size), spacing=list(spacing), origin=list(origin), dtype="float64")
                if direction is not None:
                    img.SetDirection(direction)
                imgSpot = self._spotImg(self.valuesTrue, noise=0.2, img=img)
                self.assertGreater(ft.getStatistics(imgSpot).GetMaximum(), 9)
                params = ft.guessGauss2D(imgSpot)
                for name, delta in {"centerX": 0.3, "centerY": 0.3, "sigmaX": 0.5, "sigmaY": 0.7, "rotation": 5}.items():
                    self.assertAlmostEqual(params[name].value, self.valuesTrue[name], delta=delta, msg=name)
                self._assertSpotRecovered(ft.fit(ft.modelGauss2D, imgSpot, params=params), self.valuesTrue)

    def test_guessGauss2D_offset_known(self):
        params = ft.guessGauss2D(self.imgSpot, offset=0)
        self.assertEqual((params["offset"].value, params["offset"].vary), (0, False))
        result = ft.fit(ft.modelGauss2D, self.imgSpot, params=params)
        self._assertSpotRecovered(result, self.valuesTrue)
        self.assertEqual(result.nVarys, 6)
        # the same as the fit of a Gaussian without the offset
        resultExpected = ft.fit(gauss2D, self.imgSpot, params={name: param for name, param in params.items() if name != "offset"})
        for name in resultExpected.varNames:
            self.assertAlmostEqual(result.bestValues[name] / resultExpected.bestValues[name], 1, places=9, msg=name)
            self.assertAlmostEqual(result.params[name].stderr / resultExpected.params[name].stderr, 1, places=7, msg=name)

    def test_guessGauss2D_exclusions(self):
        """The spot analysis case: the voxels above a cut level are fitted without a background."""
        for cut in [2.0, 5.0, 8.0]:
            with self.subTest(cut=cut):
                params = ft.guessGauss2D(self.imgSpot, dataRange=(cut, None), offset=0)
                self.assertAlmostEqual(params["amplitude"].value / 10, 1, delta=0.1)
                self.assertAlmostEqual(params["sigmaX"].value / 3, 1, delta=0.15)
                self.assertAlmostEqual(params["sigmaY"].value / 5, 1, delta=0.15)
                self.assertAlmostEqual(params["rotation"].value, 30, delta=5)
                result = ft.fit(ft.modelGauss2D, self.imgSpot, params=params, dataRange=(cut, None))
                self.assertEqual(result.nData, int((sitk.GetArrayFromImage(self.imgSpot) >= cut).sum()))
                self._assertSpotRecovered(result, self.valuesTrue)
        # a mask image gives the same guess as the range of the data values
        imgMask = sitk.BinaryThreshold(self.imgSpot, 5, 1E9)
        params = ft.guessGauss2D(self.imgSpot, mask=imgMask, offset=0)
        paramsExpected = ft.guessGauss2D(self.imgSpot, dataRange=(5, None), offset=0)
        self.assertEqual([param.value for param in params.values()], [param.value for param in paramsExpected.values()])

    def test_guessGauss2D_round_spot(self):
        valuesTrue = {**self.valuesTrue, "sigmaX": 4.0, "sigmaY": 4.0, "rotation": 0.0}
        imgSpot = self._spotImg(valuesTrue, noise=0.2)
        params = ft.guessGauss2D(imgSpot)
        self.assertAlmostEqual(params["sigmaX"].value, 4, delta=0.5)
        self.assertAlmostEqual(params["sigmaY"].value, 4, delta=0.5)
        # the rotation of a round spot cannot be fitted and is fixed
        params["rotation"] = ft.fitParam(0, vary=False)
        self._assertSpotRecovered(ft.fit(ft.modelGauss2D, imgSpot, params=params), valuesTrue)

    def test_guessGauss2D_invalid(self):
        arr = sitk.GetArrayFromImage(self.imgSpot)
        X, Y = ft.getVoxelCentresGrid(self.imgSpot)
        with self.assertRaises(ValueError):
            ft.guessGauss2D(arr)  # no positions
        with self.assertRaises(ValueError):
            ft.guessGauss2D(arr, X)  # a single position array
        with self.assertRaises(ValueError):
            ft.guessGauss2D(self.imgSpot, (X, Y))  # positions with an image
        with self.assertRaises(ValueError):
            ft.guessGauss2D(ft.createImg([10, 10, 10]))  # 3D image
        with self.assertRaises(ValueError):
            ft.guessGauss2D(arr[:1, :5], (X[:1, :5], Y[:1, :5]))  # too few points
        with self.assertRaises(ValueError):
            ft.guessGauss2D(self.imgSpot * 0 + 1)  # no peak
        with self.assertRaises(ValueError):
            ft.guessGauss2D(self.imgSpot, offset=100)  # no peak above the offset
        with self.assertRaises(TypeError):
            ft.guessGauss2D(self.imgSpot, offset="0")  # type: ignore
        with self.assertRaises(TypeError):
            ft.guessGauss2D(self.imgSpot, mask=arr > 5)  # an array mask for an image
        with self.assertRaises(TypeError):
            ft.guessGauss2D(sitk.Compose([self.imgSpot] * 2))  # vector image


class test_guessPolynomial(unittest.TestCase):

    def setUp(self):
        self.pos = np.linspace(-5, 12, 40)
        self.vec = 1.5 - 2.0 * self.pos + 0.5 * self.pos**2 + 0.05 * self.pos**3 + np.random.default_rng(1).normal(0, 0.3, self.pos.size)

    def test_guessPolynomial(self):
        for degree in range(6):
            with self.subTest(degree=degree):
                params = ft.guessPolynomial(self.vec, self.pos, degree)
                self.assertIsInstance(params, dict)
                self.assertEqual(list(params), [f"c{idx}" for idx in range(degree + 1)])
                for param in params.values():
                    self.assertIsInstance(param, ft.fitParam)
                    self.assertEqual((param.min, param.max, param.vary), (-np.inf, np.inf, True))
                # the coefficients of the linear least squares fit
                np.testing.assert_allclose([param.value for param in params.values()], np.polynomial.polynomial.polyfit(self.pos, self.vec, degree), rtol=1E-9, atol=1E-11)

    def test_guessPolynomial_exact(self):
        coefficients = [1.5, -2.0, 0.5, 0.05]
        params = ft.guessPolynomial(np.polynomial.polynomial.polyval(self.pos, coefficients), self.pos, 3)
        np.testing.assert_allclose([param.value for param in params.values()], coefficients, rtol=1E-10)
        # a polynomial of a higher degree than the data: the higher coefficients are zero
        params = ft.guessPolynomial(np.polynomial.polynomial.polyval(self.pos, coefficients), self.pos, 5)
        np.testing.assert_allclose([param.value for param in params.values()], coefficients + [0, 0], rtol=1E-8, atol=1E-9)
        # positions far from zero
        pos = self.pos + 1000
        vec = np.polynomial.polynomial.polyval(pos, [1.5, -2.0, 0.5])
        params = ft.guessPolynomial(vec, pos, 2)
        np.testing.assert_allclose(ft.modelPolynomial(2)(pos, *[param.value for param in params.values()]), vec, rtol=1E-10)
        np.testing.assert_allclose([param.value for param in params.values()], [1.5, -2.0, 0.5], rtol=1E-4)

    def test_guessPolynomial_fit(self):
        for degree in [1, 3]:
            with self.subTest(degree=degree):
                params = ft.guessPolynomial(self.vec, self.pos, degree)
                result = ft.fit(ft.modelPolynomial(degree), self.vec, self.pos, params=params)
                self.assertTrue(result.success)
                # the start values are already the best values, and the fit gives their uncertainties
                np.testing.assert_allclose(list(result.bestValues.values()), [param.value for param in params.values()], rtol=1E-7, atol=1E-9)
                design = np.stack([self.pos**power for power in range(degree + 1)], axis=1)
                covar = np.linalg.inv(design.T @ design) * result.redChiSquare
                np.testing.assert_allclose([param.stderr for param in result.params.values()], np.sqrt(np.diag(covar)), rtol=1E-5)

    def test_guessPolynomial_exclusions(self):
        vec = self.vec.copy()
        vec[[3, 20]] = np.nan
        mask = self.pos < 10
        used = np.isfinite(vec) & mask & (vec <= 60)
        params = ft.guessPolynomial(vec, self.pos, 2, mask=mask, dataRange=(None, 60))
        np.testing.assert_allclose([param.value for param in params.values()], np.polynomial.polynomial.polyfit(self.pos[used], vec[used], 2), rtol=1E-9)
        result = ft.fit(ft.modelPolynomial(2), vec, self.pos, params=params, mask=mask, dataRange=(None, 60))
        self.assertEqual(result.nData, int(used.sum()))
        np.testing.assert_allclose(list(result.bestValues.values()), [param.value for param in params.values()], rtol=1E-7)

    def test_guessPolynomial_invalid(self):
        for degree in [1.5, "2", None, True]:
            with self.subTest(degree=degree):
                with self.assertRaises(TypeError):
                    ft.guessPolynomial(self.vec, self.pos, degree)  # type: ignore
        with self.assertRaises(ValueError):
            ft.guessPolynomial(self.vec, self.pos, -1)
        with self.assertRaises(ValueError):
            ft.guessPolynomial(self.vec[:3], self.pos[:3], 3)  # the number of points must be larger than the degree
        self.assertEqual(len(ft.guessPolynomial(self.vec[:4], self.pos[:4], 3)), 4)
        with self.assertRaises(ValueError):
            ft.guessPolynomial(self.vec, (self.pos, self.pos), 2)  # two position arrays
        with self.assertRaises(ValueError):
            ft.guessPolynomial(_createSpotImg(), None, 2)  # an image has at least two positions
        with self.assertRaises(ValueError):
            ft.guessPolynomial(self.vec, self.pos[:-1], 2)  # wrong shape
        with self.assertRaises(TypeError):
            ft.guessPolynomial("data", self.pos, 2)  # type: ignore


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
        vec = gauss1D(pos, 7.0, 1.5, 2.5) + np.random.default_rng(0).normal(0, 0.1, pos.size)
        result = ft.fit(gauss1D, vec, pos, params={"amplitude": 5, "center": 0, "sigma": 4})
        resultLmfit = lmfit.Model(gauss1D).fit(data=vec, x=pos, amplitude=5, center=0, sigma=4)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-6, rtolStderr=1E-4)

    def test_fit_lmfit_gauss1D_fixed_weights(self):
        pos = np.linspace(-20, 20, 81)
        vec = gauss1D(pos, 7.0, 0.0, 2.5) + np.random.default_rng(0).normal(0, 0.1, pos.size)
        error = np.random.default_rng(1).uniform(0.05, 0.2, pos.size)
        result = ft.fit(gauss1D, vec, pos, params={"amplitude": 5, "center": ft.fitParam(0, vary=False), "sigma": 4}, dataError=error)
        modelLmfit = lmfit.Model(gauss1D)
        modelLmfit.set_param_hint("center", vary=False)
        resultLmfit = modelLmfit.fit(data=vec, x=pos, amplitude=5, center=0, sigma=4, weights=1 / error)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-6, rtolStderr=1E-4)

    def test_fit_lmfit_spot(self):
        # rotated 2D Gaussian with limits, as in fitSpotImg, fitted to the voxels above a cut
        imgSpot = _createSpotImg(noise=0.2)
        params = {name: ft.fitParam(value, min=0 if name == "amplitude" else (1E-6 if "sigma" in name else -np.inf)) for name, value in spotStart.items()}
        result = ft.fit(gauss2D, imgSpot, params=params, dataRange=(5, None))
        arr = sitk.GetArrayFromImage(imgSpot)
        X, Y = ft.getVoxelCentresGrid(imgSpot)
        modelLmfit = lmfit.Model(gauss2D, independent_vars=["x", "y"])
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
        result = ft.fit(lambda pos, a, b, c: a + b * pos + c * pos**2, beamSize**2, pos, params={"a": 1.0, "b": 1.0, "c": ft.fitParam(1.0, min=0)})
        resultLmfit = ft.fitSigmaSquaredModel(pos, beamSize)
        self._assertEqualLmfit(result, resultLmfit, rtolValues=1E-5, rtolStderr=1E-3)

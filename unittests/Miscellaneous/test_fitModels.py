import unittest
import numpy as np
import SimpleITK as sitk

import fredtools as ft


def _gauss1D(x, amplitude, center, sigma):
    """One-dimensional Gaussian without an offset."""
    return amplitude * np.exp(-(x - center)**2 / (2 * sigma**2))


def _gauss2D(x, y, amplitude, centerX, centerY, sigmaX, sigmaY, rotation):
    """Two-dimensional rotated Gaussian without an offset (rotation in degrees)."""
    rotationRad = np.deg2rad(rotation)
    u = (x - centerX) * np.cos(rotationRad) + (y - centerY) * np.sin(rotationRad)
    v = (x - centerX) * np.sin(rotationRad) - (y - centerY) * np.cos(rotationRad)
    return amplitude * np.exp(-u**2 / (2 * sigmaX**2) - v**2 / (2 * sigmaY**2))


def _createSpotImg(noise=0.0, seed=0):
    """Create a 2D image (101x81 voxels of 0.5 mm) of a rotated Gaussian spot with the parameters `spotTrue`, optionally with Gaussian noise."""
    img = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=[-25.0, -20.0], dtype="float64")
    return ft.createImgFromFunction(img, lambda x, y: _gauss2D(x, y, **spotTrue) + (np.random.default_rng(seed).normal(0, noise, x.shape) if noise else 0))


spotTrue = {"amplitude": 10.0, "centerX": 2.0, "centerY": -3.0, "sigmaX": 3.0, "sigmaY": 5.0, "rotation": 30.0}


class test_modelGauss1D(unittest.TestCase):

    def test_modelGauss1D(self):
        x = np.linspace(-10, 10, 41)
        self.assertTrue(np.array_equal(ft.modelGauss1D(x, 7, 1.5, 2.5, 0.3), 7 * np.exp(-(x - 1.5)**2 / (2 * 2.5**2)) + 0.3))
        # the offset is zero by default
        self.assertTrue(np.array_equal(ft.modelGauss1D(x, 7, 1.5, 2.5), _gauss1D(x, 7, 1.5, 2.5)))
        # the maximum at the centre, half of the amplitude at half of the FWHM from the centre
        self.assertEqual(ft.modelGauss1D(1.5, 7, 1.5, 2.5, 0.3), 7.3)
        self.assertAlmostEqual(ft.modelGauss1D(1.5 + 2.5 * np.sqrt(2 * np.log(2)), 7, 1.5, 2.5, 0.3), 3.5 + 0.3, places=12)
        self.assertAlmostEqual(ft.modelGauss1D(1000, 7, 1.5, 2.5, 0.3), 0.3, places=12)

    def test_modelGauss1D_input_forms(self):
        self.assertIsInstance(ft.modelGauss1D(1.5, 7, 1.5, 2.5), float)
        values = ft.modelGauss1D([0, 1, 2], 7, 1.5, 2.5)
        self.assertEqual((values.shape, values.dtype), ((3,), np.float64))
        self.assertEqual(ft.modelGauss1D(np.zeros((2, 3, 4), dtype=int), 7, 1.5, 2.5).shape, (2, 3, 4))
        self.assertTrue(np.array_equal(ft.modelGauss1D([0, 1, 2], amplitude=7, center=1.5, sigma=2.5, offset=1), _gauss1D(np.arange(3.0), 7, 1.5, 2.5) + 1))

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
                self.assertTrue(np.array_equal(values, _gauss2D(self.X, self.Y, 10, 2, -3, 3, 5, rotation) + 0.4))
                # the same formula as the model of the spot image fit
                self.assertTrue(np.array_equal(values, ft.ImgAnalyse.spotAnalyse._single2DGaussModel(self.X, self.Y, 10, 2, -3, 3, 5, rotation) + 0.4))
        # the rotation and the offset are zero by default
        self.assertTrue(np.array_equal(ft.modelGauss2D(self.X, self.Y, 10, 2, -3, 3, 5), _gauss2D(self.X, self.Y, 10, 2, -3, 3, 5, 0)))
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


    def test_modelPolynomial_pickle(self):
        """The model function and a fit result using it can be pickled, e.g. to be returned from another process."""
        import pickle
        import inspect
        polynomial = ft.modelPolynomial(3)
        polynomialLoaded = pickle.loads(pickle.dumps(polynomial))
        self.assertEqual(list(inspect.signature(polynomialLoaded).parameters), ["x", "c0", "c1", "c2", "c3"])
        self.assertEqual(polynomialLoaded.__name__, "polynomial3")
        x = np.linspace(-3, 4, 15)
        self.assertTrue(np.array_equal(polynomialLoaded(x, 1.5, -2.0, 0.5, 0.25), polynomial(x, 1.5, -2.0, 0.5, 0.25)))
        vec = 1.5 - 2.0 * x + 0.5 * x**2 + 0.25 * x**3 + np.random.default_rng(1).normal(0, 0.3, x.size)
        result = ft.fit(polynomial, vec, x, params=ft.guessPolynomial(vec, x, 3))
        resultLoaded = pickle.loads(pickle.dumps(result))
        self.assertEqual(resultLoaded.bestValues, result.bestValues)
        self.assertTrue(np.array_equal(resultLoaded.bestFit, result.bestFit))
        self.assertTrue(np.array_equal(resultLoaded.eval(np.array([0.0, 1.0])), result.eval(np.array([0.0, 1.0]))))
        self.assertEqual(resultLoaded.report(), result.report())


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
        resultExpected = ft.fit(_gauss1D, self.vec, self.pos, params={name: params[name] for name in ["amplitude", "center", "sigma"]})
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
        with self.assertRaises(TypeError):
            ft.guessGauss1D(self.vec)  # type: ignore  # the positions are a required argument
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, None)  # type: ignore  # no positions
        with self.assertRaises(ValueError):
            ft.guessGauss1D(self.vec, (self.pos, self.pos))  # two position arrays
        with self.assertRaises(ValueError):
            ft.guessGauss1D(_createSpotImg(), None)  # type: ignore  # an image has at least two positions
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
        for offset in ["0", True, [0]]:
            with self.subTest(offset=offset):
                with self.assertRaises(TypeError):
                    ft.guessGauss1D(self.vec, self.pos, offset=offset)  # type: ignore
        for offset in [np.nan, np.inf, -np.inf]:
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    ft.guessGauss1D(self.vec, self.pos, offset=offset)
        with self.assertRaises(TypeError):
            ft.guessGauss1D("data", self.pos)  # type: ignore


class test_fitModels_logging(unittest.TestCase):

    def test_invalid_logged(self):
        """The errors are logged as coming from the function in which they are detected (or which uses a private function detecting them), with the logger of its module."""
        pos = np.linspace(-20, 20, 81)
        vec = _gauss1D(pos, 7.0, 1.5, 2.5)
        cases = {"modelPolynomial": lambda: ft.modelPolynomial(-1),
                 "guessGauss1D": lambda: ft.guessGauss1D(np.full(81, 2.0), pos),  # raised in a private function of the module
                 "guessGauss1D (data)": lambda: ft.guessGauss1D("data", pos),  # raised in a private function of the fit module
                 "guessGauss2D": lambda: ft.guessGauss2D(vec, pos),
                 "guessPolynomial": lambda: ft.guessPolynomial(vec[:3], pos[:3], 3),
                 "modelPolynomial (called by guessPolynomial)": lambda: ft.guessPolynomial(vec, pos, 1.5)}
        for caseName, function in cases.items():
            with self.subTest(case=caseName):
                with self.assertLogs("fredtools.Miscellaneous.fitModels", level="ERROR") as logs, self.assertRaises((TypeError, ValueError)):
                    function()
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(logs.records[0].name, "fredtools.Miscellaneous.fitModels")
                self.assertEqual(logs.records[0].funcName, caseName.split()[0])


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
        resultExpected = ft.fit(_gauss2D, self.imgSpot, params={name: param for name, param in params.items() if name != "offset"})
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
        with self.assertRaises(ValueError):
            ft.guessGauss2D(self.imgSpot, offset=np.nan)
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


if __name__ == '__main__':
    unittest.main()

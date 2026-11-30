import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import fredtools as ft


class test_showSlice(unittest.TestCase):

    def setUp(self):
        self.img = ft.createImg([10, 12, 14], spacing=[1.0, 1.0, 1.0], fillRandom=True)
        self.point = ft.getImageCenter(self.img)

    def tearDown(self):
        plt.close("all")

    def _assertColormapError(self, function, parameter, funcName):
        with self.assertLogs(ft.ImgAnalyse.imgDisplay._logger, level="ERROR") as logs, self.assertRaises(ValueError) as raised:
            function(**{parameter: "unknownColormap"})
        self.assertEqual(str(raised.exception), f"Cannot recognise {parameter} colormap unknownColormap.")
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((logs.records[0].funcName, logs.records[0].getMessage()), (funcName, str(raised.exception)))

    def test_showSlice_unknown_colormap(self):
        ax = Figure().subplots()
        for parameter in ["cmapBack", "cmapFront"]:
            with self.subTest(parameter=parameter):
                self._assertColormapError(lambda **kwargs: ft.showSlice(ax, imgBack=self.img, point=self.point, **kwargs), parameter, "showSlice")

    def test_showSlices_unknown_colormap(self):
        for parameter in ["cmapBack", "cmapFront"]:
            with self.subTest(parameter=parameter):
                self._assertColormapError(lambda **kwargs: ft.showSlices(imgBack=self.img, point=self.point, **kwargs), parameter, "__init__")


if __name__ == '__main__':
    unittest.main()

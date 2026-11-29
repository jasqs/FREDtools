import unittest
import numpy as np
import pandas as pd
import fredtools as ft

# reference results of the Bortfeld fit to the test Bragg curves with the default settings (bortCut=0.6, accuracy=0.01):
# physical parameters of the fit, ranges at a fraction of the maximum (distal 'D' and proximal 'P'), range at the absolute signal of 40,
# signal at a depth, width at 80% of the maximum, distal fall-offs, the Bortfeld curve (first position, number of points, maximum)
# and chi-square, and the results with bortCut=0.3 (range R0, width at 50% and first position of the Bortfeld curve)
bortfeldRef = {
    70: {'fitParam': {'R0_mm': 41.6290226, 'E0_MeV': 69.6205451, 'sigmaMono_mm': 0.392027657, 'sigmaE0_MeV': 0.551642287},
         'R': {(1, 'D'): 40.99, (0.8, 'D'): 41.62, (0.5, 'D'): 42.05, (0.1, 'D'): 42.81, (0.8, 'P'): 40.05}, 'R40abs': 42.20,
         'D': {40.99: 100.777000, 42.05: 50.7963582}, 'W80': 1.57, 'DFO8020': 0.92, 'DFO9010': 1.37,
         'bpBortStart': 39.0, 'bpBortSize': 1600, 'bpBortMax': 100.777000, 'chiSquare': '6.25126',
         'bortCut03': {'R0_mm': 41.6106367, 'W50': 4.52, 'bpBortStart': 27.7}},
    150: {'fitParam': {'R0_mm': 158.704435, 'E0_MeV': 151.192462, 'sigmaMono_mm': 1.37003613, 'sigmaE0_MeV': 1.08243201},
          'R': {(1, 'D'): 156.50, (0.8, 'D'): 158.70, (0.5, 'D'): 160.17, (0.1, 'D'): 162.79, (0.8, 'P'): 153.22}, 'R40abs': 160.40,
          'D': {156.50: 88.2869010, 160.17: 44.3033903}, 'W80': 5.48, 'DFO8020': 3.16, 'DFO9010': 4.74,
          'bpBortStart': 148.9, 'bpBortSize': 3610, 'bpBortMax': 88.2869010, 'chiSquare': '2.56784',
          'bortCut03': {'R0_mm': 158.662586, 'W50': 16.41, 'bpBortStart': 94.0}},
    225: {'fitParam': {'R0_mm': 318.013894, 'E0_MeV': 226.178778, 'sigmaMono_mm': 2.62402727, 'sigmaE0_MeV': 1.00514586},
          'R': {(1, 'D'): 314.66, (0.8, 'D'): 317.98, (0.5, 'D'): 320.20, (0.1, 'D'): 324.12, (0.8, 'P'): 309.59}, 'R40abs': 320.13,
          'D': {314.66: 78.5646199, 320.20: 39.3007570}, 'W80': 8.39, 'DFO8020': 4.75, 'DFO9010': 7.11,
          'bpBortStart': 302.1, 'bpBortSize': 4390, 'bpBortMax': 78.5646199, 'chiSquare': '2.83382',
          'bortCut03': {'R0_mm': 317.888178, 'W50': 25.98, 'bpBortStart': 157.1}},
}


class test_braggPeak(unittest.TestCase):

    def setUp(self):
        # Load data from CSV file
        self.BPenergies = [70, 150, 225]
        fileNames = [f'unittests/testData/BraggPeaks/E{BPenergy}.00.csv' for BPenergy in self.BPenergies]
        self.BPdata = [pd.read_csv(fileName, delimiter='\t') for fileName in fileNames]
        # self.braggPeaks = [ft.braggPeak(data['depth'], data['signal']) for data in self.BPdata]
        # self.BPdata = pd.read_csv(, delimiter='\t')
        # self.braggPeak = ft.braggPeak(self.BPdata['depth'], self.BPdata['signal'])

    def test_braggPeak_initialization(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        self.assertTrue(np.array_equal(braggPeak.bp[0], self.BPdata[1]['depth']))
        self.assertTrue(np.array_equal(braggPeak.bp[1], self.BPdata[1]['signal']))
        self.assertEqual(braggPeak.accuracy, 0.01)
        self.assertEqual(braggPeak.offset, 0)
        self.assertEqual(braggPeak.interpolation, 'spline')
        self.assertEqual(braggPeak.splineOrder, 3)
        self.assertEqual(braggPeak.bortCut, 0.6)

    def test_braggPeak_offset_setter(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        braggPeak.offset = 5
        self.assertEqual(braggPeak.offset, 5)

    def test_braggPeak_interpolation_setter(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        braggPeak.interpolation = 'linear'
        self.assertEqual(braggPeak.interpolation, 'linear')
        braggPeak.interpolation = 'nearest'
        self.assertEqual(braggPeak.interpolation, 'nearest')
        braggPeak.interpolation = 'spline'
        self.assertEqual(braggPeak.interpolation, 'spline')
        with self.assertRaises(ValueError):
            braggPeak.interpolation = 'invalid'  # type: ignore

    def test_braggPeak_splineOrder_setter(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        braggPeak.splineOrder = 4
        self.assertEqual(braggPeak.splineOrder, 4)
        for splineOrder in (0, 6):
            with self.subTest(splineOrder=splineOrder):
                with self.assertRaises(ValueError):
                    braggPeak.splineOrder = splineOrder

    def test_braggPeak_invalidSplineOrder(self):
        """The spline order must be in range 1-5, also when given to the constructor and to the 1D interpolator."""
        for splineOrder in (0, 6):
            with self.subTest(splineOrder=splineOrder):
                with self.assertRaises(ValueError):
                    ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'], interpolation='spline', splineOrder=splineOrder)
                with self.assertRaises(ValueError):
                    ft._helper.get1DInterpolator(self.BPdata[1]['depth'], self.BPdata[1]['signal'], interpolation='spline', splineOrder=splineOrder)

    def test_braggPeak_accuracy_setter(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        braggPeak.accuracy = 0.05
        self.assertEqual(braggPeak.accuracy, 0.05)
        with self.assertRaises(ValueError):
            braggPeak.accuracy = -0.01

    def test_braggPeak_bortCut_setter(self):
        braggPeak = ft.braggPeak(self.BPdata[1]['depth'], self.BPdata[1]['signal'])
        braggPeak.bortCut = 0.8
        self.assertEqual(braggPeak.bortCut, 0.8)
        with self.assertRaises(ValueError):
            braggPeak.bortCut = 1.2

    def test_braggPeak_getRInterp(self):
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                # getR(1) agree within 0.5% or 0.05 mm
                evalValue = self.BPdata[energyIdx].loc[self.BPdata[energyIdx].signal == self.BPdata[energyIdx].signal.max()].depth.values[0]
                self.assertTrue(np.allclose(braggPeak.getRInterp(1), evalValue, rtol=0.005, atol=0.05), msg=f"getR(1)\n\tRef:  {braggPeak.getRInterp(1)}\n\tEval: {evalValue}")

    def test_braggPeak_getDInterp(self):
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                # getD(50) agree within 0.05%
                evalValue = self.BPdata[energyIdx]['signal'].max()
                self.assertTrue(np.allclose(braggPeak.getDInterp(braggPeak.getRInterp(1)), evalValue, rtol=0.005, atol=0.00), msg=f"braggPeak.getDInterp(braggPeak.getRInterp(1))\n\tRef:  {braggPeak.getDInterp(braggPeak.getRInterp(1))}\n\tEval: {evalValue}")

    # def test_braggPeak_getWInterp(self):
    #     self.assertAlmostEqual(self.braggPeak.getWInterp(0.5), 20, places=2)

    # def test_braggPeak_getDFOInterp(self):
    #     self.assertAlmostEqual(self.braggPeak.getDFOInterp(0.8, 0.2), 20, places=2)

    def test_braggPeak_bortfeldFitParam(self):
        """The physical parameters calculated from the Bortfeld fit agree with the reference."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                bortfeldFitParam = braggPeak.bortfeldFitParam
                self.assertEqual(list(bortfeldFitParam.keys()), ['R0_mm', 'E0_MeV', 'sigmaMono_mm', 'sigmaE0_MeV'])
                for name, valueRef in bortfeldRef[energy]['fitParam'].items():
                    np.testing.assert_allclose(bortfeldFitParam[name], valueRef, rtol=1e-5, err_msg=name)
                # the fitted energy is close to the nominal energy of the beam
                self.assertAlmostEqual(bortfeldFitParam['E0_MeV'], energy, delta=0.01 * energy)

    def test_braggPeak_bpBort(self):
        """The Bortfeld curve covers the fitted (distal) part of the data with the step of `accuracy`."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                depth = self.BPdata[energyIdx]['depth']
                braggPeak = ft.braggPeak(depth, self.BPdata[energyIdx]['signal'])
                bortPos, bortVal = braggPeak.bpBort
                self.assertEqual(bortPos.shape, (bortfeldRef[energy]['bpBortSize'],))
                self.assertEqual(bortVal.shape, bortPos.shape)
                # it starts at the first data point not before the proximal range at `bortCut` and ends before the last data point
                self.assertEqual(bortPos[0], bortfeldRef[energy]['bpBortStart'])
                self.assertEqual(bortPos[0], depth[depth >= braggPeak.getRInterp(braggPeak.bortCut, 'proximal')].min())
                self.assertLess(bortPos[-1], depth.max())
                self.assertAlmostEqual(bortPos[-1], depth.max() - braggPeak.accuracy, delta=1e-6)
                np.testing.assert_allclose(np.diff(bortPos), braggPeak.accuracy, rtol=0, atol=1e-9)
                np.testing.assert_allclose(bortVal.max(), bortfeldRef[energy]['bpBortMax'], rtol=1e-5)
                # the Bortfeld curve follows the data it was fitted to (within 1.5% of the maximum)
                dataFitted = self.BPdata[energyIdx][depth >= bortPos[0]].iloc[:-1]
                bortAtData = [braggPeak.getDBort(pos) for pos in dataFitted['depth']]
                np.testing.assert_allclose(bortAtData, dataFitted['signal'], rtol=0, atol=0.015 * dataFitted['signal'].max())

    def test_braggPeak_getRBort(self):
        """The ranges from the Bortfeld curve agree with the reference within one step of `accuracy`."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                for (dose, side), rangeRef in bortfeldRef[energy]['R'].items():
                    self.assertAlmostEqual(braggPeak.getRBort(dose, side), rangeRef, delta=1.1 * braggPeak.accuracy, msg=f"getRBort({dose}, '{side}')")
                # the distal side is the default and the side can be given in a long form
                self.assertEqual(braggPeak.getRBort(0.8), braggPeak.getRBort(0.8, 'D'))
                self.assertEqual(braggPeak.getRBort(0.8, 'distal'), braggPeak.getRBort(0.8, 'D'))
                self.assertEqual(braggPeak.getRBort(0.8, 'proximal'), braggPeak.getRBort(0.8, 'P'))
                # absolute signal level
                self.assertAlmostEqual(braggPeak.getRBort(40, doseFraction=False), bortfeldRef[energy]['R40abs'], delta=1.1 * braggPeak.accuracy)
                # the Bortfeld curve does not reach the levels below `bortCut` on the proximal side
                self.assertTrue(np.isnan(braggPeak.getRBort(0.5, 'P')))
                # the Bortfeld range R0 is close to the distal range at 80% of the maximum
                self.assertAlmostEqual(braggPeak.bortfeldFitParam['R0_mm'], braggPeak.getRBort(0.8), delta=0.05)
        with self.assertRaises(ValueError):
            braggPeak.getRBort(0.8, 'invalid')  # type: ignore

    def test_braggPeak_getDBort(self):
        """The signal values from the Bortfeld curve agree with the reference."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                for depth, valueRef in bortfeldRef[energy]['D'].items():
                    np.testing.assert_allclose(braggPeak.getDBort(depth), valueRef, rtol=1e-5, err_msg=f"getDBort({depth})")
                # the signal at the range of the maximum is the maximum of the Bortfeld curve
                self.assertAlmostEqual(braggPeak.getDBort(braggPeak.getRBort(1)), braggPeak.bpBort[1].max(), places=9)

    def test_braggPeak_getWBort(self):
        """The widths from the Bortfeld curve agree with the reference within two steps of `accuracy`."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                self.assertAlmostEqual(braggPeak.getWBort(0.8), bortfeldRef[energy]['W80'], delta=2.2 * braggPeak.accuracy)
                self.assertAlmostEqual(braggPeak.getWBort(0.8), braggPeak.getRBort(0.8, 'D') - braggPeak.getRBort(0.8, 'P'), places=9)
                # the Bortfeld curve does not reach the levels below `bortCut` on the proximal side
                self.assertTrue(np.isnan(braggPeak.getWBort(0.5)))
                braggPeak.bortCut = 0.3
                self.assertAlmostEqual(braggPeak.getWBort(0.5), bortfeldRef[energy]['bortCut03']['W50'], delta=2.2 * braggPeak.accuracy)

    def test_braggPeak_getDFOBort(self):
        """The distal fall-offs from the Bortfeld curve agree with the reference within two steps of `accuracy`."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                self.assertAlmostEqual(braggPeak.getDFOBort(0.8, 0.2), bortfeldRef[energy]['DFO8020'], delta=2.2 * braggPeak.accuracy)
                self.assertAlmostEqual(braggPeak.getDFOBort(0.9, 0.1), bortfeldRef[energy]['DFO9010'], delta=2.2 * braggPeak.accuracy)
                self.assertAlmostEqual(braggPeak.getDFOBort(0.8, 0.2), braggPeak.getRBort(0.2) - braggPeak.getRBort(0.8), places=9)
        with self.assertRaises(ValueError):
            braggPeak.getDFOBort(0.2, 0.8)

    def test_braggPeak_bortCut_newFit(self):
        """A change of `bortCut` repeats the Bortfeld fit on the new part of the data."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                np.testing.assert_allclose(braggPeak.bortfeldFitParam['R0_mm'], bortfeldRef[energy]['fitParam']['R0_mm'], rtol=1e-5)
                braggPeak.bortCut = 0.3
                np.testing.assert_allclose(braggPeak.bortfeldFitParam['R0_mm'], bortfeldRef[energy]['bortCut03']['R0_mm'], rtol=1e-5)
                self.assertEqual(braggPeak.bpBort[0][0], bortfeldRef[energy]['bortCut03']['bpBortStart'])
                # the same results are obtained when `bortCut` is given to the constructor
                braggPeakCut = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'], bortCut=0.3)
                self.assertEqual(braggPeakCut.bortfeldFitParam, braggPeak.bortfeldFitParam)

    def test_braggPeak_displayInfo(self):
        """The summary of the analysis is logged with the results of the Bortfeld fit."""
        for energyIdx, energy in enumerate(self.BPenergies):
            with self.subTest(f"Bragg peak E{energy}"):
                braggPeak = ft.braggPeak(self.BPdata[energyIdx]['depth'], self.BPdata[energyIdx]['signal'])
                with self.assertLogs(ft.BraggPeak.braggPeakAnalyse._logger, level='INFO') as logs:
                    braggPeak.displayInfo
                lines = {line.split(':')[0].strip(): line.split(':')[1].strip() for line in logs.records[0].getMessage().splitlines()[1:]}
                self.assertEqual(lines['Bortfeld fit chi-square [-]'], bortfeldRef[energy]['chiSquare'])
                self.assertEqual(lines['Bortfeld range (R0) [mm]'], f"{bortfeldRef[energy]['fitParam']['R0_mm']:.2f}")
                self.assertEqual(lines['Bortfeld initial energy [MeV]'], f"{bortfeldRef[energy]['fitParam']['E0_MeV']:.2f}")
                self.assertEqual(lines['R80D Interp/Bort [mm]'].split('/')[1], f"{bortfeldRef[energy]['R'][(0.8, 'D')]:.2f}")


if __name__ == '__main__':
    unittest.main()

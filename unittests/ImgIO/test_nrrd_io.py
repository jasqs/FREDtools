import unittest
import os
import re
import gzip
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import fredtools as ft

testPath = Path(os.path.dirname(__file__))


def _parseNRRD(filePath):
    """Read a NRRD file without SimpleITK: the magic, the header fields, the key/value pairs and the data as a flat array."""
    content = Path(filePath).read_bytes()
    headerEnd = re.search(rb"\r?\n\r?\n", content)
    header, data = (content[:headerEnd.start()], content[headerEnd.end():]) if headerEnd else (content, b"")
    lines = header.decode().splitlines()
    keyValues = dict(line.split(":=", 1) for line in lines[1:] if ":=" in line)
    fields = dict(line.split(": ", 1) for line in lines[1:] if ":=" not in line and not line.startswith("#"))
    if "data file" in fields:
        data = Path(filePath).parent.joinpath(fields["data file"]).read_bytes()
    if fields["encoding"] == "gzip":
        data = gzip.decompress(data)
    return lines[0], fields, keyValues, np.frombuffer(data, dtype={"float": "<f4", "short": "<i2"}[fields["type"]])


def _writeNRRDText(filePath, fields, data=b""):
    """Write a NRRD file without SimpleITK, from the lines of the header and the bytes of the data."""
    Path(filePath).write_bytes(("\n".join(["NRRD0004"] + fields) + "\n\n").encode() + data)


class _testNRRD(unittest.TestCase):

    testDirName = ""

    def setUp(self):
        self.testDir = Path.joinpath(testPath, self.testDirName)
        self.testDir.mkdir(exist_ok=True)
        self.filePath = Path.joinpath(self.testDir, "test.nrrd")
        self.filePathHeader = Path.joinpath(self.testDir, "test.nhdr")
        self.img = ft.createImg((10, 12, 14), spacing=(0.7, 1.3, 2.5), origin=(-10.5, 3.3, 7.1), fillRandom=True)
        self.arr = sitk.GetArrayFromImage(self.img)

    def tearDown(self):
        self._removeFiles()
        self.testDir.rmdir()

    def _removeFiles(self):
        for file in self.testDir.glob("*"):
            file.unlink()

    def _fileNames(self):
        return sorted(file.name for file in self.testDir.iterdir())


class test_writeNRRD(_testNRRD):

    testDirName = "test_nrrd_io_write"

    def test_writeNRRD_single_file(self):
        ft.writeNRRD(self.img, self.filePath)
        self.assertEqual(self._fileNames(), ["test.nrrd"])
        magic, fields, _, data = _parseNRRD(self.filePath)
        self.assertEqual(magic[:7], "NRRD000")
        self.assertEqual((fields["type"], fields["dimension"], fields["sizes"], fields["encoding"]), ("float", "3", "10 12 14", "raw"))
        self.assertNotIn("data file", fields)
        np.testing.assert_array_equal(data, self.arr.ravel())

    def test_writeNRRD_header_and_data_files(self):
        ft.writeNRRD(self.img, self.filePathHeader)
        self.assertEqual(self._fileNames(), ["test.nhdr", "test.raw"])
        magic, fields, _, data = _parseNRRD(self.filePathHeader)
        self.assertEqual(magic[:7], "NRRD000")
        self.assertEqual((fields["type"], fields["dimension"], fields["sizes"], fields["encoding"], fields["data file"]), ("float", "3", "10 12 14", "raw", "test.raw"))
        self.assertEqual(Path.joinpath(self.testDir, "test.raw").stat().st_size, self.arr.nbytes)
        np.testing.assert_array_equal(data, self.arr.ravel())

    def test_writeNRRD_geometry(self):
        ft.writeNRRD(self.img, self.filePath)
        _, fields, _, _ = _parseNRRD(self.filePath)
        self.assertEqual(fields["space"], "left-posterior-superior")
        spaceDirections = np.array([vector.strip("()").split(",") for vector in fields["space directions"].split()], dtype=float)
        np.testing.assert_allclose(spaceDirections, np.diag([0.7, 1.3, 2.5]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.array(fields["space origin"].strip("()").split(","), dtype=float), [-10.5, 3.3, 7.1], rtol=0, atol=1e-12)

    def test_writeNRRD_str_path(self):
        ft.writeNRRD(self.img, str(self.filePath))
        self.assertEqual(self._fileNames(), ["test.nrrd"])

    def test_writeNRRD_compression(self):
        img = ft.createImg((40, 40, 40))
        arr = sitk.GetArrayFromImage(img)
        for filePath, fileNames in ((self.filePath, ["test.nrrd"]), (self.filePathHeader, ["test.nhdr", "test.raw.gz"])):
            with self.subTest(fileName=filePath.name):
                self._removeFiles()
                ft.writeNRRD(img, filePath, useCompression=True)
                self.assertEqual(self._fileNames(), fileNames)
                _, fields, _, data = _parseNRRD(filePath)
                self.assertEqual(fields["encoding"], "gzip")
                np.testing.assert_array_equal(data, arr.ravel())
                self.assertLess(sum(Path.joinpath(self.testDir, fileName).stat().st_size for fileName in fileNames), arr.nbytes / 10)

    def test_writeNRRD_compressionLevel(self):
        arr = (np.arange(40 * 40 * 40) % 97).astype("int16").reshape(40, 40, 40)
        img = sitk.GetImageFromArray(arr)
        fileSizes = {}
        for compressionLevel in (1, 9):
            ft.writeNRRD(img, self.filePath, useCompression=True, compressionLevel=compressionLevel)
            fileSizes[compressionLevel] = self.filePath.stat().st_size
            np.testing.assert_array_equal(_parseNRRD(self.filePath)[3], arr.ravel())
        self.assertLess(fileSizes[1], arr.nbytes)
        self.assertLessEqual(fileSizes[9], fileSizes[1])

    def test_writeNRRD_wrong_extension(self):
        for fileName in ("test.mhd", "test.NRRD", "test.NHDR", "test.nrrd.gz", "test"):
            with self.subTest(fileName=fileName):
                with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR") as logs, self.assertRaises(ValueError):
                    ft.writeNRRD(self.img, Path.joinpath(self.testDir, fileName))
                self.assertEqual(logs.records[0].funcName, "writeNRRD")
                self.assertEqual(self._fileNames(), [])

    def test_writeNRRD_wrong_image(self):
        with self.assertRaises(TypeError):
            ft.writeNRRD(self.arr, self.filePath)  # type: ignore
        self.assertEqual(self._fileNames(), [])

    def test_writeNRRD_overwrite(self):
        ft.writeNRRD(self.img, self.filePath)
        ft.writeNRRD(self.img, self.filePath)
        ft.writeNRRD(self.img, self.filePath, overwrite=True)
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR"), self.assertRaises(ValueError):
            ft.writeNRRD(self.img, self.filePath, overwrite=False)

    def test_writeNRRD_overwrite_header_and_data_files(self):
        ft.writeNRRD(self.img, self.filePathHeader, overwrite=False)
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR"), self.assertRaises(ValueError):
            ft.writeNRRD(self.img, self.filePathHeader, overwrite=False)

    def test_writeNRRD_overwrite_data_file(self):
        # a data file of the same name is not replaced, also when no header exists
        filePathData = Path.joinpath(self.testDir, "test.raw")
        filePathData.write_bytes(b"other data")
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR"), self.assertRaises(ValueError):
            ft.writeNRRD(self.img, self.filePathHeader, overwrite=False)
        self.assertEqual(self._fileNames(), ["test.raw"])
        # the data file of a compressed image has another name
        ft.writeNRRD(self.img, self.filePathHeader, overwrite=False, useCompression=True)
        self.assertEqual(self._fileNames(), ["test.nhdr", "test.raw", "test.raw.gz"])
        self.assertEqual(filePathData.read_bytes(), b"other data")

    def test_writeNRRD_metadata(self):
        self.img.SetMetaData("ROIName", "PTV 1")
        self.img.SetMetaData("ROIColor", "[255, 0, 0]")
        self.img.SetMetaData("empty", "")
        metadata = {key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}
        ft.writeNRRD(self.img, self.filePath)
        _, _, keyValues, _ = _parseNRRD(self.filePath)
        self.assertEqual(keyValues, metadata)
        # the metadata of the image are not changed
        self.assertEqual({key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}, metadata)

    def test_writeNRRD_displayInfo(self):
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="INFO"):
            ft.writeNRRD(self.img, self.filePath, displayInfo=True)

    def test_writeNRRD_error_of_SimpleITK(self):
        # a folder which does not exist, and a pixel type not supported by the writer of SimpleITK
        imgLabel = sitk.Cast(sitk.Cast(self.img, sitk.sitkUInt8), sitk.sitkLabelUInt8)
        for name, img, filePath in (("missing folder", self.img, Path.joinpath(self.testDir, "missing", "test.nrrd")), ("label image", imgLabel, self.filePath)):
            with self.subTest(case=name):
                with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR") as logs, self.assertRaises(RuntimeError) as raised:
                    ft.writeNRRD(img, filePath)
                self.assertEqual((logs.records[0].funcName, logs.records[0].getMessage()), ("writeNRRD", str(raised.exception)))
                self.assertEqual(self._fileNames(), [])


class test_readNRRD(_testNRRD):

    testDirName = "test_nrrd_io_read"

    def _assertSameImg(self, img, imgRef):
        self.assertTrue(ft.compareImgFoR(img, imgRef))
        self.assertEqual((img.GetPixelID(), img.GetNumberOfComponentsPerPixel()), (imgRef.GetPixelID(), imgRef.GetNumberOfComponentsPerPixel()))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(imgRef))

    def _assertError(self, errorType, fileNames, message=None):
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="ERROR") as logs, self.assertRaises(errorType) as raised:
            ft.readNRRD(fileNames)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((logs.records[0].name, logs.records[0].funcName, logs.records[0].getMessage()), ("fredtools.ImgIO.nrrd_io", "readNRRD", str(raised.exception)))
        if message is not None:
            self.assertEqual(str(raised.exception), message)

    def test_readNRRD_single_file(self):
        ft.writeNRRD(self.img, self.filePath)
        for fileName in (self.filePath, str(self.filePath), [self.filePath]):
            with self.subTest(fileName=type(fileName).__name__):
                result = ft.readNRRD(fileName)
                self.assertIsInstance(result, sitk.Image)
                self._assertSameImg(result, self.img)

    def test_readNRRD_header_and_data_files(self):
        ft.writeNRRD(self.img, self.filePathHeader)
        self._assertSameImg(ft.readNRRD(self.filePathHeader), self.img)

    def test_readNRRD_multiple_files(self):
        ft.writeNRRD(self.img, self.filePath)
        ft.writeNRRD(self.img * 2, self.filePathHeader)
        fileNames = [self.filePath, self.filePathHeader]
        for name, fileNamesGiven in (("list", fileNames), ("tuple", tuple(fileNames)), ("strings", list(map(str, fileNames))), ("generator", (fileName for fileName in fileNames))):
            with self.subTest(fileNames=name):
                result = ft.readNRRD(fileNamesGiven)
                self.assertIsInstance(result, tuple)
                self.assertEqual(len(result), 2)
                self._assertSameImg(result[0], self.img)
                self._assertSameImg(result[1], self.img * 2)

    def test_readNRRD_displayInfo(self):
        ft.writeNRRD(self.img, self.filePath)
        with self.assertLogs(ft.ImgIO.nrrd_io._logger, level="INFO"):
            ft.readNRRD(self.filePath, displayInfo=True)

    def test_readNRRD_compare(self):
        """An image written and read is the same image, for both layouts, with and without the compression."""
        rng = np.random.default_rng(1)

        def createImg(shape, dtype="float32", isVector=False, direction=None):
            img = sitk.GetImageFromArray((rng.random(shape) * 100).astype(dtype), isVector=isVector)
            img.SetSpacing([0.7, 1.3, 2.5, 4.0][:img.GetDimension()])
            img.SetOrigin([-10.5, 3.3, 7.1, 1.0][:img.GetDimension()])
            if direction is not None:
                img.SetDirection(np.array(direction, dtype=float).ravel().tolist())
            return img

        imgNaN = createImg((4, 5, 6))
        imgNaN[0, 0, 0], imgNaN[1, 0, 0], imgNaN[2, 0, 0] = np.nan, np.inf, -np.inf
        imgs = {"2D": createImg((5, 6)),
                "3D": createImg((4, 5, 6)),
                "4D": createImg((3, 4, 5, 6), isVector=False),
                "2D vector": createImg((5, 6, 3), isVector=True),
                "3D vector": createImg((4, 5, 6, 3), isVector=True),
                "uint8": createImg((4, 5, 6), dtype="uint8"),
                "int16": createImg((4, 5, 6), dtype="int16"),
                "int64": createImg((4, 5, 6), dtype="int64"),
                "float64": createImg((4, 5, 6), dtype="float64"),
                "NaN and inf": imgNaN,
                "flipped axes": createImg((4, 5, 6), direction=np.diag([-1, 1, -1])),
                "permuted axes": createImg((4, 5, 6), direction=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])}
        self.assertEqual([imgs[name].GetDimension() for name in ("2D", "3D", "4D", "2D vector", "3D vector")], [2, 3, 4, 2, 3])
        for name, img in imgs.items():
            for filePath in (self.filePath, self.filePathHeader):
                for useCompression in (False, True):
                    with self.subTest(img=name, fileName=filePath.name, useCompression=useCompression):
                        self._removeFiles()
                        ft.writeNRRD(img, filePath, useCompression=useCompression)
                        self._assertSameImg(ft.readNRRD(filePath), img)

    def test_readNRRD_compare_rotated(self):
        angle = np.deg2rad(30)
        self.img.SetDirection([np.cos(angle), -np.sin(angle), 0, np.sin(angle), np.cos(angle), 0, 0, 0, 1])
        ft.writeNRRD(self.img, self.filePath)
        result = ft.readNRRD(self.filePath)
        self.assertEqual(result.GetSize(), self.img.GetSize())
        np.testing.assert_allclose(result.GetOrigin(), self.img.GetOrigin(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.GetSpacing(), self.img.GetSpacing(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.GetDirection(), self.img.GetDirection(), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result), self.arr)

    def test_readNRRD_metadata(self):
        metadata = {"ROIName": "PTV 1", "ROIColor": "[255, 0, 0]", "key with spaces": "value: with:=signs", "empty": ""}
        for key, value in metadata.items():
            self.img.SetMetaData(key, value)
        for filePath in (self.filePath, self.filePathHeader):
            with self.subTest(fileName=filePath.name):
                ft.writeNRRD(self.img, filePath)
                result = ft.readNRRD(filePath)
                self.assertEqual({key: result.GetMetaData(key) for key in metadata}, metadata)

    def test_readNRRD_other_space(self):
        """The positions of a file defined in another anatomical space are converted to the LPS convention."""
        arr = np.arange(24, dtype="<f4")
        fields = ["type: float", "dimension: 3", "sizes: 4 3 2", "endian: little", "encoding: raw"]
        fieldsGeometry = ["space directions: (0.5,0,0) (0,1.5,0) (0,0,2.5)", "space origin: (10,20,30)", "kinds: domain domain domain"]
        for space, signs in (("left-posterior-superior", [1, 1, 1]), ("right-anterior-superior", [-1, -1, 1]), ("left-anterior-superior", [1, -1, 1])):
            with self.subTest(space=space):
                _writeNRRDText(self.filePath, fields + [f"space: {space}"] + fieldsGeometry, arr.tobytes())
                result = ft.readNRRD(self.filePath)
                self.assertEqual(result.GetSize(), (4, 3, 2))
                np.testing.assert_allclose(result.GetSpacing(), [0.5, 1.5, 2.5], rtol=0, atol=1e-12)
                np.testing.assert_allclose(result.GetOrigin(), np.array([10, 20, 30]) * signs, rtol=0, atol=1e-12)
                np.testing.assert_allclose(np.array(result.GetDirection()).reshape(3, 3), np.diag(signs), rtol=0, atol=1e-12)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(result).ravel(), arr)
                self.assertEqual(result.GetMetaData("NRRD_space"), "left-posterior-superior")

    def test_readNRRD_list_axis(self):
        """An axis which is not a spatial one becomes the components of a vector image."""
        arr = np.arange(48, dtype="<f4")
        for kind in ("list", "vector"):
            with self.subTest(kind=kind):
                _writeNRRDText(self.filePath, ["type: float", "dimension: 4", "sizes: 2 4 3 2", "endian: little", "encoding: raw", "space: left-posterior-superior",
                                               "space directions: none (0.5,0,0) (0,1.5,0) (0,0,2.5)", "space origin: (10,20,30)", f"kinds: {kind} domain domain domain"], arr.tobytes())
                result = ft.readNRRD(self.filePath)
                self.assertEqual((result.GetDimension(), result.GetSize(), result.GetNumberOfComponentsPerPixel()), (3, (4, 3, 2), 2))
                np.testing.assert_allclose(result.GetSpacing(), [0.5, 1.5, 2.5], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(result).ravel(), arr)

    def test_readNRRD_other_header(self):
        """Files written by other programs: compressed data, header fields, key/value pairs and a data file with another name."""
        arr = np.arange(24, dtype="<i2")
        fields = ["type: short", "dimension: 3", "sizes: 4 3 2", "endian: little", "content: dose", "# a comment", "myKey:=my value"]
        cases = {"raw": (self.filePath, fields + ["encoding: raw"], arr.tobytes(), None),
                 "gzip": (self.filePath, fields + ["encoding: gzip"], gzip.compress(arr.tobytes()), None),
                 "big endian": (self.filePath, [field.replace("little", "big") for field in fields] + ["encoding: raw"], arr.astype(">i2").tobytes(), None),
                 "data file": (self.filePathHeader, fields + ["encoding: raw", "data file: data.bin"], b"", arr.tobytes())}
        for name, (filePath, fieldsFile, data, dataFile) in cases.items():
            with self.subTest(case=name):
                self._removeFiles()
                _writeNRRDText(filePath, fieldsFile, data)
                if dataFile is not None:
                    Path.joinpath(self.testDir, "data.bin").write_bytes(dataFile)
                result = ft.readNRRD(filePath)
                self.assertEqual((result.GetSize(), result.GetPixelID()), ((4, 3, 2), sitk.sitkInt16))
                np.testing.assert_array_equal(sitk.GetArrayFromImage(result).ravel(), arr)
                self.assertEqual((result.GetMetaData("NRRD_content"), result.GetMetaData("myKey")), ("dose", "my value"))

    def test_readNRRD_missing_file(self):
        filePath = Path.joinpath(self.testDir, "missing.nrrd")
        self._assertError(FileNotFoundError, filePath, f"The file '{filePath}' does not exist.")
        ft.writeNRRD(self.img, self.filePath)
        self._assertError(FileNotFoundError, [self.filePath, filePath], f"The file '{filePath}' does not exist.")

    def test_readNRRD_not_NRRD_file(self):
        filePathMHD = Path.joinpath(self.testDir, "test.mha")
        ft.writeMHD(self.img, filePathMHD)
        filePathEmpty = Path.joinpath(self.testDir, "empty.nrrd")
        filePathEmpty.write_bytes(b"")
        for filePath in (filePathMHD, filePathEmpty, self.testDir):
            with self.subTest(fileName=filePath.name):
                self._assertError(TypeError, filePath, f"The file '{filePath}' is not a NRRD file.")

    def test_readNRRD_missing_data_file(self):
        ft.writeNRRD(self.img, self.filePathHeader)
        Path.joinpath(self.testDir, "test.raw").unlink()
        self._assertError(RuntimeError, self.filePathHeader)

    def test_isNRRD(self):
        ft.writeNRRD(self.img, self.filePath)
        ft.writeNRRD(self.img, self.filePathHeader)
        ft.writeMHD(self.img, Path.joinpath(self.testDir, "test.mha"))
        self.assertTrue(ft.ImgIO.nrrd_io._isNRRD(self.filePath))
        self.assertTrue(ft.ImgIO.nrrd_io._isNRRD(self.filePathHeader))
        self.assertTrue(ft.ImgIO.nrrd_io._isNRRD(str(self.filePath), raiseError=True))
        for fileName in ("test.mha", "test.raw", "missing.nrrd", ""):
            with self.subTest(fileName=fileName):
                self.assertFalse(ft.ImgIO.nrrd_io._isNRRD(Path.joinpath(self.testDir, fileName)))


if __name__ == '__main__':
    unittest.main()

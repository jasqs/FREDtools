import unittest
import textwrap

import fredtools as ft

# functions and classes defined as in a module of the fredtools package, because the function raiseLogged looks for
# the function to log the error from only among the functions of the package
moduleName = "fredtools.testRaiseLogged"
module = {"__name__": moduleName, "ft": ft}
exec(textwrap.dedent('''
    def publicFunction(error):
        ft._helper.raiseLogged(error)

    def _privateFunction(error):
        ft._helper.raiseLogged(error)

    def _privateFunctionCallingPrivate(error):
        _privateFunction(error)

    def publicCallingPrivate(error):
        _privateFunction(error)

    def publicCallingPrivateTwice(error):
        _privateFunctionCallingPrivate(error)

    def publicCallingPublic(error):
        publicFunction(error)

    def publicWithNested(error):
        def nested(error):
            ft._helper.raiseLogged(error)
        nested(error)

    def publicWithLambda(error):
        (lambda: ft._helper.raiseLogged(error))()

    def publicWithGenerator(error):
        list(ft._helper.raiseLogged(error) for _ in range(1))

    class publicClass:
        def __init__(self, error=None):
            if error is not None:
                ft._helper.raiseLogged(error)

        def method(self, error):
            ft._helper.raiseLogged(error)

        def _privateMethod(self, error):
            ft._helper.raiseLogged(error)

        def methodCallingPrivate(self, error):
            self._privateMethod(error)

    class _privateClass:
        def __init__(self, error=None):
            if error is not None:
                ft._helper.raiseLogged(error)

        def method(self, error):
            ft._helper.raiseLogged(error)

    def publicUsingPrivateClass(error):
        _privateClass().method(error)

    def publicCreatingPrivateClass(error):
        _privateClass(error)

    def publicCreatingPublicClass(error):
        publicClass(error)
    '''), module)


class test_raiseLogged(unittest.TestCase):

    def _assertLoggedAndRaised(self, function, error, funcName, loggerName=moduleName):
        with self.assertLogs(loggerName, level="ERROR") as logs, self.assertRaises(type(error)) as raised:
            function(error)
        self.assertIs(raised.exception, error)
        self.assertEqual(len(logs.records), 1)
        record = logs.records[0]
        self.assertEqual((record.levelname, record.name, record.funcName, record.getMessage()), ("ERROR", loggerName, funcName, str(error)))

    def test_raiseLogged(self):
        self._assertLoggedAndRaised(module["publicFunction"], ValueError("The value is wrong."), "publicFunction")

    def test_raiseLogged_error_types(self):
        class customError(Exception):
            pass

        for error in [ValueError("value"), TypeError("type"), RuntimeError("runtime"), FileNotFoundError("file"), customError("custom"), KeyError("key")]:
            with self.subTest(error=type(error).__name__):
                self._assertLoggedAndRaised(module["publicFunction"], error, "publicFunction")

    def test_raiseLogged_private_functions(self):
        """An error detected in a private function is logged as coming from the first calling function which is not private."""
        cases = {"publicCallingPrivate": "publicCallingPrivate", "publicCallingPrivateTwice": "publicCallingPrivateTwice", "publicWithNested": "publicWithNested",
                 "publicWithLambda": "publicWithLambda", "publicWithGenerator": "publicWithGenerator", "publicUsingPrivateClass": "publicUsingPrivateClass",
                 "publicCreatingPrivateClass": "publicCreatingPrivateClass"}
        for functionName, funcName in cases.items():
            with self.subTest(function=functionName):
                self._assertLoggedAndRaised(module[functionName], ValueError(f"error in {functionName}"), funcName)

    def test_raiseLogged_public_functions(self):
        """An error detected in a public function called by another public function is logged as coming from the function which detected it."""
        self._assertLoggedAndRaised(module["publicCallingPublic"], ValueError("error"), "publicFunction")

    def test_raiseLogged_methods(self):
        self._assertLoggedAndRaised(module["publicClass"], ValueError("error in the constructor"), "__init__")
        self._assertLoggedAndRaised(module["publicClass"]().method, ValueError("error in a method"), "method")
        self._assertLoggedAndRaised(module["publicClass"]().methodCallingPrivate, ValueError("error in a private method"), "methodCallingPrivate")
        # methods like __init__ are not private: the error of a constructor called by a public function is logged as coming from the constructor
        self._assertLoggedAndRaised(module["publicCreatingPublicClass"], ValueError("error in the constructor"), "__init__")

    def test_raiseLogged_private_only(self):
        # private functions called directly, i.e. not from a public function of the package: logged as coming from the function calling raiseLogged
        self._assertLoggedAndRaised(module["_privateFunction"], ValueError("error"), "_privateFunction")
        self._assertLoggedAndRaised(module["_privateFunctionCallingPrivate"], ValueError("error"), "_privateFunction")
        self._assertLoggedAndRaised(module["_privateClass"]().method, ValueError("error"), "method")

    def test_raiseLogged_outside_package(self):
        # called from outside of the package: logged as coming from the calling function, with the logger of its module
        self._assertLoggedAndRaised(ft._helper.raiseLogged, ValueError("error"), "_assertLoggedAndRaised", loggerName=__name__)

    def test_raiseLogged_fredtools_functions(self):
        """Functions of FREDtools using raiseLogged."""
        with self.assertLogs("fredtools.Miscellaneous.fit", level="ERROR") as logs, self.assertRaises(ValueError):
            ft.fit(lambda x, a: a * x, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], params={"b": 1})
        self.assertEqual((logs.records[0].name, logs.records[0].funcName), ("fredtools.Miscellaneous.fit", "fit"))
        with self.assertLogs("fredtools.Miscellaneous.fitModels", level="ERROR") as logs, self.assertRaises(ValueError):
            ft.modelPolynomial(-1)
        self.assertEqual((logs.records[0].name, logs.records[0].funcName), ("fredtools.Miscellaneous.fitModels", "modelPolynomial"))


if __name__ == '__main__':
    unittest.main()

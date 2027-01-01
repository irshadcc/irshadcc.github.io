# Each test holds its own commands in lines that start with RUN:. lit runs them and reports
# which ones fail; FileCheck compares a command's output with the CHECK lines of the test.
import os
import lit.formats

config.name = "pico"
config.test_format = lit.formats.ShTest(execute_external=True)
config.suffixes = [".pico", ".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(os.environ["PICO_BIN"], "test")
config.environment["PATH"] = os.pathsep.join(
    [os.environ["PICO_BIN"], os.environ["LLVM_BIN"], os.environ["PATH"]])
